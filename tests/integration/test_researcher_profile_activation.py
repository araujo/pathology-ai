"""C-I3 (TASK-010-004-C): researcher profile activation.

* The researcher entry point (`pathology-ai-project`) never reaches GPU discovery, whatever the
  environment: with or without `$PATHOLOGY_AI_INSTANCE_ROOT`, with `CUDA_VISIBLE_DEVICES` unset
  and a host reporting eight GPUs, a full project run never runs `nvidia-smi`, never calls
  `query_gpus` or `build_slots`, never imports the grant module and never initializes CUDA (a
  fresh interpreter per run). The GPU inventory, supervisor and worker modules ARE loaded in that
  process, by the composition root (`bootstrap` imports the SPEC-009 supervisor at module level);
  the static test `test_the_project_service_cannot_reach_host_gpus` covers the project modules'
  own imports only. The guarantee is therefore about calls, not loaded modules.
* `$PATHOLOGY_AI_INSTANCE_ROOT` set to anything but a valid instance root (empty, blank, relative,
  missing, a file, writable by others) is refused before any GPU is listed: a set variable is never
  read as "unset", so a broken researcher profile never falls back to the operator-managed
  `--gpus all` (every listed GPU).
* Operator-managed SPEC-009 behaviour without the variable is covered by `test_gpu_grants`.

No CUDA is initialized; the eight GPUs are a fake `nvidia-smi`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="optional extra pathology-ai[embedding]")
pytest.importorskip("pylibCZIrw", reason="optional extra pathology-ai[czi]")

import infrastructure.gpu_inventory as gpu_inventory  # noqa: E402
from cli import PROJECT_EXIT_REFUSED, _orchestrate_slots  # noqa: E402
from domain.errors import InstancePreflightError  # noqa: E402
from infrastructure.gpu_inventory import NVIDIA_SMI_ENV  # noqa: E402
from infrastructure.instance import INSTANCE_ROOT_ENV  # noqa: E402
from tests.conftest import REPO_ROOT  # noqa: E402
from tests.project_support import EXAMPLES, materialize, run  # noqa: E402

pytestmark = pytest.mark.filterwarnings("error")
UUIDS = [f"GPU-00000000-0000-4000-8000-{i:012x}" for i in range(8)]

_DRIVER = """
import json, sys
from pathlib import Path
import infrastructure.gpu_inventory as inventory
calls = []
for name in ("query_gpus", "build_slots", "restrict_to_visible"):
    real = getattr(inventory, name)
    def spy(*a, _name=name, _real=real, **k):
        calls.append(_name)
        return _real(*a, **k)
    setattr(inventory, name, spy)
from cli import project_main
project, out = sys.argv[1], sys.argv[2]
codes = [project_main([c, "--project", project]) for c in sys.argv[3:]]
import torch
Path(out).write_text(json.dumps({
    "codes": codes,
    "calls": calls,
    "grant_module": "infrastructure.gpu_grant" in sys.modules,
    "cuda_initialized": torch.cuda.is_initialized(),
}))
"""


def _fake_smi(where: Path) -> tuple[Path, Path]:
    """A fake `nvidia-smi` reporting eight GPUs; it records every invocation in `marker`."""
    marker = where / "nvidia-smi-called"
    smi = where / "nvidia-smi"
    lines = "".join(f"echo '{i}, {u}, NVIDIA H100 80GB HBM3, 81559, 580.65.06'\n"
                    for i, u in enumerate(UUIDS))  # fmt: skip
    smi.write_text(f"#!/bin/sh\necho called >> {marker}\n{lines}", encoding="utf-8")
    smi.chmod(0o755)
    return smi, marker


@pytest.mark.parametrize("profile", ["operator-environment", "instance-root"])
def test_the_researcher_entry_point_never_discovers_gpus(tmp_path: Path, profile: str) -> None:
    smi, marker = _fake_smi(tmp_path)
    project = materialize(EXAMPLES / "synthetic-binary", tmp_path / "p")
    env = {k: v for k, v in os.environ.items()
           if k not in ("CUDA_VISIBLE_DEVICES", INSTANCE_ROOT_ENV)}  # fmt: skip
    env[NVIDIA_SMI_ENV] = str(smi)
    if profile == "instance-root":
        root = tmp_path / "instance"
        root.mkdir(mode=0o700)
        env[INSTANCE_ROOT_ENV] = str(root)
    out = tmp_path / "out.json"
    subprocess.run(
        [sys.executable, "-c", _DRIVER, str(project), str(out),
         "init", "validate", "plan", "extract", "train"],
        cwd=REPO_ROOT, env=env, check=True, timeout=600,
    )  # fmt: skip
    result = json.loads(out.read_text("utf-8"))
    assert result["codes"] == [0, 0, 0, 0, 0]
    assert not marker.exists()  # nvidia-smi never ran
    assert result["calls"] == []  # no GPU listing or slot construction
    assert result["grant_module"] is False
    assert result["cuda_initialized"] is False


def _args(run_dir: Path) -> argparse.Namespace:
    return argparse.Namespace(run=run_dir, gpus="all", cpu_slots=0, mps=False,
                              device_lock_dir=None, device_lock_mode="private")  # fmt: skip


def _invalid_roots(tmp_path: Path) -> dict[str, str]:
    a_file = tmp_path / "a-file"
    a_file.write_text("x", encoding="utf-8")
    loose = tmp_path / "loose"
    loose.mkdir()
    loose.chmod(0o777)
    return {
        "empty": "",
        "blank": "   ",
        "relative": "instance",
        "missing": str(tmp_path / "missing"),
        "file": str(a_file),
        "writable by others": str(loose),
    }


def test_a_broken_instance_root_never_falls_back_to_operator_gpu_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def listed() -> object:
        raise AssertionError("GPU discovery reached with a broken instance root")

    monkeypatch.setattr(gpu_inventory, "query_gpus", listed)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    for name, value in _invalid_roots(tmp_path).items():
        monkeypatch.setenv(INSTANCE_ROOT_ENV, value)
        with pytest.raises(InstancePreflightError):
            _orchestrate_slots(_args(tmp_path / "run"))
        assert not (tmp_path / "run").exists(), name


def test_a_broken_instance_root_refuses_every_project_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Initialized without an instance root; then every broken value is refused by the commands
    that run the preflight (`plan` only reads and runs nothing)."""
    from tests.project_support import tree

    project = materialize(EXAMPLES / "synthetic-binary", tmp_path / "p")
    monkeypatch.delenv(INSTANCE_ROOT_ENV, raising=False)
    assert run("init", "--project", str(project))[0] == 0
    before = tree(project / "artifacts")
    for value in _invalid_roots(tmp_path).values():
        monkeypatch.setenv(INSTANCE_ROOT_ENV, value)
        for command in ("init", "validate", "extract", "train"):
            code, err = run(command, "--project", str(project))
            assert code == PROJECT_EXIT_REFUSED and "INSTANCE_PREFLIGHT" in str(err), (
                value,
                command,
            )
    assert tree(project / "artifacts") == before  # nothing was written
