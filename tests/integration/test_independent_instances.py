"""SPEC-010 Unit 010-004 (TASK-010-004 §7, §8, §11.1; A8–A14, A18): independent researcher
instances and the notebook lifecycle, with real processes.

* Two instances (separate instance roots, hence separate private namespaces) run two projects
  over different synthetic tissue datasets and tasks concurrently, in separate processes.
* A command holding a project is contended by another (fail fast, exit 5); the holder is then
  killed with SIGKILL during extraction; the re-run reuses the finalized store, resumes the
  partial one from its verified chunks and creates the rest.
* A training killed mid-epoch publishes nothing; the re-run trains from the beginning (SPEC-009
  N-8: no optimizer-state continuation) and publishes the same checkpoint an uninterrupted run
  publishes.
* The storage preflight refuses unsupported filesystems through the CLI.

SYNTHETIC slides, invented labels, random-weight `torch-fixture` encoder: engineering evidence only.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch", reason="optional extra pathology-ai[embedding]")
pytest.importorskip("pylibCZIrw", reason="optional extra pathology-ai[czi]")

from cli import PROJECT_EXIT_BUSY, PROJECT_EXIT_REFUSED  # noqa: E402
from infrastructure.filesystems import filesystem_type  # noqa: E402
from infrastructure.instance import INSTANCE_ROOT_ENV  # noqa: E402
from tests.conftest import REPO_ROOT  # noqa: E402
from tests.project_support import EXAMPLES, edit, materialize, run, tree, variant  # noqa: E402

pytestmark = pytest.mark.filterwarnings("error")
STAGES = ("init", "validate", "extract", "train", "evaluate", "report")

_DRIVER = """
import json, sys, time
from cli import project_main
project, barrier, out = sys.argv[1], sys.argv[2], sys.argv[3]
from pathlib import Path
while not Path(barrier).exists():
    time.sleep(0.01)
start = time.time()
codes = [project_main([c, "--project", project]) for c in sys.argv[4:]]
Path(out).write_text(json.dumps({"codes": codes, "start": start, "end": time.time()}))
"""

_PAUSE = """
import sys, time
mode, project, at = sys.argv[1], sys.argv[2], int(sys.argv[3])
if mode == "extract":
    import infrastructure.embedding_store as es
    real, stores = es.NumpyEmbeddingStore.commit_chunk, []
    def commit(self, i):
        c = real(self, i)
        sid = self.header.store_id
        if sid not in stores:
            stores.append(sid)
        if len(stores) == 2 and i == at:
            print("PAUSED", sid, i, flush=True); time.sleep(600)
        return c
    es.NumpyEmbeddingStore.commit_chunk = commit
else:
    import application.mil_training as mt
    real = mt.batch_order
    def order(ids, seed, epoch):
        if epoch == at:
            print("PAUSED", epoch, flush=True); time.sleep(600)
        return real(ids, seed, epoch)
    mt.batch_order = order
from cli import project_main
sys.exit(project_main([mode, "--project", project]))
"""


def _env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != INSTANCE_ROOT_ENV}
    env["PYTHONPATH"] = str(REPO_ROOT)
    env.update(extra)
    return env


def _instance(root: Path) -> Path:
    root.mkdir(mode=0o700, parents=True)
    return root


def _paused(mode: str, project: Path, at: int, env: dict[str, str]) -> subprocess.Popen[str]:
    child = subprocess.Popen(
        [sys.executable, "-c", _PAUSE, mode, str(project), str(at)],
        cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )  # fmt: skip
    assert child.stdout is not None
    line = child.stdout.readline()
    if not line.startswith("PAUSED"):
        child.kill()
        raise AssertionError(f"child did not pause: {line!r} {child.stderr.read()[-2000:]}")  # type: ignore[union-attr]
    return child


def _kill(child: subprocess.Popen[str]) -> None:
    os.kill(child.pid, signal.SIGKILL)
    child.communicate(timeout=30)  # drains and closes the pipes
    assert child.returncode == -signal.SIGKILL


def _stores(project: Path) -> set[str]:
    return {p.name for p in (project / "artifacts" / "stores").iterdir() if p.name != ".locks"}


# --------------------------------------------------------------------------- A11, A18


def test_two_instances_run_two_projects_concurrently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A11, scenarios 1–3: binary breast-marker and multiclass lung-subtype projects in two
    instance roots, started together in separate processes; disjoint writable state."""
    runs = {}
    barrier = tmp_path / "go"
    for name in ("binary", "multiclass"):
        root = _instance(tmp_path / f"instance-{name}")
        project = materialize(EXAMPLES / f"synthetic-{name}", root / "projects" / name)
        out = tmp_path / f"{name}.json"
        child = subprocess.Popen(
            [sys.executable, "-c", _DRIVER, str(project), str(barrier), str(out), *STAGES],
            cwd=REPO_ROOT, env=_env(**{INSTANCE_ROOT_ENV: str(root)}),
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
        )  # fmt: skip
        runs[name] = (root, project, out, child)
    barrier.touch()
    timing = {}
    for name, (_, _, out, child) in runs.items():
        _, err = child.communicate(timeout=600)
        assert child.returncode == 0, err[-3000:]
        timing[name] = json.loads(out.read_text("utf-8"))
        assert timing[name]["codes"] == [0] * len(STAGES)
    a, b = timing["binary"], timing["multiclass"]
    assert a["start"] < b["end"] and b["start"] < a["end"]  # the executions overlapped
    (ra, pa, _, _), (rb, pb, _, _) = runs["binary"], runs["multiclass"]
    # each instance's writable state stays inside it; nothing of one is in the other
    assert not (set(tree(ra)) & set(tree(rb)))
    for root, project in ((ra, pa), (rb, pb)):
        assert {p.name for p in root.iterdir()} == {"projects"}  # no shared state written
        reports = list((project / "artifacts" / "reports").rglob("*.json"))
        assert reports and all(project in r.parents for r in reports)
        monkeypatch.setenv(INSTANCE_ROOT_ENV, str(root))
        code, body = run("validate", "--project", str(project))
        assert code == 0 and isinstance(body, dict) and body["preflight"]["refusals"] == []
        seen = body["preflight"]["instance"]
        assert seen["profile"] == "independent instance" and seen["root"] == str(root.resolve())
        assert seen["lock_namespace"] == str(root.resolve() / "locks")
        assert "does not coordinate researchers" in seen["coordination"]
    assert _stores(pa).isdisjoint(_stores(pb))


# --------------------------------------------------------------------------- A12, A13


def test_contention_and_an_interrupted_extraction_recover_safely(tmp_path: Path) -> None:
    """A12, A13, scenarios 4–5."""
    project = materialize(EXAMPLES / "synthetic-multiclass", tmp_path / "p")
    batch4 = {"stage": "embed", "key": "batch_size", "value": 4}  # several chunks per store
    edit(project, lambda d: d["extraction"]["overrides"].append(batch4))
    assert run("init", "--project", str(project))[0] == 0
    child = _paused("extract", project, 1, _env())
    try:
        code, err = run("extract", "--project", str(project))  # contention: fail fast
        assert code == PROJECT_EXIT_BUSY and "PROJECT_BUSY" in str(err)
        code, err = run("train", "--project", str(project))
        assert code == PROJECT_EXIT_BUSY
    finally:
        _kill(child)
    stores = project / "artifacts" / "stores"
    present = sorted(_stores(project))
    finalized = [s for s in present if (stores / s / "manifest.json").exists()]
    partial = [s for s in present if s not in finalized]
    assert len(finalized) == 1 and len(partial) == 1
    before = tree(stores / finalized[0])
    assert not (project / "artifacts" / "runs" / "extractions").exists()  # no index published
    phases = sorted(p.name for p in (project / "artifacts" / "runs" / "attempts").glob("*.json"))
    assert len(phases) == 1 and phases[0].endswith(".started.json")  # killed: never finished
    code, body = run("extract", "--project", str(project))  # the lock was released by the kill
    assert code == 0 and isinstance(body, dict)
    slides = body["slides"]
    assert body["stores"] == {"created": slides - 2, "resumed": 1, "reused_in_project": 1}
    assert tree(stores / finalized[0]) == before  # the finalized store was not touched
    again = run("extract", "--project", str(project))[1]
    assert isinstance(again, dict) and again["reused_index"] is True


# --------------------------------------------------------------------------- A14


def test_an_interrupted_training_restarts_from_the_beginning(tmp_path: Path) -> None:
    """A14, scenario 6: SIGKILL in epoch 3 publishes nothing; the re-run trains from epoch 0 and
    publishes the checkpoint an uninterrupted run of the same configuration publishes."""
    reference = materialize(EXAMPLES / "synthetic-binary", tmp_path / "reference")
    for stage in ("init", "extract", "train"):
        assert run(stage, "--project", str(reference))[0] == 0
    expected = run("train", "--project", str(reference))[1]
    project = variant(reference, tmp_path / "p")  # same dataset, slides and checkpoint
    for stage in ("init", "extract"):
        assert run(stage, "--project", str(project))[0] == 0
    checkpoints = project / "artifacts" / "checkpoints"
    before = tree(checkpoints)
    _kill(_paused("train", project, 3, _env()))
    published = {
        k: v for k, v in tree(checkpoints).items() if "staging" not in k and ".locks" not in k
    }
    assert published == {k: v for k, v in before.items() if "staging" not in k}  # nothing published
    code, body = run("train", "--project", str(project))
    assert code == 0 and isinstance(body, dict) and isinstance(expected, dict)
    assert body["reused_checkpoint"] is False and body["epochs_run"] == expected["epochs_run"]
    assert body["experiment_identity"] == expected["experiment_identity"]
    assert body["checkpoint_id"] == expected["checkpoint_id"]  # same result, from epoch 0
    assert run("evaluate", "--project", str(project))[0] == 0


# --------------------------------------------------------------------------- A8–A10 via the CLI


def test_the_project_cli_applies_the_storage_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = materialize(EXAMPLES / "synthetic-binary", tmp_path / "p")
    assert run("init", "--project", str(project))[0] == 0
    real = filesystem_type
    wsi = str((project / "wsi").resolve())

    def remote(path: Path) -> str | None:
        return "nfs4" if str(path).startswith(wsi) else real(path)

    monkeypatch.setattr("infrastructure.instance.filesystem_type", remote)
    code, body = run("validate", "--project", str(project))
    assert code == 0 and isinstance(body, dict)  # validate reports; it does not refuse
    assert any("D-13" in r for r in body["preflight"]["refusals"])
    code, err = run("extract", "--project", str(project))
    assert code == PROJECT_EXIT_REFUSED and "INSTANCE_PREFLIGHT" in str(err)
    assert "remote WSI sources" in str(err) and not _stores(project)

    def ephemeral(path: Path) -> str | None:
        return "overlay" if str(path).startswith(str(project.resolve() / "artifacts")) else "ext4"

    monkeypatch.setattr("infrastructure.instance.filesystem_type", ephemeral)
    monkeypatch.setattr("platform.system", lambda: "Linux")
    code, err = run("extract", "--project", str(project))
    assert code == PROJECT_EXIT_REFUSED and "ephemeral_storage_acknowledged" in str(err)
    edit(project, lambda d: d["artifacts"].update(ephemeral_storage_acknowledged=True))
    code, body = run("validate", "--project", str(project))
    assert code == 0 and isinstance(body, dict) and body["preflight"]["refusals"] == []
    assert any("engineering use only" in w for w in body["preflight"]["warnings"])
    assert body["config_id"]  # the acknowledgement is operational: see the identity test below


def test_the_acknowledgement_never_enters_an_identity(tmp_path: Path) -> None:
    project = materialize(EXAMPLES / "synthetic-binary", tmp_path / "p")
    assert run("init", "--project", str(project))[0] == 0
    before = run("validate", "--project", str(project))[1]
    edit(project, lambda d: d["artifacts"].update(ephemeral_storage_acknowledged=True))
    after = run("validate", "--project", str(project))[1]
    assert isinstance(before, dict) and isinstance(after, dict)
    for key in ("config_id", "science_id", "extraction_id"):
        assert before[key] == after[key]
