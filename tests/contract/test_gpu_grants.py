"""SPEC-010 Unit 010-004 (F-10-1, D-15; TASK-010-004 §5, A1–A7, scenarios 7–10): explicit GPU
grants of independent researcher instances.

A synthetic inventory of eight GPUs (a fake `nvidia-smi`, `$PATHOLOGY_AI_NVIDIA_SMI`); grants from
`CUDA_VISIBLE_DEVICES` and the instance grant file. No CUDA is initialized and no NVIDIA workload
runs: these tests show the selection logic only and are not hardware certification.
"""

from __future__ import annotations

import argparse
import os
import stat
from pathlib import Path

import pytest

from cli import _orchestrate_slots
from domain.errors import (
    DeviceLockNamespaceError,
    GpuGrantError,
    InstancePreflightError,
    JobSpecError,
)
from domain.orchestration import DeviceClass
from infrastructure.gpu_grant import (
    GRANT_FILE,
    GRANT_SCHEMA,
    effective_grant,
    ensure_lock_namespace,
    read_grant_file,
    select_gpus,
)
from infrastructure.gpu_inventory import NVIDIA_SMI_ENV, parse_inventory
from infrastructure.instance import INSTANCE_ROOT_ENV

UUIDS = [f"GPU-00000000-0000-4000-8000-{i:012x}" for i in range(8)]
INVENTORY = "".join(f"{i}, {u}, NVIDIA H100 80GB HBM3, 81559, 580.65.06\n" for i, u in
                    enumerate(UUIDS))  # fmt: skip
DEVICES = parse_inventory(INVENTORY)


def _grant(tmp_path: Path, gpus: list[str], statement: str | None = None) -> Path:
    path = tmp_path / GRANT_FILE
    body = f"schema: {GRANT_SCHEMA}\ngpus: [{', '.join(gpus)}]\n"
    if statement is not None:
        body += f"statement: {statement!r}\n"
    path.write_text(body, encoding="utf-8")
    return path


def _uuids(devices: tuple[object, ...]) -> list[str]:
    return [d.uuid for d in devices]  # type: ignore[attr-defined]


# --------------------------------------------------------------------------- A1, A2


def test_no_grant_means_zero_gpus(tmp_path: Path) -> None:
    """A1, scenario 8: eight host GPUs, neither restriction present: zero authorized GPUs."""
    grant = effective_grant(DEVICES, None, tmp_path / GRANT_FILE)  # file absent
    assert grant.devices == () and grant.sources == ()
    assert select_gpus(grant, "none") == ()
    with pytest.raises(GpuGrantError, match="no GPU is granted.*no fallback to CPU"):
        select_gpus(grant, "all")
    with pytest.raises(GpuGrantError, match="1 GPU.*granted 0"):
        select_gpus(grant, "1")


@pytest.mark.parametrize("visible", ["", "-1", " , "])
def test_empty_or_disabled_visibility_exposes_no_gpu(tmp_path: Path, visible: str) -> None:
    """A2: explicit empty or disabled visibility stays disabled, also with a grant file."""
    grant = effective_grant(DEVICES, visible, None)
    assert grant.devices == () and grant.sources == ("CUDA_VISIBLE_DEVICES",)
    with pytest.raises(GpuGrantError, match="outside CUDA_VISIBLE_DEVICES"):
        effective_grant(DEVICES, visible, _grant(tmp_path, [UUIDS[0]]))
    empty = effective_grant(DEVICES, visible, _grant(tmp_path, []))
    assert empty.devices == ()


# --------------------------------------------------------------------------- A3, A5


def test_single_and_multiple_gpu_grants_are_respected(tmp_path: Path) -> None:
    """A3, A5, scenario 7: a grant of two among eight; `all` means the two."""
    two = effective_grant(DEVICES, f"{UUIDS[5]},{UUIDS[2]}", None)
    assert _uuids(select_gpus(two, "all")) == [UUIDS[5], UUIDS[2]]
    assert _uuids(select_gpus(two, "1")) == [UUIDS[5]]
    by_index = effective_grant(DEVICES, "3", None)  # the environment's own spelling
    assert _uuids(select_gpus(by_index, "all")) == [UUIDS[3]]
    from_file = effective_grant(DEVICES, None, _grant(tmp_path, [UUIDS[6], UUIDS[7]], "alloc 42"))
    assert _uuids(select_gpus(from_file, "all")) == [UUIDS[6], UUIDS[7]]
    assert from_file.sources == ("grant file",) and from_file.statement == "alloc 42"
    narrowed = effective_grant(DEVICES, ",".join(UUIDS[:4]), _grant(tmp_path, [UUIDS[1]]))
    assert _uuids(narrowed.devices) == [UUIDS[1]]  # the file narrows the environment
    assert narrowed.sources == ("CUDA_VISIBLE_DEVICES", "grant file")
    summary = narrowed.summary()
    assert summary["granted"] == 1 and "not proof of authorization" in str(summary["note"])


# --------------------------------------------------------------------------- A4, A6


def test_excess_requests_invalid_identifiers_and_conflicts_are_refused(tmp_path: Path) -> None:
    """A4, scenario 9; A6, scenario 10."""
    two = effective_grant(DEVICES, f"{UUIDS[0]},{UUIDS[1]}", None)
    with pytest.raises(GpuGrantError, match="3 GPU.*granted 2.*no silent downgrade"):
        select_gpus(two, "3")
    for physical in (UUIDS[0], f"{UUIDS[0]},{UUIDS[1]}", "0,1", "GPU-0", "-1"):
        with pytest.raises(GpuGrantError, match="physical GPU indexes and UUIDs"):
            select_gpus(two, physical)
    # the environment's entries must name one GPU each (MIG and prefixes refused, existing rule)
    for bad in ("MIG-GPU-00000000-0000-4000-8000-000000000000/1/0", "GPU-0000", "9"):
        with pytest.raises(GpuGrantError, match="CUDA_VISIBLE_DEVICES"):
            effective_grant(DEVICES, bad, None)
    # scenario 10: a grant file trying to widen the environment's two GPUs to four
    with pytest.raises(GpuGrantError, match="outside CUDA_VISIBLE_DEVICES.*never widen"):
        effective_grant(DEVICES, f"{UUIDS[0]},{UUIDS[1]}", _grant(tmp_path, UUIDS[:4]))
    with pytest.raises(GpuGrantError, match="does not report"):
        effective_grant(
            DEVICES, None, _grant(tmp_path, ["GPU-00000000-0000-4000-8000-0000000000ff"])
        )
    for body, match in (
        ("gpus: []\n", "schema"),
        (f"schema: {GRANT_SCHEMA}\ngpus: [0, 1]\n", "list of GPU UUIDs"),
        (f"schema: {GRANT_SCHEMA}\ngpus: ['0']\n", "UUIDs"),
        (f"schema: {GRANT_SCHEMA}\ngpus: [{UUIDS[0]}, {UUIDS[0]}]\n", "twice"),
        (f"schema: {GRANT_SCHEMA}\ngpus: []\nowner: me\n", "keys"),
        ("[unclosed\n", "unreadable"),
    ):
        path = tmp_path / GRANT_FILE
        path.write_text(body, encoding="utf-8")
        with pytest.raises(GpuGrantError, match=match):
            read_grant_file(path)


# --------------------------------------------------------------------------- CLI profile


def _args(run: Path, gpus: str = "all", **kw: object) -> argparse.Namespace:
    base = {"run": run, "gpus": gpus, "cpu_slots": 0, "mps": False, "device_lock_dir": None,
            "device_lock_mode": None}  # fmt: skip
    return argparse.Namespace(**{**base, **kw})


@pytest.fixture
def host(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    smi = tmp_path / "nvidia-smi"
    smi.write_text(f"#!/bin/sh\ncat <<'EOF'\n{INVENTORY}EOF\n")
    smi.chmod(0o755)
    monkeypatch.setenv(NVIDIA_SMI_ENV, str(smi))
    for name in ("CUDA_VISIBLE_DEVICES", INSTANCE_ROOT_ENV, "PATHOLOGY_AI_DEVICE_LOCK_DIR",
                 "PATHOLOGY_AI_DEVICE_LOCK_MODE"):  # fmt: skip
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def _instance(host: Path, monkeypatch: pytest.MonkeyPatch, name: str = "instance") -> Path:
    root = host / name
    root.mkdir(mode=0o700)
    monkeypatch.setenv(INSTANCE_ROOT_ENV, str(root))
    return root


def test_operator_managed_behaviour_is_unchanged(
    host: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A7: without an instance root, `--gpus all` keeps the SPEC-009 meaning (every listed GPU,
    restricted by CUDA_VISIBLE_DEVICES) and the lock options pass through unchanged."""
    slots, lock_dir, mode = _orchestrate_slots(_args(host / "run", device_lock_mode="shared"))
    assert [s.slot_id for s in slots] == UUIDS and (lock_dir, mode) == (None, "shared")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,4")
    slots, _, _ = _orchestrate_slots(_args(host / "run"))
    assert [s.slot_id for s in slots] == [UUIDS[1], UUIDS[4]]
    with pytest.raises(JobSpecError, match="not available"):  # restricted, as before
        _orchestrate_slots(_args(host / "run", gpus=UUIDS[7]))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    slots, _, _ = _orchestrate_slots(_args(host / "run", gpus=UUIDS[7]))
    assert [s.slot_id for s in slots] == [UUIDS[7]]  # operator UUID selection unchanged


def test_instance_profile_selects_only_granted_gpus(
    host: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenarios 7–10 through the supervisor's slot selection, with the instance's private
    lock namespace; nothing falls back to CPU."""
    root = _instance(host, monkeypatch)
    run = root / "runs" / "r1"
    with pytest.raises(GpuGrantError, match="no GPU is granted"):  # scenario 8
        _orchestrate_slots(_args(run))
    slots, lock_dir, mode = _orchestrate_slots(_args(run, gpus="none", cpu_slots=1))
    assert [s.kind for s in slots] == [DeviceClass.CPU]  # explicitly requested, not a fallback
    assert (lock_dir, mode) == (root / "locks", "private")
    assert stat.S_IMODE(os.stat(root / "locks").st_mode) == 0o700
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", f"{UUIDS[2]},{UUIDS[3]}")  # scenario 7
    slots, _, _ = _orchestrate_slots(_args(run))
    assert [s.slot_id for s in slots] == [UUIDS[2], UUIDS[3]]
    with pytest.raises(GpuGrantError, match="3 GPU.*granted 2"):  # scenario 9
        _orchestrate_slots(_args(run, gpus="3"))
    with pytest.raises(GpuGrantError, match="physical"):
        _orchestrate_slots(_args(run, gpus=UUIDS[5]))
    _grant(root, [UUIDS[3], UUIDS[6]])  # scenario 10: tries to add a GPU outside the env
    with pytest.raises(GpuGrantError, match="outside CUDA_VISIBLE_DEVICES"):
        _orchestrate_slots(_args(run))
    _grant(root, [UUIDS[3]])
    slots, _, _ = _orchestrate_slots(_args(run))
    assert [s.slot_id for s in slots] == [UUIDS[3]]


def test_instance_lock_namespace_is_private_and_unambiguous(
    host: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _instance(host, monkeypatch)
    with pytest.raises(InstancePreflightError, match="private lock mode"):
        _orchestrate_slots(_args(root / "run", gpus="none", cpu_slots=1, device_lock_mode="shared"))
    with pytest.raises(InstancePreflightError, match="device-lock-dir"):
        _orchestrate_slots(_args(root / "run", gpus="none", cpu_slots=1,
                                 device_lock_dir=host / "elsewhere"))  # fmt: skip
    monkeypatch.setenv("PATHOLOGY_AI_DEVICE_LOCK_DIR", str(host / "shared-locks"))
    with pytest.raises(InstancePreflightError, match="points outside the instance"):
        ensure_lock_namespace(root)
    monkeypatch.delenv("PATHOLOGY_AI_DEVICE_LOCK_DIR")
    (root / "locks").chmod(0o777)  # created 0700 by the refused call above
    with pytest.raises(DeviceLockNamespaceError, match="writable by nobody else"):
        ensure_lock_namespace(root)


def test_the_instance_root_itself_is_checked(host: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(INSTANCE_ROOT_ENV, "relative/path")
    with pytest.raises(InstancePreflightError, match="absolute"):
        _orchestrate_slots(_args(host / "run"))
    monkeypatch.setenv(INSTANCE_ROOT_ENV, str(host / "missing"))
    with pytest.raises(InstancePreflightError, match="not an existing directory"):
        _orchestrate_slots(_args(host / "run"))
    loose = host / "loose"
    loose.mkdir()
    loose.chmod(0o777)
    monkeypatch.setenv(INSTANCE_ROOT_ENV, str(loose))
    with pytest.raises(InstancePreflightError, match="writable by other users"):
        _orchestrate_slots(_args(host / "run"))
