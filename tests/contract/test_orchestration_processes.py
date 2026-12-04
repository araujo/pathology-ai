"""SPEC-009 Unit 004: device inventory, allocation locks, lock handoff and process identity.

O14 (simulated `nvidia-smi`, heterogeneous models), external GPU assignment, the host-wide GPU
lock namespace shared by different ledgers, liveness by lock handoff (independent of pids), and
signalling guarded by process start tokens (pid reuse or ambiguous ownership).
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from domain.errors import (
    DeviceLockNamespaceError,
    DeviceSlotBusyError,
    JobSpecError,
    LedgerError,
    ResourceUnavailableError,
)
from domain.orchestration import DeviceClass
from infrastructure.filesystems import require_local
from infrastructure.gpu_inventory import (
    NVIDIA_SMI_ENV,
    DeviceLocks,
    build_slots,
    parse_inventory,
    query_gpus,
    restrict_to_visible,
)
from infrastructure.locking import ExclusiveFileLock
from infrastructure.worker_processes import (
    AttemptAliveError,
    attempt_lock,
    attempt_terminated,
    launch,
    signal_verified,
    start_token,
)
from tests.orchestration_support import GPU_UUIDS, REPO_ROOT, child_env

INVENTORY = (
    f"0, {GPU_UUIDS[0]}, NVIDIA A100-SXM4-80GB, 81920, 550.54.15\n"
    f"1, {GPU_UUIDS[1]}, NVIDIA H100 80GB HBM3, 81559, 550.54.15\n"
    f"2, {GPU_UUIDS[2].lower()}, NVIDIA H100 80GB HBM3, [N/A], 550.54.15\n"
)


def _fake_smi(tmp: Path, body: str, code: int = 0) -> Path:
    exe = tmp / "nvidia-smi"
    exe.write_text(f"#!/bin/sh\ncat <<'EOF'\n{body}EOF\nexit {code}\n")
    exe.chmod(0o755)
    return exe


# --------------------------------------------------------------------------- O14 inventory


def test_o14_inventory_from_a_simulated_nvidia_smi(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(NVIDIA_SMI_ENV, str(_fake_smi(tmp_path, INVENTORY)))
    gpus = query_gpus()
    assert [g.index for g in gpus] == [0, 1, 2]
    assert [g.uuid for g in gpus] == list(GPU_UUIDS)  # normalized spelling
    assert gpus[2].memory_mib is None
    slots = build_slots(gpus, cpu_slots=2, mps=True, hostname="h")
    assert [s.slot_id for s in slots] == [*GPU_UUIDS, "cpu-0", "cpu-1", "mps"]
    assert {s.model for s in slots if s.kind is DeviceClass.CUDA} == {
        "NVIDIA A100-SXM4-80GB",
        "NVIDIA H100 80GB HBM3",
    }
    subset = build_slots(gpus, gpus=GPU_UUIDS[1])
    assert [s.slot_id for s in subset] == [GPU_UUIDS[1]]
    with pytest.raises(JobSpecError):
        build_slots(gpus, gpus="GPU-00000000-0000-4000-8000-0000000000ff")


def test_inventory_failures_are_typed(tmp_path: Path) -> None:
    with pytest.raises(ResourceUnavailableError):
        query_gpus(str(_fake_smi(tmp_path, "boom\n", code=9)))
    with pytest.raises(ResourceUnavailableError):
        parse_inventory("0, not-a-uuid, X, 1, 1\n")
    with pytest.raises(ResourceUnavailableError, match="twice"):
        parse_inventory(INVENTORY + INVENTORY.splitlines()[0] + "\n")
    with pytest.raises(ResourceUnavailableError, match="could not run"):
        query_gpus(str(tmp_path / "absent"))  # an explicitly configured tool must exist


def test_externally_assigned_gpus_are_respected() -> None:
    gpus = parse_inventory(INVENTORY)
    assert restrict_to_visible(gpus, None) == gpus
    assert restrict_to_visible(gpus, "") == ()
    assert restrict_to_visible(gpus, "-1") == ()
    assert [g.index for g in restrict_to_visible(gpus, "2,0")] == [2, 0]
    assert [g.index for g in restrict_to_visible(gpus, GPU_UUIDS[1][4:])] == [1]
    with pytest.raises(JobSpecError, match="refusing to guess"):
        restrict_to_visible(gpus, "7")
    with pytest.raises(JobSpecError):
        restrict_to_visible(gpus, "MIG-1234")


# --------------------------------------------------------------------------- device locks


def test_gpu_locks_are_host_wide_and_cpu_slots_ledger_local(tmp_path: Path) -> None:
    gpus = build_slots(parse_inventory(INVENTORY), cpu_slots=1, hostname="h")
    ledger_a = DeviceLocks(tmp_path / "ns", tmp_path / "run-a")
    ledger_b = DeviceLocks(tmp_path / "ns", tmp_path / "run-b")
    gpu, cpu = gpus[0], gpus[-1]
    assert ledger_a.path(gpu) == ledger_b.path(gpu) == tmp_path / "ns" / f"{GPU_UUIDS[0]}.lock"
    assert ledger_a.path(cpu) != ledger_b.path(cpu)
    held = ledger_a.acquire(gpu)
    try:
        with pytest.raises(DeviceSlotBusyError):
            ledger_b.acquire(gpu)  # another ledger on the same host
        assert ledger_b.acquire(cpu).held  # CPU slots do not conflict across ledgers
    finally:
        held.release()
    assert ledger_b.free(gpu)
    assert ledger_a.path(gpu).exists()  # lock files are permanent


# --------------------------------------------------------------------------- handoff


_SLEEPER = "import time\nwhile True:\n    time.sleep(1)\n"


def test_handoff_keeps_the_lock_exactly_as_long_as_the_child(tmp_path: Path) -> None:
    lock = attempt_lock(tmp_path, "a1")
    lock.acquire()
    proc = launch(
        [sys.executable, "-c", _SLEEPER],
        env=child_env(),
        cwd=REPO_ROOT,
        log_path=tmp_path / "log",
        handoff=(lock,),
    )
    try:
        assert not lock.held  # relinquished by this process ...
        assert not attempt_terminated(tmp_path, "a1")  # ... yet held by the child
        token = start_token(proc.pid)
        assert token is not None
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)
        assert attempt_terminated(tmp_path, "a1")  # the kernel released it at exit
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert lock.path.exists()


_ADOPT = """
import os, sys
from pathlib import Path
from infrastructure.locking import ExclusiveFileLock
from infrastructure.worker_processes import AttemptAliveError
lock = ExclusiveFileLock.adopt(int(sys.argv[1]), Path(sys.argv[2]), what="attempt",
                               busy=AttemptAliveError)
print("ADOPTED", lock.held, flush=True)
sys.stdin.readline()
"""


def test_worker_adopts_the_inherited_lock_and_rejects_a_foreign_descriptor(tmp_path: Path) -> None:
    lock = attempt_lock(tmp_path, "a2")
    lock.acquire()
    fd = lock.descriptor()
    proc = subprocess.Popen(
        [sys.executable, "-c", _ADOPT, str(fd), str(lock.path)],
        cwd=REPO_ROOT,
        env=child_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        pass_fds=(fd,),
        start_new_session=True,
    )
    lock.relinquish()
    assert proc.stdout is not None and proc.stdout.readline().strip() == "ADOPTED True"
    assert not attempt_terminated(tmp_path, "a2")
    proc.communicate("\n", timeout=30)
    assert attempt_terminated(tmp_path, "a2")
    other = tmp_path / "other.lock"
    other.write_text("")
    with open(other, "rb") as f, pytest.raises(Exception, match="not the lock file"):
        ExclusiveFileLock.adopt(f.fileno(), lock.path, what="attempt", busy=AttemptAliveError)


# --------------------------------------------------------------------------- process identity


def test_signalling_requires_the_recorded_process_identity(tmp_path: Path) -> None:
    proc = subprocess.Popen([sys.executable, "-c", _SLEEPER], start_new_session=True)
    try:
        token = start_token(proc.pid)
        assert token is not None and token == start_token(proc.pid)
        # A recorded token from another process (pid reuse) never matches: nothing is sent.
        assert not signal_verified(proc.pid, token + "-other", signal.SIGKILL)
        time.sleep(0.2)
        assert proc.poll() is None
        assert signal_verified(proc.pid, token, signal.SIGKILL)
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert start_token(proc.pid) is None
    assert not signal_verified(proc.pid, token, signal.SIGKILL)


def test_attempt_lock_busy_error_is_typed(tmp_path: Path) -> None:
    lock = attempt_lock(tmp_path, "a3")
    lock.acquire()
    try:
        with pytest.raises(AttemptAliveError):
            attempt_lock(tmp_path, "a3").acquire()
    finally:
        lock.release()


def test_network_filesystems_are_refused(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import infrastructure.filesystems as fs

    assert require_local(tmp_path, "the run root")
    monkeypatch.setattr(fs, "filesystem_type", lambda path: "nfs4")
    with pytest.raises(LedgerError, match="network"):
        fs.require_local(tmp_path, "the run root")
    monkeypatch.setattr(fs, "filesystem_type", lambda path: None)
    with pytest.raises(LedgerError, match="cannot be determined"):
        fs.require_local(tmp_path, "the run root")


# --------------------------------------------------------------------------- O-C4 namespace


def _shared_dir(tmp: Path, mode: int = 0o2770) -> Path:
    d = tmp / "shared-locks"
    d.mkdir()
    os.chmod(d, mode)
    return d


def test_oc4_private_namespace_is_created_owner_only(tmp_path: Path) -> None:
    from infrastructure.gpu_inventory import DeviceLockMode, validate_namespace

    d = tmp_path / "private"
    validate_namespace(d, DeviceLockMode.PRIVATE)
    assert stat_mode(d) == 0o700
    os.chmod(d, 0o770)
    with pytest.raises(DeviceLockNamespaceError, match="writable by nobody else"):
        validate_namespace(d, DeviceLockMode.PRIVATE)


def test_oc4_private_namespace_of_another_user_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import infrastructure.gpu_inventory as gi

    d = tmp_path / "private"
    d.mkdir(mode=0o700)
    monkeypatch.setattr(os, "geteuid", lambda: os.getuid() + 4242)
    with pytest.raises(DeviceLockNamespaceError, match="owned by this user"):
        gi.validate_namespace(d, gi.DeviceLockMode.PRIVATE)


def test_oc4_a_symlinked_namespace_is_refused(tmp_path: Path) -> None:
    from infrastructure.gpu_inventory import DeviceLockMode, validate_namespace

    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    link = tmp_path / "link"
    link.symlink_to(real)
    for mode in DeviceLockMode:
        with pytest.raises(DeviceLockNamespaceError, match="not a real directory"):
            validate_namespace(link, mode)


@pytest.mark.parametrize(
    "mode,match",
    [(0o0770, "setgid"), (0o2750, "group rwx"), (0o2777, "world-writable")],
)
def test_oc4_unsafe_shared_namespaces_fail_closed(tmp_path: Path, mode: int, match: str) -> None:
    from infrastructure.gpu_inventory import DeviceLockMode, validate_namespace

    d = _shared_dir(tmp_path, mode)
    with pytest.raises(DeviceLockNamespaceError, match=match):
        validate_namespace(d, DeviceLockMode.SHARED)


def test_oc4_a_missing_shared_namespace_is_never_created(tmp_path: Path) -> None:
    from infrastructure.gpu_inventory import DeviceLockMode, validate_namespace

    with pytest.raises(DeviceLockNamespaceError, match="does not exist"):
        validate_namespace(tmp_path / "absent", DeviceLockMode.SHARED)
    assert not (tmp_path / "absent").exists()


def test_oc4_a_shared_namespace_of_a_foreign_group_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import infrastructure.gpu_inventory as gi

    d = _shared_dir(tmp_path)
    monkeypatch.setattr(os, "getgroups", lambda: [])
    monkeypatch.setattr(os, "getegid", lambda: os.stat(d).st_gid + 4242)
    with pytest.raises(DeviceLockNamespaceError, match="not in the group"):
        gi.validate_namespace(d, gi.DeviceLockMode.SHARED)


def test_oc4_a_valid_shared_namespace_creates_group_lock_files(tmp_path: Path) -> None:
    from infrastructure.gpu_inventory import DeviceLockMode

    d = _shared_dir(tmp_path)
    slots = build_slots(parse_inventory(INVENTORY), hostname="h")
    locks = DeviceLocks(d, tmp_path / "run", DeviceLockMode.SHARED)
    held = locks.acquire(slots[0])
    try:
        assert stat_mode(locks.path(slots[0])) == 0o660  # usable by every group member
        assert os.stat(locks.path(slots[0])).st_gid == os.stat(d).st_gid
    finally:
        held.release()
    os.chmod(locks.path(slots[0]), 0o644)  # a lock file other members could not lock
    with pytest.raises(DeviceLockNamespaceError, match="group read-write"):
        DeviceLocks(d, tmp_path / "run", DeviceLockMode.SHARED)


def test_oc4_a_managed_supervisor_fails_closed_without_its_namespace(tmp_path: Path) -> None:
    from bootstrap import build_supervisor
    from tests.orchestration_support import cpu_slots

    with pytest.raises(DeviceLockNamespaceError):
        build_supervisor(
            tmp_path / "run",
            slots=cpu_slots(1),
            device_lock_directory=tmp_path / "not-provisioned",
            device_lock_mode="shared",
        )
    # Nothing was owned or created: the ledger is free and the namespace still absent.
    assert not (tmp_path / "not-provisioned").exists()
    from infrastructure.ledger import JobLedger

    JobLedger.open_owner(tmp_path / "run").close()


def stat_mode(path: Path) -> int:
    return os.stat(path).st_mode & 0o7777


# --------------------------------------------------------------------------- O-C5 pools


def test_oc5_pool_authority_rules(tmp_path: Path) -> None:
    from infrastructure.storage_pools import StoragePools

    a, b = StoragePools(tmp_path, "ledger-a"), StoragePools(tmp_path, "ledger-b")
    assert a.acquire("fs1") and a.owner("fs1") == "ledger-a"
    assert not b.acquire("fs1")  # a live authority
    writer = a.writer("fs1")  # a's worker writes ...
    a.release_all()  # ... and a's supervisor dies
    assert not b.acquire("fs1")  # another ledger's writer is still live
    a2 = StoragePools(tmp_path, "ledger-a")
    assert a2.acquire("fs1")  # a restart of the owning ledger adopts its own writers
    a2.release_all()
    writer.release()  # the writer ends
    assert b.acquire("fs1") and b.owner("fs1") == "ledger-b"
    assert not StoragePools(tmp_path, "ledger-a").acquire("fs1")
    assert StoragePools(tmp_path, "ledger-a").acquire("fs2")  # pools are per filesystem
    b.release_all()
