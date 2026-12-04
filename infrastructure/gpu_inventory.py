"""Device inventory and host-wide device allocation locks (SPEC-009 Unit 004).

**Inventory without CUDA.** GPUs are listed with `nvidia-smi --query-gpu=…` in a subprocess. The
supervisor never imports torch and never initializes CUDA. `$PATHOLOGY_AI_NVIDIA_SMI` names
another executable (tests use a fake one producing synthetic, heterogeneous inventories).

**Externally assigned GPUs are respected.** If the supervisor's own environment sets
`CUDA_VISIBLE_DEVICES` (a batch system or an operator assigned GPUs), the inventory is restricted
to those entries (indexes or UUIDs). An empty value or `-1` means no GPU. An entry that matches
no GPU fails closed.

**Allocation locks.** One persistent lock file per physical GPU, keyed by its UUID, in a
host-local namespace shared by every ledger on the host (`$PATHOLOGY_AI_DEVICE_LOCK_DIR`,
default `/var/tmp/pathology-ai/device-locks`). MPS has one host-wide lock. CPU slots are logical
and use ledger-local locks. The supervisor acquires a device lock before it spawns a worker and
hands the locked descriptor to the worker (`ExclusiveFileLock.relinquish`), so the lock lives
exactly as long as the worker process. Lock files are never deleted or replaced.

These locks coordinate pathology-ai processes only. No exclusivity is claimed against other
applications using the same GPU (an operator or a batch system must assign GPUs for that).
"""

from __future__ import annotations

import csv
import io
import os
import shutil
import socket
import stat
import subprocess
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from domain.errors import (
    DeviceLockNamespaceError,
    DeviceSlotBusyError,
    JobSpecError,
    ResourceUnavailableError,
)
from domain.orchestration import DeviceClass, Slot, cuda_slot, host_slot, normalize_gpu_uuid
from infrastructure.locking import ExclusiveFileLock, lock_path

NVIDIA_SMI_ENV = "PATHOLOGY_AI_NVIDIA_SMI"
DEVICE_LOCK_DIR_ENV = "PATHOLOGY_AI_DEVICE_LOCK_DIR"
DEVICE_LOCK_MODE_ENV = "PATHOLOGY_AI_DEVICE_LOCK_MODE"
DEFAULT_DEVICE_LOCK_DIR = Path("/var/tmp/pathology-ai/device-locks")
QUERY = (
    "--query-gpu=index,uuid,name,memory.total,driver_version",
    "--format=csv,noheader,nounits",
)


@dataclass(frozen=True, slots=True)
class GpuDevice:
    index: int
    uuid: str  # normalized "GPU-<uuid>"
    name: str
    memory_mib: int | None
    driver: str | None


def parse_inventory(text: str) -> tuple[GpuDevice, ...]:
    devices = []
    for row in csv.reader(io.StringIO(text)):
        if not row or not "".join(row).strip():
            continue
        if len(row) != 5:
            raise ResourceUnavailableError(f"unexpected nvidia-smi row: {row!r}")
        index, uuid, name, memory, driver = (c.strip() for c in row)
        try:
            devices.append(
                GpuDevice(
                    int(index),
                    normalize_gpu_uuid(uuid),
                    name,
                    int(float(memory)) if memory not in ("", "[N/A]") else None,
                    driver or None,
                )
            )
        except (ValueError, JobSpecError) as exc:
            raise ResourceUnavailableError(f"unexpected nvidia-smi row {row!r}: {exc}") from None
    uuids = [d.uuid for d in devices]
    if len(set(uuids)) != len(uuids):
        raise ResourceUnavailableError("nvidia-smi reported a GPU UUID twice")
    return tuple(devices)


def query_gpus(executable: str | None = None, timeout: float = 30.0) -> tuple[GpuDevice, ...]:
    """The host's GPUs, or () when no NVIDIA tooling is installed."""
    exe = executable or os.environ.get(NVIDIA_SMI_ENV) or shutil.which("nvidia-smi")
    if exe is None:
        return ()
    try:
        out = subprocess.run(
            [exe, *QUERY], capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ResourceUnavailableError(f"nvidia-smi could not run: {exc}") from None
    if out.returncode != 0:
        raise ResourceUnavailableError(f"nvidia-smi failed: {out.stderr.strip()[:500]}")
    return parse_inventory(out.stdout)


def restrict_to_visible(
    devices: tuple[GpuDevice, ...], visible: str | None
) -> tuple[GpuDevice, ...]:
    """Honour an externally set `CUDA_VISIBLE_DEVICES` (indexes or UUIDs, comma-separated)."""
    if visible is None:
        return devices
    entries = [e.strip() for e in visible.split(",") if e.strip()]
    if not entries or entries == ["-1"]:
        return ()
    chosen: list[GpuDevice] = []
    for e in entries:
        match = [
            d
            for d in devices
            if (e.isdigit() and d.index == int(e)) or (not e.isdigit() and _same_uuid(d.uuid, e))
        ]
        if len(match) != 1:
            raise JobSpecError(
                f"CUDA_VISIBLE_DEVICES entry {e!r} matches no single GPU (MIG and prefix forms "
                "are not supported); refusing to guess"
            )
        if match[0] not in chosen:
            chosen.append(match[0])
    return tuple(chosen)


def _same_uuid(a: str, b: str) -> bool:
    try:
        return normalize_gpu_uuid(a) == normalize_gpu_uuid(b)
    except JobSpecError:
        return False


def build_slots(
    devices: tuple[GpuDevice, ...],
    *,
    gpus: str = "all",
    cpu_slots: int = 0,
    mps: bool = False,
    hostname: str | None = None,
) -> tuple[Slot, ...]:
    """Slots for `run`: the selected GPUs (`all`, `none` or comma-separated UUIDs), `cpu_slots`
    logical CPU slots and, optionally, the host's MPS device."""
    host = hostname or socket.gethostname()
    if gpus == "none":
        selected: tuple[GpuDevice, ...] = ()
    elif gpus == "all":
        selected = devices
    else:
        wanted = [normalize_gpu_uuid(u) for u in gpus.split(",") if u.strip()]
        known = {d.uuid: d for d in devices}
        missing = [u for u in wanted if u not in known]
        if missing:
            raise JobSpecError(f"requested GPUs are not available here: {missing}")
        selected = tuple(known[u] for u in wanted)
    slots = [cuda_slot(d.uuid, d.name) for d in selected]
    slots += [host_slot(DeviceClass.CPU, i, host) for i in range(cpu_slots)]
    if mps:
        slots.append(host_slot(DeviceClass.MPS, 0, host))
    return tuple(slots)


def device_lock_dir() -> Path:
    return Path(os.environ.get(DEVICE_LOCK_DIR_ENV) or DEFAULT_DEVICE_LOCK_DIR)


class DeviceLockMode(StrEnum):
    """`private`: one OS user per host (the default). `shared`: a multi-user research server,
    whose operator provisions one shared namespace for every pathology-ai user."""

    PRIVATE = "private"
    SHARED = "shared"


SHARED_FILE_MODE, PRIVATE_FILE_MODE = 0o660, 0o600


def validate_namespace(directory: Path, mode: DeviceLockMode) -> None:
    """Fail closed (`DEVICE_LOCK_NAMESPACE`) unless the namespace is safe for `mode`.

    - **private**: created `0700` if absent; a real directory (no symlink) owned by this user and
      writable by nobody else. Another user's directory is refused (use `shared`, or another
      location).
    - **shared**: must already exist (never created implicitly); a real directory, group-owned by
      a group this process belongs to, group `rwx` with the setgid bit (new lock files inherit
      the group), and not world-writable. Every existing lock file in it must be a regular file
      of that group, group read-write.
    """
    d = Path(directory)
    if mode is DeviceLockMode.PRIVATE and not os.path.lexists(d):
        d.parent.mkdir(parents=True, exist_ok=True)
        try:
            d.mkdir(mode=0o700)
        except FileExistsError:
            pass
    try:
        st = os.lstat(d)
    except FileNotFoundError:
        raise DeviceLockNamespaceError(
            f"the {mode.value} device-lock namespace {d} does not exist; a shared namespace is "
            "provisioned by the operator, never created implicitly"
        ) from None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise DeviceLockNamespaceError(f"the device-lock namespace {d} is not a real directory")
    perms = stat.S_IMODE(st.st_mode)
    if mode is DeviceLockMode.PRIVATE:
        if st.st_uid != os.geteuid() or perms & 0o022:
            raise DeviceLockNamespaceError(
                f"the private device-lock namespace {d} must be owned by this user and writable "
                "by nobody else (multi-user servers: use the shared mode)"
            )
        return
    groups = {os.getegid(), *os.getgroups()}
    if st.st_gid not in groups:
        raise DeviceLockNamespaceError(f"this user is not in the group of {d}")
    if perms & 0o070 != 0o070 or not perms & stat.S_ISGID or perms & 0o002:
        raise DeviceLockNamespaceError(
            f"the shared device-lock namespace {d} needs group rwx and setgid, and must not be "
            f"world-writable (mode {oct(perms)})"
        )
    for entry in d.iterdir():
        if not entry.name.endswith(".lock"):
            continue
        est = os.lstat(entry)
        if (
            not stat.S_ISREG(est.st_mode)
            or est.st_gid != st.st_gid
            or stat.S_IMODE(est.st_mode) & 0o060 != 0o060
        ):
            raise DeviceLockNamespaceError(
                f"lock file {entry.name} in the shared namespace is not a group read-write "
                "regular file of the namespace's group"
            )


def device_lock_mode() -> DeviceLockMode:
    try:
        return DeviceLockMode(os.environ.get(DEVICE_LOCK_MODE_ENV, "private"))
    except ValueError:
        raise DeviceLockNamespaceError(
            f"${DEVICE_LOCK_MODE_ENV} must be private or shared"
        ) from None


class DeviceLocks:
    """Allocation locks: host-wide for GPUs (by UUID) and MPS, ledger-local for CPU slots."""

    def __init__(
        self,
        host_directory: Path,
        run_root: Path,
        mode: DeviceLockMode = DeviceLockMode.PRIVATE,
    ) -> None:
        self._host = Path(host_directory)
        self._run = Path(run_root)
        self.mode = mode
        validate_namespace(self._host, mode)

    @property
    def directory(self) -> Path:
        return self._host

    @property
    def file_mode(self) -> int:
        return SHARED_FILE_MODE if self.mode is DeviceLockMode.SHARED else PRIVATE_FILE_MODE

    def path(self, slot: Slot) -> Path:
        if slot.kind is DeviceClass.CUDA:
            assert slot.uuid is not None
            return self._host / f"{slot.uuid}.lock"
        if slot.kind is DeviceClass.MPS:
            return self._host / "mps.lock"
        return lock_path(self._run, f"slot-{slot.slot_id}")

    def lock(self, slot: Slot) -> ExclusiveFileLock:
        host_wide = slot.kind is not DeviceClass.CPU
        return ExclusiveFileLock(
            self.path(slot),
            what=f"device {slot.slot_id}",
            busy=DeviceSlotBusyError,
            file_mode=self.file_mode if host_wide else 0o644,
        )

    def acquire(self, slot: Slot) -> ExclusiveFileLock:
        """Locked now, or `DeviceSlotBusyError` (another ledger, supervisor or worker has it)."""
        lock = self.lock(slot)
        lock.acquire()
        return lock

    def free(self, slot: Slot) -> bool:
        try:
            lock = self.acquire(slot)
        except DeviceSlotBusyError:
            return False
        lock.release()
        return True
