"""Independent researcher instances (SPEC-010 Unit 010-004; ADR-010B D1, D2, D4): the instance
root and the filesystem and storage preflight. GPU grants: `infrastructure.gpu_grant` (used by the
SPEC-009 supervisor's instance profile only; this module imports no GPU inventory, so the research
project path cannot reach host GPUs).

**Activation.** `$PATHOLOGY_AI_INSTANCE_ROOT` names the instance root: an existing directory one
researcher alone owns and writes, holding `locks/` (the private lock namespace, ADR-010B D2) and,
optionally, `gpu-grant.yaml`. Without it, SPEC-009 operator-managed behaviour is unchanged and the
preflight still checks the project's own roots.

**Filesystems (D4, D-13).** Writable roots (artifact root, instance root) and read roots (dataset,
WSI roots, embedding cache) must be local. Linux: ext4 and XFS are the supported deployment
filesystems; `tmpfs` and `overlay` are refused unless the project acknowledges ephemeral storage
(engineering use; contents may be lost with the notebook or container; never a deployment
certification); network and cluster filesystems, FUSE and every other or undeterminable type are
refused (remote WSI sources stay refused in R1). macOS: APFS and HFS+ are accepted as the
engineering host (not a supported deployment). Other systems: refused.

**Storage.** Free space is the space `statvfs` reports as available to unprivileged writers
(`f_bavail`; capacity is `f_blocks`, both times `f_frsize`): it excludes root-reserved blocks and
does not see per-user, project or notebook quotas. It is compared with the reserve: the SPEC-009
`StorageReserve` default max(10 GiB, 5 % of the filesystem capacity), or exactly
`$PATHOLOGY_AI_STORAGE_RESERVE_BYTES` (a whole number of bytes, ASCII digits, no unit suffix; it
replaces both terms, 0 disables the margin). At or below it, writing commands are refused. The
reserve is a threshold checked before a command starts, not a reservation: nothing is set aside and
other writers can consume the space while the command runs. The extraction estimate is an upper
bound (every slide at its patch budget) reported as a warning when it exceeds the space above the
reserve; estimates are not quotas or reservations, and other users of the filesystem are not
accounted for.

Everything here is application-level checking, not operating-system security. Cross-researcher
exclusivity of GPUs and storage quotas remain the notebook environment's responsibility; the
private lock namespace coordinates the processes of one instance only.
"""

from __future__ import annotations

import os
import platform
import stat
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from domain.errors import InstancePreflightError
from domain.orchestration import StorageReserve
from infrastructure.filesystems import NETWORK_FILESYSTEMS, Capacity, capacity, filesystem_type

INSTANCE_ROOT_ENV = "PATHOLOGY_AI_INSTANCE_ROOT"
STORAGE_RESERVE_ENV = "PATHOLOGY_AI_STORAGE_RESERVE_BYTES"
LOCKS = "locks"
LINUX_SUPPORTED = frozenset({"ext4", "xfs"})
EPHEMERAL = frozenset({"tmpfs", "overlay"})
DARWIN_ENGINEERING = frozenset({"apfs", "hfs"})
WRITABLE_REMOTE = (
    "network and cluster filesystems are refused for writable artifacts and locks (SQLite WAL "
    "and flock need local POSIX storage)"
)
READ_REMOTE = "remote WSI sources and caches are refused in R1 (D-13); copy them to local storage"
COORDINATION_NOTE = (
    "the private lock namespace coordinates the processes of this instance only; it does not "
    "coordinate researchers (GPU exclusivity and storage quotas belong to the notebook "
    "environment)"
)


# --------------------------------------------------------------------------- instance root


def instance_root(environ: Mapping[str, str] | None = None) -> Path | None:
    value = (os.environ if environ is None else environ).get(INSTANCE_ROOT_ENV)
    if value is None:
        return None
    if not value.strip() or not Path(value).is_absolute():
        raise InstancePreflightError(f"${INSTANCE_ROOT_ENV} must be an absolute directory path")
    root = Path(value).resolve()
    if not root.is_dir():
        raise InstancePreflightError(
            f"${INSTANCE_ROOT_ENV} {root} is not an existing directory; create it (it holds "
            f"{LOCKS}/ and the optional gpu-grant.yaml)"
        )
    st = os.stat(root)
    if st.st_uid != os.geteuid():
        raise InstancePreflightError(
            f"the instance root {root} is owned by another account; one instance root belongs to "
            "one researcher (sharing an instance root is unsupported)"
        )
    if stat.S_IMODE(st.st_mode) & 0o022:
        raise InstancePreflightError(
            f"the instance root {root} is writable by other users (mode "
            f"{oct(stat.S_IMODE(st.st_mode))}); run `chmod go-w` on it"
        )
    return root


# --------------------------------------------------------------------------- filesystems

SUPPORTED, ENGINEERING_HOST, EPHEMERAL_ACK, REFUSED = (
    "supported",
    "engineering-host",
    "ephemeral-acknowledged",
    "refused",
)


@dataclass(frozen=True, slots=True)
class FilesystemCheck:
    role: str
    path: str
    filesystem: str | None
    verdict: str
    reason: str


def classify(
    role: str, path: Path, kind: str | None, system: str, *, ephemeral_ack: bool, remote: str
) -> FilesystemCheck:
    """`remote` names what a network filesystem means for this role (for refusals)."""
    where = f"{role} ({path})"
    k = (kind or "").lower()

    def out(verdict: str, reason: str) -> FilesystemCheck:
        return FilesystemCheck(role, str(path), kind, verdict, reason)

    if kind is None:
        return out(REFUSED, f"the filesystem type of {where} cannot be determined (fail closed)")
    if k in NETWORK_FILESYSTEMS or k.startswith("fuse"):
        return out(REFUSED, f"{where} is on {kind}: {remote}")
    if system == "Linux":
        if k in LINUX_SUPPORTED:
            return out(SUPPORTED, f"local {kind}")
        if k in EPHEMERAL:
            if ephemeral_ack:
                return out(
                    EPHEMERAL_ACK,
                    f"{kind} acknowledged as ephemeral: engineering use only; contents may be "
                    "lost with the notebook or container; not a deployment certification",
                )
            return out(
                REFUSED,
                f"{where} is on {kind} (ephemeral; may be lost with the notebook or container): "
                "use local ext4/XFS storage, or set artifacts.ephemeral_storage_acknowledged: "
                "true for engineering use",
            )
        return out(
            REFUSED,
            f"{where} is on {kind}; the supported local filesystems are ext4 and XFS (other "
            "types are not assumed safe)",
        )
    if system == "Darwin" and k in DARWIN_ENGINEERING:
        return out(ENGINEERING_HOST, f"local {kind} on macOS: engineering host, not a deployment")
    return out(REFUSED, f"{where} is on {kind} under {system}: not a supported filesystem")


# --------------------------------------------------------------------------- preflight


DEFAULT_RESERVE = "default: max(10 GiB, 5 % of the filesystem capacity)"
RESERVE_NOTE = (
    "the reserve is a threshold checked before the command starts, not a reservation: nothing is "
    "set aside and other writers may consume the space; free space is what statvfs reports to "
    "unprivileged writers and does not reflect per-user or notebook quotas"
)


def storage_reserve(environ: Mapping[str, str] | None = None) -> StorageReserve:
    """The default reserve, or exactly `$PATHOLOGY_AI_STORAGE_RESERVE_BYTES` bytes."""
    value = (os.environ if environ is None else environ).get(STORAGE_RESERVE_ENV)
    if value is None:
        return StorageReserve()
    if not (value.isascii() and value.isdigit()):
        raise InstancePreflightError(
            f"${STORAGE_RESERVE_ENV}={value!r}: must be a whole number of bytes, non-negative "
            "and written with ASCII digits only (no sign, unit or spaces; 5368709120 = 5 GiB)"
        )
    return StorageReserve(absolute_bytes=int(value), fraction=0.0)


def _size(n: int) -> str:
    return f"{n} bytes ({n / 2**30:.2f} GiB)"


def _existing(path: Path) -> Path:
    p = Path(path).resolve()
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


@dataclass
class Preflight:
    checks: list[FilesystemCheck] = field(default_factory=list)
    refusals: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    storage: dict[str, object] = field(default_factory=dict)
    instance: dict[str, object] = field(default_factory=dict)

    def require(self) -> None:
        if self.refusals:
            raise InstancePreflightError(
                f"{len(self.refusals)} preflight refusal(s): " + "; ".join(self.refusals)
            )

    def report(self) -> dict[str, object]:
        return {
            "filesystems": [
                {
                    "role": c.role,
                    "filesystem": c.filesystem,
                    "verdict": c.verdict,
                    "reason": c.reason,
                }
                for c in self.checks
            ],  # fmt: skip
            "storage": self.storage,
            "instance": self.instance,
            "refusals": list(self.refusals),
            "warnings": list(self.warnings),
        }


def preflight(
    *,
    artifact_root: Path,
    read_roots: Mapping[str, Path],
    ephemeral_ack: bool,
    estimate_bytes: int | None,
    instance: Path | None,
    environ: Mapping[str, str] | None = None,
    system: str | None = None,
    fs_type: Callable[[Path], str | None] | None = None,
    space: Callable[[Path], Capacity] | None = None,
) -> Preflight:
    """Every check that needs no GPU and writes nothing. `read_roots`: role -> path. The host
    facts (`system`, `fs_type`, `space`) are looked up at call time unless given."""
    system = system or platform.system()
    fs_type = fs_type or filesystem_type
    space = space or capacity
    pf = Preflight()
    writable: list[tuple[str, Path]] = [("artifact root", artifact_root)]
    if instance is not None:
        writable.append(("instance root", instance))
    for role, path in writable:
        check = classify(
            role, path, fs_type(_existing(path)), system, ephemeral_ack=ephemeral_ack,
            remote=WRITABLE_REMOTE,
        )  # fmt: skip
        pf.checks.append(check)
        target = _existing(path)
        if check.verdict == REFUSED:
            pf.refusals.append(check.reason)
        elif not os.access(target, os.W_OK | os.X_OK):
            pf.refusals.append(f"{role} ({target}) is not writable by this user")
        if path.exists() and os.stat(path).st_uid != os.geteuid():
            pf.refusals.append(
                f"{role} ({path}) is owned by another account; instances never share writable roots"
            )
    for role, path in sorted(read_roots.items()):
        check = classify(
            role, path, fs_type(_existing(path)), system, ephemeral_ack=ephemeral_ack,
            remote=READ_REMOTE,
        )  # fmt: skip
        pf.checks.append(check)
        if check.verdict == REFUSED:
            pf.refusals.append(check.reason)
        elif not Path(path).is_dir() or not os.access(path, os.R_OK | os.X_OK):
            pf.refusals.append(f"{role} ({path}) is not a readable directory")
    for c in pf.checks:
        if c.verdict == EPHEMERAL_ACK:
            pf.warnings.append(c.reason)
    if any(c.verdict == ENGINEERING_HOST for c in pf.checks):
        pf.warnings.append("macOS engineering host: not a supported deployment environment")
    source = DEFAULT_RESERVE
    try:
        reserve = storage_reserve(environ)
        if (os.environ if environ is None else environ).get(STORAGE_RESERVE_ENV) is not None:
            source = f"${STORAGE_RESERVE_ENV}"
    except InstancePreflightError as exc:
        pf.refusals.append(str(exc))
        reserve = StorageReserve()
    cap = space(_existing(artifact_root))
    floor = reserve.floor(cap.total_bytes)
    usable = cap.free_bytes - floor
    pf.storage = {
        "capacity_bytes": cap.total_bytes,
        "free_bytes": cap.free_bytes,
        "reserve_bytes": floor,
        "reserve_source": source,
        "extraction_estimate_bytes": estimate_bytes,
        "reserve_note": RESERVE_NOTE,
        "note": "the estimate is an upper bound (every slide at its patch budget), not a quota "
        "or a reservation; other users of the filesystem are not accounted for",
    }
    if usable <= 0:
        why = (
            f"the reserve ({_size(floor)}, {source}) is not smaller than the capacity of the "
            f"artifact filesystem ({_size(cap.total_bytes)}): set ${STORAGE_RESERVE_ENV} to a "
            "margin that fits this volume"
            if floor >= cap.total_bytes
            else f"free space on the artifact filesystem ({_size(cap.free_bytes)}) is at or "
            f"below the reserve ({_size(floor)}, {source}): free space, or set "
            f"${STORAGE_RESERVE_ENV} to a smaller margin"
        )
        pf.refusals.append(why)
    elif estimate_bytes is not None and estimate_bytes > usable:
        pf.warnings.append(
            f"the extraction upper-bound estimate ({_size(estimate_bytes)}) exceeds the space "
            f"above the reserve ({_size(usable)}); project extraction does not stop at the "
            "reserve: if space runs out the command fails, finalized stores and committed chunks "
            "are kept, and the same command resumes once space is freed"
        )
    if instance is None:
        pf.instance = {"profile": "none (SPEC-009 behaviour; no instance root set)"}
    else:
        info: dict[str, Any] = {"profile": "independent instance", "root": str(instance),
                                "coordination": COORDINATION_NOTE}  # fmt: skip
        locks = instance / LOCKS
        info["lock_namespace"] = str(locks)
        if os.path.lexists(locks):
            st = os.lstat(locks)
            if (
                stat.S_ISLNK(st.st_mode)
                or not stat.S_ISDIR(st.st_mode)
                or st.st_uid != os.geteuid()
                or stat.S_IMODE(st.st_mode) & 0o022
            ):
                pf.refusals.append(
                    f"the instance lock namespace {locks} must be a real directory owned by this "
                    "user and writable by nobody else"
                )
        pf.instance = info
    return pf
