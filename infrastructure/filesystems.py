"""Filesystem facts for orchestration (SPEC-009 Unit 004): type, identity and free space.

The job ledger (SQLite WAL) and every `flock` lock need a local POSIX filesystem. Network and
cluster filesystems are refused; a type that cannot be determined is refused too (fail closed).
"""

from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path

from domain.errors import LedgerError

NETWORK_FILESYSTEMS = frozenset(
    {
        "nfs",
        "nfs4",
        "cifs",
        "smb",
        "smbfs",
        "smb2",
        "afpfs",
        "webdav",
        "fuse.sshfs",
        "sshfs",
        "9p",
        "ceph",
        "fuse.ceph",
        "glusterfs",
        "fuse.glusterfs",
        "lustre",
        "gpfs",
        "beegfs",
        "fuse.s3fs",
        "fuse.gcsfuse",
        "fuse.rclone",
    }
)


def _existing(path: Path) -> Path:
    p = Path(path).resolve()
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def _linux_type(path: Path) -> str | None:
    best, kind = "", None
    try:
        lines = Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    target = str(path)
    for line in lines:
        left, _, right = line.partition(" - ")
        fields = left.split()
        if len(fields) < 5 or not right:
            continue
        mount = fields[4].replace("\\040", " ")
        inside = target == mount or target.startswith(mount.rstrip("/") + "/")
        if inside and len(mount) >= len(best):
            best, kind = mount, right.split()[0]
    return kind


def _darwin_type(path: Path) -> str | None:
    try:
        out = subprocess.run(
            ["/sbin/mount"], capture_output=True, text=True, timeout=10, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    best, kind, target = "", None, str(path)
    for line in out.splitlines():
        # "<device> on <mount point> (<type>, <options>…)"
        head, sep, tail = line.rpartition(" (")
        _, on, mount = head.partition(" on ")
        if not sep or not on:
            continue
        inside = target == mount or target.startswith(mount.rstrip("/") + "/")
        if inside and len(mount) >= len(best):
            best, kind = mount, tail.split(",")[0].strip(" )")
    return kind


def filesystem_type(path: Path) -> str | None:
    p = _existing(path)
    system = platform.system()
    if system == "Linux":
        return _linux_type(p)
    if system == "Darwin":
        return _darwin_type(p)
    return None


def require_local(path: Path, what: str) -> str:
    """The filesystem type holding `path`, or `LedgerError` for network or unknown types."""
    kind = filesystem_type(path)
    if kind is None:
        raise LedgerError(
            f"the filesystem type of {what} cannot be determined; only local POSIX filesystems "
            "are supported (fail closed)"
        )
    if kind.lower() in NETWORK_FILESYSTEMS:
        raise LedgerError(
            f"{what} is on a {kind} filesystem; network and cluster filesystems are not "
            "supported (SQLite WAL and flock need local POSIX storage)"
        )
    return kind


@dataclass(frozen=True, slots=True)
class Capacity:
    filesystem: str  # st_dev of the filesystem, as text (stable while mounted)
    free_bytes: int  # available to unprivileged writers
    total_bytes: int


def capacity(path: Path) -> Capacity:
    p = _existing(path)
    st = os.statvfs(p)
    return Capacity(str(os.stat(p).st_dev), st.f_bavail * st.f_frsize, st.f_blocks * st.f_frsize)


def allocated_bytes(path: Path) -> int:
    """Bytes actually allocated below `path` (sparse files count only written blocks)."""
    total = 0
    p = Path(path)
    if not p.exists():
        return 0
    for root, _, files in os.walk(p):
        for name in files:
            try:
                total += os.lstat(os.path.join(root, name)).st_blocks * 512
            except OSError:
                continue
    return total
