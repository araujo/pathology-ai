"""Durable file primitives shared by the artifact stores (SPEC-005 §8, SPEC-009 Unit 001).

Two separate guarantees, and how each is obtained on a local POSIX filesystem:

* **Atomic visibility.** A reader sees either the previous state or the complete new one,
  never a mixture. It comes from `rename`/`replace` of a fully written temporary within one
  directory (create or replace), and from `link` (create only if absent, never replace).
* **Crash durability.** Once a call returns, the new state is meant to survive a power loss.
  It comes from syncing the file *before* it becomes visible, and then syncing the directory
  that holds the new entry. On macOS `F_FULLFSYNC` is used, because plain `fsync` there does
  not flush the drive cache. This is a design property that relies on the filesystem's
  guarantees. The test suite verifies recovery from a process crash (SIGKILL), not from a
  power loss (SPEC-009 R-3).

Temporary files are private to their writer:
- Each name is unique: `.<target>.<pid>.<16 hex>.tmp`.
- Each is created with `O_EXCL`, so a writer never opens, truncates or renames another writer's
  temporary.
- Abandoned temporaries are removed only by the owner of the lock that covers them (see
  `infrastructure.locking`). Document temporaries have no lock, so they are only reported.

Every `OSError` raised in these write paths becomes a `StorageIOError`. That error is also an
`OSError` and keeps `errno`.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import re
import secrets
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

from domain.errors import DomainError, StorageIOError

_F_FULLFSYNC: int | None = getattr(fcntl, "F_FULLFSYNC", None)
# `.<target>.<pid>.<token>.tmp` (this module) or `.<target>.tmp` (fixed names written before
# SPEC-009 Unit 001). Callers decide which targets they may clean up.
TEMPORARY = re.compile(r"^\.(?P<target>.+?)\.(?:(?P<pid>\d+)\.(?P<token>[0-9a-f]{16})\.)?tmp$")


def full_fsync(fd: int) -> None:
    """`fsync`, upgraded to `F_FULLFSYNC` where the platform offers it (macOS)."""
    if _F_FULLFSYNC is not None:
        try:
            fcntl.fcntl(fd, _F_FULLFSYNC)
            return
        except OSError:
            pass
    os.fsync(fd)


def fsync_path(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        full_fsync(fd)
    finally:
        os.close(fd)


def temporary_for(target: Path) -> Path:
    """A fresh, unique temporary path next to `target`."""
    return target.with_name(f".{target.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp")


@contextlib.contextmanager
def storage_io(operation: str, path: Path) -> Iterator[None]:
    """Turn an `OSError` into `StorageIOError`. Domain errors pass through unchanged."""
    try:
        yield
    except DomainError:
        raise
    except OSError as exc:
        reason = exc.strerror or str(exc) or type(exc).__name__
        raise StorageIOError(exc.errno, f"{operation} {Path(path).name}: {reason}") from exc


@contextlib.contextmanager
def new_file(path: Path) -> Iterator[BinaryIO]:
    """Create `path` exclusively (`O_EXCL`), yield it, then flush and sync it.

    If the body fails, the partial file is removed; it belongs to this writer only.
    """
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC, 0o644)
    f = os.fdopen(fd, "wb")
    try:
        yield f
        f.flush()
        full_fsync(f.fileno())
    except BaseException:
        f.close()
        with contextlib.suppress(OSError):
            os.unlink(path)
        raise
    f.close()


def write_new(path: Path, data: bytes) -> None:
    with new_file(path) as f:
        f.write(data)


def _discard(tmp: Path) -> None:
    with contextlib.suppress(FileNotFoundError):
        os.unlink(tmp)


def replace_atomically(path: Path, data: bytes) -> None:
    """Write `data` to a private temporary, sync it, rename it onto `path`, sync the directory."""
    tmp = temporary_for(path)
    write_new(tmp, data)
    try:
        os.replace(tmp, path)
    except BaseException:
        _discard(tmp)
        raise
    fsync_path(path.parent)


def publish_new(path: Path, data: bytes) -> bool:
    """Create `path` with `data` only if it does not exist (`link`, never replace).

    Returns False, and leaves `path` untouched, if another writer created it first.
    """
    tmp = temporary_for(path)
    write_new(tmp, data)
    try:
        os.link(tmp, path)
        created = True
    except FileExistsError:
        created = False
    finally:
        _discard(tmp)
    fsync_path(path.parent)
    return created


def abandoned_temporaries(directory: Path) -> list[Path]:
    """Temporaries below `directory` in this module's unique form (reported, never removed)."""
    if not Path(directory).is_dir():
        return []
    return sorted(
        p
        for p in Path(directory).rglob(".*.tmp")
        if p.is_file() and (m := TEMPORARY.fullmatch(p.name)) and m.group("token")
    )
