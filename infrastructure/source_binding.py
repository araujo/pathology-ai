"""Bound WSI sources: the reader consumes exactly the verified bytes (SPEC-009 Unit 005-A, Q-V10).

Unit 004 hashed the source through one descriptor, then let the reader open the *path*. A path
swapped between verification and the reader's open, and restored before the first check, made
the reader consume unbound bytes while every path check passed (O-G5 residual). Here the reader
never opens the job's path. It opens a **bound view** created from the verified descriptor, inside
the private attempt (or reconciliation) directory:

- `clone` (macOS APFS: `fclonefileat` from the verified descriptor). A copy-on-write snapshot of
  the open inode: an independent, private, read-only file whose bytes are hashed *after* cloning.
  Later changes to the original (replacement, symlink substitution, in-place writes) cannot reach
  it. No data is duplicated; blocks diverge only if the original is later modified.
- `descriptor` (Linux: `/proc/self/fd/<n>`; macOS fallback: `/.vol/<dev>/<ino>`). A path that
  resolves to the verified *inode* held open by this process, not to the job's path, so
  replacement and symlink substitution cannot reach the reader. Each open is an independent file
  description (never `/dev/fd/<n>`, whose offset macOS shares with the held descriptor). On
  macOS an unlinked inode is no longer reachable through `/.vol`: the reader's open then fails
  (refused), where Linux keeps serving the verified inode. In-place writes to the inode are
  detected, not isolated: any write changes its `ctime`, compared through the held descriptor.

Neither mechanism available (another OS, or a filesystem where the descriptor path does not resolve
to the verified inode): the source is **unverifiable** and refused (`JOB_INPUT_INTEGRITY`).

**Checks** (`BoundSource.check`, before every chunk commit, before finalization and after the run):
1. the job's path still resolves to the verified original, unmodified (the Unit 004 rule: a
   changed input fails the job whatever the mechanism, so outcomes do not depend on it);
2. the bound view still has the identity it had when hashed (device, inode, size, mtime, ctime),
   read through the held descriptor;
3. the view's path still resolves to that inode. (2)–(3) protect the bytes actually consumed.

A passing check proves that no write reached the consumed inode since it was hashed, so every read
before the check returned verified bytes. **A descriptor alone does not make bytes immutable:**
on Linux, in-place writes are *detected* (and nothing is committed or finalized), not prevented.

**Protected source namespace** (`PATHOLOGY_AI_PROTECTED_SOURCES=required`; managed multi-user
deployments, TASK-009-005-A C-A1). Before binding, the resolved source and every ancestor
directory must be owned by another account than the worker's (the operator's data account or
root) and writable by nobody but that owner (no group/other write bit; on Linux the group bits of
a file with a POSIX ACL are its ACL mask, so no named entry can grant write either), the worker
must not run as root and must have no write access itself. Researchers in the readers' group then
cannot replace, re-link or modify a source during extraction; only the owning operator account
(trusted) or root can, and their in-place writes are still detected. Otherwise the source is
refused (`JOB_INPUT_INTEGRITY`). Threat model and residual limits: spec 009-005 §13.
The path of the view never enters an identity, a manifest or provenance (`ports.ImageSource`).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import os
import shutil
import stat
import sys
from collections.abc import Sequence
from pathlib import Path

from domain.errors import DomainError, JobInputIntegrityError
from domain.orchestration import INPUT_UNAVAILABLE

CLONE, DESCRIPTOR = "clone", "descriptor"
PROTECTED_ENV = "PATHOLOGY_AI_PROTECTED_SOURCES"  # "required" in managed multi-user deployments
BOUND_DIRECTORY = "source"
_BLOCK = 1 << 20

Identity = tuple[int, int, int, int, int]


class SourceUnavailableError(DomainError):
    """The source cannot be opened or read at all (retryable as `INPUT_UNAVAILABLE`)."""

    code = INPUT_UNAVAILABLE


def _identity(st: os.stat_result) -> Identity:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def protection_required() -> bool:
    value = os.environ.get(PROTECTED_ENV, "")
    if value not in ("", "required"):
        raise JobInputIntegrityError(f"{PROTECTED_ENV} must be 'required' or unset, not {value!r}")
    return value == "required"


def protection_problems(path: Path, *, euid: int | None = None) -> list[str]:
    """Why `path` is not on operator-protected storage for a process running as `euid`: the
    resolved file and every ancestor must be owned by another account and writable by nobody but
    their owner, and the process itself must not be able to write the file."""
    uid = os.geteuid() if euid is None else euid
    problems = []
    if uid == 0:
        problems.append("the worker runs as root; nothing is protected from it")
    real = Path(os.path.realpath(path))
    for entry in (real, *real.parents):
        st = os.stat(entry)
        if st.st_uid == uid:
            problems.append(f"{entry} is owned by the worker's account")
        if st.st_mode & 0o022:
            problems.append(f"{entry} is writable by its group or by others")
    if euid is None and os.access(real, os.W_OK):
        problems.append(f"{real} is writable by the worker (an ACL or ownership grants it)")
    return problems


def default_mechanisms() -> tuple[str, ...]:
    """The mechanisms tried, strongest first, on this platform."""
    if sys.platform == "darwin":
        return (CLONE, DESCRIPTOR)
    if sys.platform.startswith("linux"):
        return (DESCRIPTOR,)
    return ()


def _descriptor_path(fd: int, st: os.stat_result) -> str | None:
    if sys.platform.startswith("linux"):
        return f"/proc/self/fd/{fd}"  # reopens the inode: an independent file description
    if sys.platform == "darwin":
        return f"/.vol/{st.st_dev}/{st.st_ino}"  # by inode; never /dev/fd (a shared offset)
    return None


def _clone(fd: int, directory: Path, name: str) -> bool:
    """Clone the open inode `fd` to `directory/name`; False where cloning is unsupported."""
    if sys.platform != "darwin":
        return False
    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    fclonefileat = getattr(libc, "fclonefileat", None)
    if fclonefileat is None:
        return False
    dirfd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        return int(fclonefileat(fd, dirfd, name.encode(), 0)) == 0
    finally:
        os.close(dirfd)


def _sha256(fd: int) -> str:
    h = hashlib.sha256()
    offset = 0
    while block := os.pread(fd, _BLOCK, offset):
        h.update(block)
        offset += len(block)
    return h.hexdigest()


class BoundSource:
    """A verified, private view of one source file. Close it (or use `with`) when done."""

    def __init__(
        self,
        *,
        original: Path,
        what: str,
        reader_path: Path,
        mechanism: str,
        directory: Path,
        descriptors: tuple[int, ...],
        bound_fd: int,
        bound_identity: Identity,
        original_identity: Identity,
    ) -> None:
        self.original = original
        self.reader_path = reader_path
        self.mechanism = mechanism
        self._what = what
        self._directory = directory
        self._descriptors = descriptors
        self._bound_fd = bound_fd
        self._bound_identity = bound_identity
        self._original_identity = original_identity
        self._closed = False

    def check(self) -> None:
        """`JOB_INPUT_INTEGRITY` unless the consumed bytes and the job's input are unchanged."""
        if self._closed:
            raise JobInputIntegrityError(f"the bound source of {self._what} is closed")
        try:
            now: Identity | None = _identity(os.stat(self.original))
        except OSError:
            now = None
        if now != self._original_identity:
            raise JobInputIntegrityError(
                f"the source of {self._what} was replaced or modified during the run"
            )
        bound: Identity | None
        view: tuple[int, int] | None
        try:
            bound = _identity(os.fstat(self._bound_fd))
            resolved = os.stat(self.reader_path)
            view = (resolved.st_dev, resolved.st_ino)
        except OSError:
            bound = view = None
        if bound != self._bound_identity or view != self._bound_identity[:2]:
            raise JobInputIntegrityError(
                f"the bytes read for {self._what} were modified during the run ({self.mechanism})"
            )

    def evidence(self) -> dict[str, str]:
        return {"source_binding": self.mechanism}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for fd in self._descriptors:
            try:
                os.close(fd)
            except OSError:
                pass
        discard_bound_sources(self._directory.parent, name=self._directory.name)

    def __enter__(self) -> BoundSource:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def bind_source(
    path: Path,
    sha256: str,
    workspace: Path,
    *,
    what: str,
    mechanisms: Sequence[str] | None = None,
    directory_name: str = BOUND_DIRECTORY,
    require_protected: bool | None = None,
) -> BoundSource:
    """Open `path` once, bind a private view of that inode under `workspace/directory_name`, and
    verify that the view carries exactly `sha256`. Refuses changed, unsafe (not a regular file)
    or unverifiable sources with `JOB_INPUT_INTEGRITY`; an unreadable one is `INPUT_UNAVAILABLE`."""
    path = Path(path)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NONBLOCK)
    except OSError as exc:
        raise SourceUnavailableError(f"the source of {what} cannot be read: {exc}") from None
    opened = [fd]
    directory = Path(workspace) / directory_name
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise JobInputIntegrityError(f"the source of {what} is not a regular file (unsafe)")
        original = _identity(st)
        if protection_required() if require_protected is None else require_protected:
            real = os.stat(os.path.realpath(path))
            if (real.st_dev, real.st_ino) != original[:2]:
                raise JobInputIntegrityError(f"the source of {what} changed while it was opened")
            unprotected = protection_problems(path)
            if unprotected:
                raise JobInputIntegrityError(
                    f"the source of {what} is not on protected storage ({PROTECTED_ENV}): "
                    + "; ".join(unprotected[:3])
                )
        view = directory / f"bound{path.suffix}"
        chosen: tuple[str, int] | None = None
        for mechanism in default_mechanisms() if mechanisms is None else mechanisms:
            if mechanism == CLONE:
                directory.mkdir(mode=0o700, exist_ok=True)
                if _clone(fd, directory, view.name):
                    os.chmod(view, 0o400)
                    clone_fd = os.open(view, os.O_RDONLY | os.O_CLOEXEC)
                    opened.append(clone_fd)
                    chosen = (CLONE, clone_fd)
                    break
            if mechanism == DESCRIPTOR:
                target = _descriptor_path(fd, st)
                if target is None:
                    continue
                try:
                    resolved = os.stat(target)
                except OSError:
                    continue
                if (resolved.st_dev, resolved.st_ino) == original[:2]:
                    view = Path(target)  # readers detect formats by content, not by name
                    chosen = (DESCRIPTOR, fd)
                    break
        if chosen is None:
            raise JobInputIntegrityError(
                f"the source of {what} cannot be bound to its verified bytes here "
                f"(mechanisms tried: {', '.join(mechanisms or default_mechanisms()) or 'none'}); "
                "unverifiable"
            )
        mechanism, bound_fd = chosen
        if _identity(os.fstat(fd)) != original:
            raise JobInputIntegrityError(f"the source of {what} changed while it was bound")
        before = _identity(os.fstat(bound_fd))
        digest = _sha256(bound_fd)
        if digest != sha256 or _identity(os.fstat(bound_fd)) != before:
            raise JobInputIntegrityError(
                f"the source bytes of {what} differ from the checksum bound at submission"
            )
    except BaseException as exc:
        for d in opened:
            os.close(d)
        shutil.rmtree(directory, ignore_errors=True)
        if isinstance(exc, OSError):
            raise SourceUnavailableError(f"the source of {what} cannot be read: {exc}") from None
        raise
    return BoundSource(
        original=path,
        what=what,
        reader_path=view,
        mechanism=mechanism,
        directory=directory,
        descriptors=tuple(opened),
        bound_fd=bound_fd,
        bound_identity=before,
        original_identity=original,
    )


def discard_bound_sources(workspace: Path, *, name: str = BOUND_DIRECTORY) -> bool:
    """Remove a bound view left in `workspace` (for example by a killed worker). Only called once
    its owner has terminated. Returns True if something was removed."""
    directory = Path(workspace) / name
    if not directory.exists() and not directory.is_symlink():
        return False
    if directory.is_symlink() or not directory.is_dir():
        directory.unlink()
        return True
    for entry in directory.iterdir():
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry, ignore_errors=True)
        else:
            entry.unlink(missing_ok=True)
    directory.rmdir()
    return True
