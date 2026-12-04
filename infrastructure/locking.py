"""Exclusive, fail-fast writer locks on persistent lock files (SPEC-009 Unit 001).

**Model**
- There is one lock file per protected artifact. It lives in a `.locks/` directory beside the
  artifact, never inside it (ADR-009C D1).
- The lock is `flock(LOCK_EX | LOCK_NB)` on an open file description. The kernel releases it
  when the last descriptor of that description closes: on `release()`, on interpreter exit and
  on SIGKILL. Nothing has to run for the lock to be released.
- It is acquired *before* the protected artifact is checked or created.

**Lock files are permanent**
- A lock file is created once (`O_CREAT | O_NOFOLLOW`).
- This code never truncates, writes, unlinks, renames or replaces it.
- After locking, the descriptor's `(st_dev, st_ino)` must still equal the path's. A lock file
  that was replaced or removed externally raises `StorageLockError`; the call is never retried.

**Fail fast**
- Contention raises the caller's busy error immediately. Retry policies belong to orchestration
  (SPEC-009 Unit 004).
- Within one process, a second holder of the same lock file is refused through a registry,
  without relying on `flock` semantics between descriptors.
- `flock` is supported on local POSIX filesystems only. `ENOLCK`, `EOPNOTSUPP` and `EINVAL`
  raise `StorageLockError`.

**Ownership across process creation**
- `spawn` and `forkserver` (the `multiprocessing` defaults on macOS, and from Python 3.14 on
  Linux), and `subprocess`/`exec`: supported. The descriptor is non-inheritable and
  close-on-exec, so the child never sees it.
- `fork` (`os.fork`, the `multiprocessing` "fork" method): the child inherits the open file
  description. An at-fork hook in the child closes every inherited lock descriptor at once,
  *without* unlocking:
  - The child cannot prolong the parent's lock: its reference is gone.
  - The child cannot release it: `LOCK_UN` is never called in a child, and closing a
    duplicate does not unlock while the parent's descriptor is open.
  - The child does not own it: every ownership check compares the pid, and fails with
    `StorageLockError` in the child.
"""

from __future__ import annotations

import errno
import fcntl
import os
import stat
import threading
import weakref
from collections.abc import Callable
from pathlib import Path
from types import TracebackType

from domain.errors import DomainError, StorageLockError
from infrastructure.durable import fsync_path, storage_io

LOCKS = ".locks"
_UNSUPPORTED = {errno.ENOLCK, errno.EOPNOTSUPP, errno.EINVAL}
_BUSY = {errno.EWOULDBLOCK, errno.EAGAIN}

# (st_dev, st_ino) of every lock file held by this process -> its holder.
_mutex = threading.Lock()
_held: weakref.WeakValueDictionary[tuple[int, int], ExclusiveFileLock] = (
    weakref.WeakValueDictionary()
)


def _close_quietly(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        pass


def _after_fork_in_child() -> None:
    """Drop every inherited lock descriptor without unlocking (see the module docstring)."""
    global _mutex
    _mutex = threading.Lock()  # the parent's mutex may have been held by another thread
    for lock in list(_held.values()):
        lock._forget_in_child()
    _held.clear()


os.register_at_fork(after_in_child=_after_fork_in_child)


def lock_path(root: Path, name: str) -> Path:
    return Path(root) / LOCKS / f"{name}.lock"


class ExclusiveFileLock:
    """One exclusive lock on a persistent lock file. Not reentrant; not shareable."""

    def __init__(
        self,
        path: Path,
        *,
        what: str,
        busy: Callable[[str], DomainError],
        file_mode: int = 0o644,
    ) -> None:
        self._path = Path(path)
        self._what = what
        self._busy = busy
        self._file_mode = file_mode  # for a new lock file; set exactly (umask-independent)
        self._fd: int | None = None
        self._key: tuple[int, int] | None = None
        self._owner: int | None = None
        self._finalizer: weakref.finalize[[int], ExclusiveFileLock] | None = None

    @property
    def path(self) -> Path:
        return self._path

    @property
    def held(self) -> bool:
        """True only in the process that acquired the lock, until it is released."""
        return self._fd is not None and self._owner == os.getpid()

    def require_owner(self) -> None:
        if not self.held:
            raise StorageLockError(
                f"the lock on {self._what} is not held by this process (released, or used "
                "after fork); only the acquiring process may use it"
            )

    def _open(self) -> int:
        directory = self._path.parent
        with storage_io("create lock directory", directory):
            created_dir = not directory.is_dir()
            directory.mkdir(parents=True, exist_ok=True)
            if created_dir:
                fsync_path(directory.parent)
        flags = os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW
        try:
            fd = os.open(self._path, flags | os.O_CREAT | os.O_EXCL, 0o600)
            os.fchmod(fd, self._file_mode)
            fsync_path(directory)
            return fd
        except FileExistsError:
            pass
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise StorageLockError(f"the lock file of {self._what} is a symlink") from None
            raise
        try:
            return os.open(self._path, flags)
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise StorageLockError(f"the lock file of {self._what} is a symlink") from None
            raise

    def acquire(self) -> None:
        """Lock now or raise: the caller's busy error, `StorageLockError` or `StorageIOError`."""
        if self._fd is not None:
            raise StorageLockError(f"the lock on {self._what} is already acquired by this object")
        with storage_io("open lock file", self._path):
            fd = self._open()
        try:
            info = os.fstat(fd)
            key = (info.st_dev, info.st_ino)
            with _mutex:
                if key in _held:
                    raise self._busy(
                        f"{self._what} is already held by another holder in this process"
                    )
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    if exc.errno in _BUSY:
                        raise self._busy(f"{self._what} is held by another process") from None
                    if exc.errno in _UNSUPPORTED:
                        raise StorageLockError(
                            f"the filesystem holding {self._what} does not support flock; only "
                            "local POSIX filesystems are supported"
                        ) from None
                    raise
                try:
                    now = os.stat(self._path, follow_symlinks=False)
                except FileNotFoundError:
                    now = None
                if now is None or not stat.S_ISREG(now.st_mode) or (now.st_dev, now.st_ino) != key:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                    raise StorageLockError(
                        f"the lock file of {self._what} was replaced or removed externally"
                    )
                self._fd, self._key, self._owner = fd, key, os.getpid()
                _held[key] = self
                self._finalizer = weakref.finalize(self, _close_quietly, fd)
        except BaseException:
            if self._fd is None:
                _close_quietly(fd)
            raise

    def release(self) -> None:
        """Unlock and close (idempotent). Never unlinks the lock file."""
        fd = self._fd
        if fd is None:
            return
        if self._owner != os.getpid():  # a forked copy: never unlock the parent's lock
            self._forget_in_child()
            return
        with _mutex:
            if self._key is not None and _held.get(self._key) is self:
                del _held[self._key]
            self._fd = None
            if self._finalizer is not None:
                self._finalizer.detach()
                self._finalizer = None
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                _close_quietly(fd)

    # ---------------------------------------------------------- handoff (SPEC-009 Unit 004)
    #
    # A supervisor locks an attempt's liveness lock and a device's allocation lock, passes the
    # descriptors to the worker it executes (`subprocess` `pass_fds`, no fork of Python state),
    # then relinquishes its own copies *without unlocking*. The lock then lives exactly as long as
    # the worker process (and any descriptor it shares the open file description with); the
    # kernel releases it when the worker exits, also on SIGKILL. Acquiring such a lock is
    # therefore proof that the worker has terminated, independent of pid reuse.

    def descriptor(self) -> int:
        """The locked descriptor, for `pass_fds` only. The caller keeps ownership."""
        self.require_owner()
        assert self._fd is not None
        return self._fd

    def relinquish(self) -> None:
        """Close this process's descriptor without `LOCK_UN`, after a child inherited it. The
        lock stays held through the child's descriptor; this process no longer holds it."""
        self.require_owner()
        with _mutex:
            if self._key is not None and _held.get(self._key) is self:
                del _held[self._key]
            if self._finalizer is not None:
                self._finalizer.detach()
                self._finalizer = None
            fd, self._fd = self._fd, None
            assert fd is not None
            _close_quietly(fd)

    @classmethod
    def adopt(
        cls, fd: int, path: Path, *, what: str, busy: Callable[[str], DomainError]
    ) -> ExclusiveFileLock:
        """Take ownership of an inherited, already locked descriptor (the worker side of a
        handoff). The descriptor must be the lock file at `path`; it is locked again on the same
        open file description, which succeeds only if no *other* description holds the lock."""
        lock = cls(path, what=what, busy=busy)
        try:
            info = os.fstat(fd)
        except OSError:
            raise StorageLockError(f"no inherited descriptor for {what}") from None
        key = (info.st_dev, info.st_ino)
        try:
            now = os.stat(path, follow_symlinks=False)
        except FileNotFoundError:
            now = None
        if now is None or not stat.S_ISREG(now.st_mode) or (now.st_dev, now.st_ino) != key:
            raise StorageLockError(f"the inherited descriptor is not the lock file of {what}")
        with _mutex:
            if key in _held:
                raise busy(f"{what} is already held by another holder in this process")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno in _BUSY:
                    raise busy(f"{what} is held by another process") from None
                raise
            os.set_inheritable(fd, False)
            lock._fd, lock._key, lock._owner = fd, key, os.getpid()
            _held[key] = lock
            lock._finalizer = weakref.finalize(lock, _close_quietly, fd)
        return lock

    def _forget_in_child(self) -> None:
        if self._finalizer is not None:
            self._finalizer.detach()  # its descriptor number may be reused in the child
            self._finalizer = None
        if self._fd is not None:
            _close_quietly(self._fd)  # drops the reference only; the parent keeps the lock
        self._fd = None

    def __enter__(self) -> ExclusiveFileLock:
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()


class SharedFileLock:
    """A shared (`LOCK_SH`) lock on a persistent lock file, for many concurrent holders: workers
    writing into one storage pool (SPEC-009 Unit 004, O-C5). An exclusive probe on the same file
    fails while any shared holder lives, so a free probe proves that no writer remains. Not part
    of the exclusive-holder registry; handed to workers like `ExclusiveFileLock`."""

    def __init__(self, path: Path, *, what: str, file_mode: int = 0o644) -> None:
        self._path = Path(path)
        self._what = what
        self._file_mode = file_mode
        self._fd: int | None = None

    @property
    def path(self) -> Path:
        return self._path

    def acquire(self) -> None:
        if self._fd is not None:
            raise StorageLockError(f"the shared lock on {self._what} is already acquired")
        with storage_io("open lock file", self._path):
            self._path.parent.mkdir(parents=True, exist_ok=True)
            flags = os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW
            try:
                fd = os.open(self._path, flags | os.O_CREAT | os.O_EXCL, 0o600)
                os.fchmod(fd, self._file_mode)
            except FileExistsError:
                fd = os.open(self._path, flags)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            _same_file(fd, self._path, self._what)
        except BaseException:
            _close_quietly(fd)
            raise
        self._fd = fd

    def descriptor(self) -> int:
        if self._fd is None:
            raise StorageLockError(f"the shared lock on {self._what} is not held")
        return self._fd

    def relinquish(self) -> None:
        """Close without unlocking: the worker that inherited the descriptor keeps it."""
        fd, self._fd = self._fd, None
        if fd is not None:
            _close_quietly(fd)

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                _close_quietly(fd)

    @classmethod
    def adopt(cls, fd: int, path: Path, *, what: str) -> SharedFileLock:
        lock = cls(path, what=what)
        _same_file(fd, path, what)
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        os.set_inheritable(fd, False)
        lock._fd = fd
        return lock


def _same_file(fd: int, path: Path, what: str) -> None:
    info = os.fstat(fd)
    try:
        now = os.stat(path, follow_symlinks=False)
    except FileNotFoundError:
        now = None
    if (
        now is None
        or not stat.S_ISREG(now.st_mode)
        or (now.st_dev, now.st_ino)
        != (
            info.st_dev,
            info.st_ino,
        )
    ):
        raise StorageLockError(f"the lock file of {what} was replaced or removed externally")
