"""SPEC-009 Unit 001: embedding-store writer exclusion, lock lifecycle, readers and typed I/O.

Promotes readiness probes P4-A (stale second writer), P4-B (write/commit interleave), P4-C
(creation race) and P4-D (fixed temporary names) to regression tests.
"""

from __future__ import annotations

import errno
import fcntl
import gc
import os
import stat
import subprocess
import sys
import threading
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import infrastructure.embedding_store as es
from domain.embedding import RecoveryPolicy, StoreState
from domain.errors import (
    DomainError,
    EmbeddingStoreBusyError,
    EmbeddingStoreConflictError,
    EmbeddingStoreCorruptError,
    EmbeddingStoreError,
    EmbeddingStoreIncompleteError,
    StorageIOError,
    StorageLockError,
)
from infrastructure.durable import new_file, temporary_for
from infrastructure.embedding_store import (
    CHUNKS,
    DATA,
    HEADER,
    MANIFEST,
    NumpyEmbeddingStoreProvider,
)
from infrastructure.locking import LOCKS, ExclusiveFileLock, lock_path
from infrastructure.mil_bags import NumpyBagSource
from tests.contract.test_embedding_store import fill, make_header, manifest_for, rows_for
from tests.storage_support import REPO_ROOT, Holder, child_env, tree

R = RecoveryPolicy.RESUME_VERIFIED


@pytest.fixture
def provider(tmp_path: Path) -> NumpyEmbeddingStoreProvider:
    return NumpyEmbeddingStoreProvider(tmp_path)


def _store_files(provider: NumpyEmbeddingStoreProvider, store_id: str) -> dict[str, str]:
    return tree(provider.root / store_id)


# --------------------------------------------------------------------------- exclusion


def test_second_writer_in_process_is_busy_before_touching_files(
    provider: NumpyEmbeddingStoreProvider,
) -> None:
    """P4-A: a second handle used to rewrite rows of a chunk the first had committed."""
    h = make_header()
    a = provider.open(h, recovery=R)
    fill(a, [0])
    before = _store_files(provider, h.store_id)
    with pytest.raises(EmbeddingStoreBusyError) as info:
        provider.open(h, recovery=R)
    assert info.value.code == "EMBEDDING_STORE_BUSY"
    assert _store_files(provider, h.store_id) == before
    # a second provider object on the same root is the same lock
    with pytest.raises(EmbeddingStoreBusyError):
        NumpyEmbeddingStoreProvider(provider.root).open(h, recovery=R)
    fill(a, [1, 2])
    a.finalize(manifest_for(a))
    a.close()
    again = provider.open(h, recovery=R)
    assert again.inspect().state is StoreState.FINALIZED
    again.close()


def test_writer_in_another_process_makes_open_busy(tmp_path: Path) -> None:
    provider = NumpyEmbeddingStoreProvider(tmp_path)
    h = make_header(seed="p")
    with Holder("store", tmp_path, "p") as holder:
        before = _store_files(provider, h.store_id)
        with pytest.raises(EmbeddingStoreBusyError, match="another process"):
            provider.open(h, recovery=R)
        assert _store_files(provider, h.store_id) == before
        holder.release()
    store = provider.open(h, recovery=R)
    fill(store)
    store.close()


def test_creation_race_never_reallocates_over_a_committed_chunk(
    provider: NumpyEmbeddingStoreProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P4-C: B used to pass the header check, then truncate A's data with `open_memmap(w+)`."""
    h = make_header()
    entered, proceed = threading.Event(), threading.Event()
    real = es._allocate

    def gated(directory: Path, header: Any) -> None:
        if threading.current_thread().name == "A":
            entered.set()
            assert proceed.wait(30)
        real(directory, header)

    monkeypatch.setattr(es, "_allocate", gated)
    result: dict[str, Any] = {}

    def creator() -> None:
        store = provider.open(h, recovery=R)
        fill(store, [0])
        result["sha"] = store.inspect().committed[0].rows_sha256
        store.close()

    a = threading.Thread(target=creator, name="A")
    a.start()
    assert entered.wait(30)  # A holds the lock and is inside allocation
    with pytest.raises(EmbeddingStoreBusyError):
        provider.open(h, recovery=R)  # B
    proceed.set()
    a.join(30)
    store = provider.open_existing(h.store_id)
    ins = store.inspect()
    assert ins.corrupt == () and ins.committed[0].rows_sha256 == result["sha"]


def test_write_commit_interleave_across_handles_is_impossible(
    provider: NumpyEmbeddingStoreProvider,
) -> None:
    """P4-B: two handles used to write different bytes into one chunk before committing."""
    h = make_header(seed="b")
    a = provider.open(h, recovery=R)
    a.write_chunk(1, rows_for(h, 1))
    with pytest.raises(EmbeddingStoreBusyError):
        provider.open(h, recovery=R)
    a.commit_chunk(1)
    assert a.inspect().committed_indices == {1}
    a.close()


# --------------------------------------------------------------------------- lifecycle


def test_lock_is_released_on_close_exception_and_garbage_collection(
    provider: NumpyEmbeddingStoreProvider,
) -> None:
    h = make_header()
    store = provider.open(h, recovery=R)
    store.close()
    store.close()  # idempotent
    with pytest.raises(EmbeddingStoreError, match="closed"):
        store.write_chunk(0, rows_for(h, 0))
    with pytest.raises(RuntimeError, match="boom"), provider.open(h, recovery=R) as inside:
        fill(inside, [0])
        raise RuntimeError("boom")
    leaked = provider.open(h, recovery=R)
    del leaked
    gc.collect()
    store = provider.open(h, recovery=R)  # the collected handle's lock was released
    assert store.inspect().committed_indices == {0}
    store.close()


def test_lock_files_persist_and_are_never_removed_or_replaced(
    provider: NumpyEmbeddingStoreProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = make_header()
    path = lock_path(provider.root, h.store_id)
    touched: list[str] = []
    for name in ("unlink", "remove", "rename", "replace", "truncate", "ftruncate"):
        real = getattr(os, name)

        def spy(*args: Any, _real: Any = real, _name: str = name, **kw: Any) -> Any:
            touched.extend(f"{_name}:{a}" for a in args[:2] if isinstance(a, str | Path))
            return _real(*args, **kw)

        monkeypatch.setattr(os, name, spy)
    inode = None
    for i in range(30):
        store = provider.open(h, recovery=R)
        if i == 0:
            fill(store)
            store.finalize(manifest_for(store))
        info = path.stat()
        assert inode in (None, info.st_ino) and info.st_size == 0
        inode = info.st_ino
        store.close()
    assert path.exists() and path.stat().st_ino == inode
    assert not [t for t in touched if f"{os.sep}{LOCKS}{os.sep}" in t]


def test_externally_replaced_lock_file_is_refused(
    provider: NumpyEmbeddingStoreProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = make_header()
    path = lock_path(provider.root, h.store_id)
    real = fcntl.flock

    def replace_then_lock(fd: int, op: int) -> None:
        if op & fcntl.LOCK_EX:
            other = path.with_name("intruder")
            other.write_bytes(b"")
            os.rename(other, path)  # someone replaced the lock file after we opened it
        real(fd, op)

    monkeypatch.setattr(fcntl, "flock", replace_then_lock)
    with pytest.raises(StorageLockError, match="replaced or removed"):
        provider.open(h, recovery=R)
    assert not (provider.root / h.store_id).exists()


@pytest.mark.parametrize("code", [errno.ENOLCK, errno.EOPNOTSUPP])
def test_filesystems_without_flock_are_refused(
    provider: NumpyEmbeddingStoreProvider, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    def unsupported(fd: int, op: int) -> None:
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(fcntl, "flock", unsupported)
    with pytest.raises(StorageLockError, match="local POSIX"):
        provider.open(make_header(), recovery=R)


def test_symlinked_lock_file_is_refused(provider: NumpyEmbeddingStoreProvider) -> None:
    h = make_header()
    path = lock_path(provider.root, h.store_id)
    path.parent.mkdir(parents=True)
    (provider.root / "elsewhere").write_bytes(b"")
    path.symlink_to(provider.root / "elsewhere")
    with pytest.raises(StorageLockError, match="symlink"):
        provider.open(h, recovery=R)


def test_lock_descriptor_is_close_on_exec(tmp_path: Path) -> None:
    lock = ExclusiveFileLock(tmp_path / "x.lock", what="x", busy=EmbeddingStoreBusyError)
    with lock:
        fd = lock._fd
        assert fd is not None and not os.get_inheritable(fd)
        assert fcntl.fcntl(fd, fcntl.F_GETFD) & fcntl.FD_CLOEXEC
        with pytest.raises(StorageLockError):
            lock.acquire()  # not reentrant
    assert not lock.held


# --------------------------------------------------------------------------- fork


def _fork(child: Any) -> int:
    """Run `child()` in a forked child; return its exit status (0 = all assertions held)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # fork with threads
        pid = os.fork()
    if pid == 0:  # pragma: no cover - runs in the child
        code = 1
        try:
            code = int(child())
        except BaseException:
            code = 2
        finally:
            os._exit(code)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)


def test_forked_child_neither_owns_nor_releases_the_parents_lock(tmp_path: Path) -> None:
    provider = NumpyEmbeddingStoreProvider(tmp_path)
    h = make_header(seed="f")
    store = provider.open(h, recovery=R)

    def child() -> int:
        try:
            store.write_chunk(0, rows_for(h, 0))
            return 3  # must not be allowed
        except StorageLockError:
            pass
        store.close()  # must not unlock the parent's lock
        return 0

    assert _fork(child) == 0
    probe = subprocess.run(
        [sys.executable, "-c", _TRY_OPEN, str(tmp_path), "f"],
        cwd=REPO_ROOT,
        env=child_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert probe.stdout.strip() == "BUSY", probe.stderr  # the parent still holds it
    fill(store, [0])  # and still owns it
    store.close()


_TRY_OPEN = """
import sys
from pathlib import Path
from domain.embedding import RecoveryPolicy
from domain.errors import EmbeddingStoreBusyError
from infrastructure.embedding_store import NumpyEmbeddingStoreProvider
from tests.contract.test_embedding_store import make_header
try:
    s = NumpyEmbeddingStoreProvider(Path(sys.argv[1])).open(
        make_header(seed=sys.argv[2]), recovery=RecoveryPolicy.RESUME_VERIFIED)
    s.close(); print("ACQUIRED")
except EmbeddingStoreBusyError:
    print("BUSY")
"""


def test_forked_child_cannot_prolong_a_released_lock(tmp_path: Path) -> None:
    provider = NumpyEmbeddingStoreProvider(tmp_path)
    h = make_header(seed="g")
    store = provider.open(h, recovery=R)
    r, w = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:  # pragma: no cover - child: stay alive until the parent is done
        os.close(w)
        os.read(r, 1)
        os._exit(0)
    os.close(r)
    try:
        store.close()  # parent releases while the forked child is still alive
        probe = subprocess.run(
            [sys.executable, "-c", _TRY_OPEN, str(tmp_path), "g"],
            cwd=REPO_ROOT,
            env=child_env(),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert probe.stdout.strip() == "ACQUIRED", probe.stderr
    finally:
        os.write(w, b"x")
        os.close(w)
        os.waitpid(pid, 0)


def test_multiprocessing_fork_child_does_not_hold_the_lock(tmp_path: Path) -> None:
    import multiprocessing as mp

    lock = ExclusiveFileLock(tmp_path / "m.lock", what="m", busy=EmbeddingStoreBusyError)
    lock.acquire()
    ctx = mp.get_context("fork")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        child = ctx.Process(target=_hold_briefly, args=(lock,))
        child.start()
    lock.release()
    again = ExclusiveFileLock(tmp_path / "m.lock", what="m", busy=EmbeddingStoreBusyError)
    again.acquire()  # the still-running child does not prolong the released lock
    again.release()
    child.join(30)
    assert child.exitcode == 0


def _hold_briefly(lock: ExclusiveFileLock) -> None:  # pragma: no cover - child process
    import time

    assert not lock.held
    time.sleep(2)


# --------------------------------------------------------------------------- readers


def test_read_only_access_creates_nothing_and_works_on_read_only_trees(tmp_path: Path) -> None:
    provider = NumpyEmbeddingStoreProvider(tmp_path)
    h = make_header()
    store = provider.open(h, recovery=R)
    fill(store)
    store.finalize(manifest_for(store))
    store.close()
    (tmp_path / LOCKS).rename(tmp_path / ".locks-moved")  # prove readers do not need it
    before = tree(tmp_path)
    modes = {p: p.stat().st_mode for p in [tmp_path, *tmp_path.rglob("*")]}
    try:
        for p in modes:
            p.chmod(stat.S_IMODE(p.stat().st_mode) & ~0o222)
        reader = provider.open_existing(h.store_id)
        assert reader.inspect().state is StoreState.FINALIZED
        assert reader.finalized_manifest()["status"] == "finalized"
        reader.close()
        bags = NumpyBagSource([tmp_path])
        assert bags.describe(h.store_id).rows == h.layout.rows
        assert bags.read(h.store_id, (0, 3)).shape == (2, h.layout.dim)
        bags.close()
    finally:
        for p, mode in sorted(modes.items(), key=lambda kv: -len(kv[0].parts)):
            p.chmod(stat.S_IMODE(mode))
    assert tree(tmp_path) == before
    assert not (tmp_path / LOCKS).exists()


def test_a_reader_during_creation_gets_a_typed_incomplete_error(
    provider: NumpyEmbeddingStoreProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = make_header()
    entered, proceed = threading.Event(), threading.Event()
    real = es._allocate

    def gated(directory: Path, header: Any) -> None:
        real(directory, header)
        entered.set()  # data allocated, header not written yet
        assert proceed.wait(30)

    monkeypatch.setattr(es, "_allocate", gated)
    writer = threading.Thread(target=lambda: provider.open(h, recovery=R).close())
    writer.start()
    assert entered.wait(30)
    try:
        with pytest.raises(EmbeddingStoreIncompleteError):
            provider.open_existing(h.store_id)
        with pytest.raises(EmbeddingStoreIncompleteError):
            NumpyBagSource([provider.root]).describe(h.store_id)
    finally:
        proceed.set()
        writer.join(30)


def test_concurrent_reader_sees_only_verified_snapshots(
    provider: NumpyEmbeddingStoreProvider,
) -> None:
    h = make_header(rows=64, chunk_rows=2)
    writer = provider.open(h, recovery=R)
    done = threading.Event()
    seen: list[tuple[StoreState, int]] = []
    errors: list[BaseException] = []

    def read_loop() -> None:
        while not done.is_set():
            try:
                reader = provider.open_existing(h.store_id)
                ins = reader.inspect()
                assert ins.corrupt == (), ins.corrupt
                if ins.state is StoreState.FINALIZED:
                    assert len(ins.committed) == h.layout.chunk_count
                else:
                    try:  # the writer may finalize between the two inspections
                        body = reader.finalized_manifest()
                        assert body["status"] == "finalized"
                        assert body["store"]["store_id"] == h.store_id
                    except EmbeddingStoreIncompleteError:
                        pass
                seen.append((ins.state, len(ins.committed)))
                reader.close()
            except BaseException as exc:  # recorded; the assertion below reports it
                errors.append(exc)
                return

    thread = threading.Thread(target=read_loop)
    thread.start()
    fill(writer)
    writer.finalize(manifest_for(writer))
    writer.close()
    done.set()
    thread.join(30)
    assert not errors, errors
    counts = [n for _, n in seen]
    assert counts == sorted(counts)  # snapshots never go backwards
    final = provider.open_existing(h.store_id)
    assert final.inspect().state is StoreState.FINALIZED


def test_a_manifest_appearing_during_verification_is_never_returned_unchecked(
    provider: NumpyEmbeddingStoreProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = make_header()
    store = provider.open(h, recovery=R)
    fill(store)  # every chunk committed, not finalized
    store.close()
    reader = provider.open_existing(h.store_id)
    real = es.NumpyEmbeddingStore._content
    planted: list[bool] = []

    def plant(self: Any, commits: Any) -> Any:
        if not planted:  # a forged manifest appears while the reader verifies
            planted.append(True)
            (provider.root / h.store_id / MANIFEST).write_bytes(es._document({"status": "x"}))
        return real(self, commits)

    monkeypatch.setattr(es.NumpyEmbeddingStore, "_content", plant)
    with pytest.raises((EmbeddingStoreIncompleteError, EmbeddingStoreCorruptError)):
        reader.finalized_manifest()


def test_recovery_never_truncates_a_file_a_reader_has_mapped(tmp_path: Path) -> None:
    provider = NumpyEmbeddingStoreProvider(tmp_path)
    h = make_header(rows=12, chunk_rows=4)
    store = provider.open(h, recovery=R)
    fill(store)
    store.finalize(manifest_for(store))
    store.close()
    data = tmp_path / h.store_id / DATA
    old = np.load(data, mmap_mode="r")[:].copy()
    reader = subprocess.Popen(
        [sys.executable, "-c", _MAPPED_READER, str(data)],
        cwd=REPO_ROOT,
        env=child_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert reader.stdout is not None and reader.stdin is not None
    assert reader.stdout.readline().strip() == "MAPPED"
    raw = bytearray(data.read_bytes())
    raw[-1] ^= 0x01  # corrupt the last chunk in place (not a protocol write)
    data.write_bytes(bytes(raw))
    recovering = provider.open(h, recovery=RecoveryPolicy.DISCARD_CORRUPT)
    assert recovering.inspect().state is StoreState.INTERRUPTED
    recovering.close()
    out, err = reader.communicate("\n", timeout=60)
    assert reader.returncode == 0, err  # no SIGBUS: the mapping stayed valid
    assert out.split()[-1] == str(float(np.asarray(old, dtype=np.float64)[:-1].sum()))


_MAPPED_READER = """
import sys
import numpy as np
m = np.load(sys.argv[1], mmap_mode="r")
_ = float(m[0, 0])
print("MAPPED", flush=True)
sys.stdin.readline()
print(float(np.asarray(m, dtype=np.float64)[:-1].sum()), flush=True)
"""


# --------------------------------------------------------------------------- temporaries


def test_temporary_names_are_unique_and_exclusive(tmp_path: Path) -> None:
    target = tmp_path / "header.json"
    names = {temporary_for(target).name for _ in range(1000)}
    assert len(names) == 1000
    tmp = temporary_for(target)
    tmp.write_bytes(b"someone else's")
    with pytest.raises(FileExistsError), new_file(tmp):
        pass
    assert tmp.read_bytes() == b"someone else's"  # never truncated


def test_abandoned_temporaries_are_removed_only_under_the_lock(
    provider: NumpyEmbeddingStoreProvider,
) -> None:
    h = make_header()
    store = provider.open(h, recovery=R)
    fill(store, [0])
    store.close()
    d = provider.root / h.store_id
    plant = {
        d / f".{HEADER}.tmp": True,  # fixed name written before SPEC-009
        d / f".{DATA}.123.0123456789abcdef.tmp": True,
        d / CHUNKS / ".00000002.json.tmp": True,
        d / CHUNKS / ".00000003.json.77.fedcba9876543210.tmp": True,
        d / ".notes.tmp": False,  # not a store temporary
        d / ".keep": False,
        d / CHUNKS / ".other.json.tmp": False,
    }
    for p in plant:
        p.write_bytes(b"x")
    reader = provider.open_existing(h.store_id)
    reader.inspect()
    assert all(p.exists() for p in plant)  # readers remove nothing
    store = provider.open(h, recovery=R)
    assert sorted(store.removed_temporaries) == sorted(
        str(p.relative_to(d)) for p, cleanable in plant.items() if cleanable
    )
    assert all(p.exists() is not cleanable for p, cleanable in plant.items())
    assert store.inspect().committed_indices == {0}
    store.close()


# --------------------------------------------------------------------------- typed I/O


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EIO, errno.EROFS])
def test_io_failures_are_typed_and_commit_nothing(
    provider: NumpyEmbeddingStoreProvider, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    h = make_header()
    store = provider.open(h, recovery=R)
    store.write_chunk(0, rows_for(h, 0))
    real = os.replace

    def failing(src: Any, dst: Any) -> None:
        if str(dst).endswith(".json"):
            raise OSError(code, os.strerror(code))
        real(src, dst)

    monkeypatch.setattr(os, "replace", failing)
    with pytest.raises(StorageIOError) as info:
        store.commit_chunk(0)
    exc = info.value
    assert isinstance(exc, OSError) and isinstance(exc, DomainError)
    assert exc.errno == code and exc.code == "STORAGE_IO"
    monkeypatch.undo()
    assert store.inspect().committed_indices == set()
    assert not list((provider.root / h.store_id / CHUNKS).iterdir())  # no temporary left
    with pytest.raises(EmbeddingStoreConflictError):
        store.commit_chunk(1)  # still typed for protocol violations
    store.close()
