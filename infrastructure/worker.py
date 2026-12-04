"""The worker side of orchestration (SPEC-009 Unit 004): one job in one fresh process (Q-O2).

A worker is executed by the supervisor (never forked from it) with:
- an attempt directory holding its assignment;
- two inherited, locked descriptors: its attempt liveness lock and its device allocation lock;
- an explicit environment: `CUDA_VISIBLE_DEVICES` (the slot's GPU UUID, or empty),
  `CUBLAS_WORKSPACE_CONFIG`, pinned thread counts and `PATHOLOGY_AI_WORKER_ID` (the attempt id,
  which provenance records name).

**Order of work**
1. Adopt both locks (the descriptors must be the named lock files).
2. Verify the physical device inside the worker: the observed device must be the assigned slot
   (GPU UUID, device kind, host). A mismatch stops the worker before any work
   (`DEVICE_ASSIGNMENT_MISMATCH`).
3. Verify input integrity: the source bytes must match the checksum bound at submission.
4. Run the one workload of this process inside the numerical context (Unit 003).
5. Publish one result document. The process then exits and is never reused, contaminated or not.

**Chunk boundaries (extraction).** Before each chunk is written and committed the worker checks
free space against the reserve (`STORAGE_CAPACITY`, nothing written), and before writing a new
chunk it honours a pending cancellation (SIGTERM; `JOB_CANCELLED`). Committed chunks are kept:
a later attempt resumes them on the same physical device (Q-N7). MIL training has no partial
state worth keeping (N-8), so SIGTERM keeps its default action there; staged publication makes
that as safe as SIGKILL (Unit 001).
"""

from __future__ import annotations

import errno
import hashlib
import os
import signal
import sys
import threading
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from domain.errors import (
    DeviceSlotBusyError,
    DomainError,
    JobCancelledError,
    JobInputIntegrityError,
    StorageCapacityError,
    StorageIOError,
)
from domain.orchestration import (
    ACCELERATOR_OOM,
    INPUT_UNAVAILABLE,
    WORKER_EXCEPTION,
    DeviceClass,
    ExtractionWork,
    JobKind,
    JobSpec,
    Slot,
    job_from_document,
)
from infrastructure.attempts import ProgressWriter, read_assignment, write_result
from infrastructure.filesystems import allocated_bytes, capacity
from infrastructure.locking import ExclusiveFileLock, SharedFileLock
from infrastructure.worker_processes import AttemptAliveError

WORKER_ID_ENV = "PATHOLOGY_AI_WORKER_ID"
EXIT_SUCCEEDED, EXIT_FAILED, EXIT_NO_RESULT = 0, 3, 4


@dataclass(frozen=True, slots=True)
class WorkloadOutcome:
    artifact_identity: str
    artifact_root: str
    evidence: dict[str, Any]


class WorkloadHooks:
    """Chunk-boundary hooks given to a workload (see `embedding_store.ChunkObserver`)."""

    def __init__(
        self,
        progress: ProgressWriter,
        output_root: Path,
        reserve_floor: int,
        cancelled: threading.Event,
        workspace: Path,
        source_check: Callable[[], None] | None = None,
    ) -> None:
        self._progress = progress
        self._root = output_root
        self._floor = reserve_floor
        self._cancelled = cancelled
        self._announced: set[str] = set()
        self.workspace = workspace  # the attempt directory: private to this worker
        self._source_check = source_check

    @property
    def announced(self) -> frozenset[str]:
        return frozenset(self._announced)

    def artifact(self, identity: str) -> None:
        if identity not in self._announced:
            self._announced.add(identity)
            self._progress.write("artifact", identity=identity)

    def _capacity(self, what: str) -> None:
        free = capacity(self._root).free_bytes
        if free < self._floor:
            raise StorageCapacityError(
                f"{free} bytes free below the reserve of {self._floor} bytes; stopped before "
                f"{what} (committed chunks are kept)"
            )

    def before_write(self, store_id: str, index: int) -> None:
        self.artifact(store_id)
        if self._cancelled.is_set():
            raise JobCancelledError(f"cancelled before chunk {index} (cooperative)")
        self._capacity(f"writing chunk {index}")

    def before_commit(self, store_id: str, index: int) -> None:
        if self._source_check is not None:
            self._source_check()  # the verified source must still be the one being read
        self._capacity(f"committing chunk {index}")

    def committed(self, store_id: str, index: int, chunk_count: int, directory: Path) -> None:
        self._progress.write(
            "heartbeat",
            unit="chunk",
            index=index,
            total=chunk_count,
            materialized_bytes=allocated_bytes(directory),
        )

    def epoch(self, done: int, total: int) -> None:
        self._progress.write("heartbeat", unit="epoch", index=done - 1, total=total)


class Workload(Protocol):
    def run(self, job: JobSpec, slot: Slot, hooks: WorkloadHooks) -> WorkloadOutcome: ...

    def published(self, job: JobSpec, identity: str) -> dict[str, Any] | None:
        """Verified evidence of a published artifact, or None (used after contamination)."""
        ...


@dataclass
class WorkerRuntime:
    """What the composition root supplies (it may import torch; this module does not)."""

    workloads: Mapping[JobKind, Workload]
    verify_device: Callable[[Slot], dict[str, Any]]
    contamination: Callable[[], str | None]
    extra_env_checks: tuple[Callable[[], None], ...] = field(default_factory=tuple)


def _slot(doc: Mapping[str, Any]) -> Slot:
    return Slot(
        slot_id=doc["slot_id"],
        kind=DeviceClass(doc["kind"]),
        physical_device=doc["physical_device"],
        model=doc["model"],
        uuid=doc["uuid"],
    )


def _stat_identity(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def verify_source(job: JobSpec) -> Callable[[], None]:
    """Verify the bound SHA-256 of the WSI, and return a cheap check that it is still the same
    file, unmodified (device, inode, size, mtime and ctime as hashed). WSIs are too large to
    snapshot; the check runs before every chunk commit and once more after the run, so a source
    replaced or modified during extraction fails the job (`JOB_INPUT_INTEGRITY`)."""
    work = job.work
    assert isinstance(work, ExtractionWork)
    path = Path(job.operational.locator)
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            before = _stat_identity(os.fstat(f.fileno()))
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
            after = _stat_identity(os.fstat(f.fileno()))
    except OSError as exc:
        raise _InputUnavailable(f"the source of {work.image_id} cannot be read: {exc}") from None
    if h.hexdigest() != work.source_sha256 or before != after:
        raise JobInputIntegrityError(
            f"the source bytes of {work.image_id} differ from the checksum bound at submission"
        )

    def unchanged() -> None:
        try:
            now = _stat_identity(os.stat(path))
        except OSError:
            now = None
        if now != before:
            raise JobInputIntegrityError(
                f"the source of {work.image_id} was replaced or modified during the run"
            )

    return unchanged


class _InputUnavailable(DomainError):
    code = INPUT_UNAVAILABLE


def _error_fields(exc: BaseException) -> dict[str, Any]:
    if isinstance(exc, DomainError):
        fields: dict[str, Any] = {"error_code": exc.code, "error_detail": str(exc)[:2000]}
        if isinstance(exc, StorageIOError) and exc.errno is not None:
            fields["errno"] = errno.errorcode.get(exc.errno, str(exc.errno))
        return fields
    chain: BaseException | None = exc
    while chain is not None:
        if type(chain).__name__ == "OutOfMemoryError":  # torch.OutOfMemoryError; never retried
            return {"error_code": ACCELERATOR_OOM, "error_detail": str(chain)[:2000]}
        chain = chain.__cause__ or chain.__context__
    return {
        "error_code": WORKER_EXCEPTION,
        "error_detail": "".join(traceback.format_exception_only(type(exc), exc))[:2000],
    }


def run_worker(attempt_dir: Path, runtime: WorkerRuntime) -> int:
    """Execute the assigned job and publish its result. Returns the process exit status."""
    attempt_dir = Path(attempt_dir)
    assignment = read_assignment(attempt_dir)
    attempt_id = str(assignment["attempt_id"])
    if os.environ.get(WORKER_ID_ENV) != attempt_id:
        print(f"worker id mismatch: {os.environ.get(WORKER_ID_ENV)!r}", file=sys.stderr)
        return EXIT_NO_RESULT
    locks: list[ExclusiveFileLock | SharedFileLock] = []
    for spec in assignment["locks"]:
        fd, path, role = int(spec["fd"]), Path(spec["path"]), str(spec["role"])
        if role == "storage-pool":  # shared with every other writer of the pool (O-C5)
            locks.append(SharedFileLock.adopt(fd, path, what=role))
            continue
        busy = AttemptAliveError if role == "attempt" else DeviceSlotBusyError
        locks.append(ExclusiveFileLock.adopt(fd, path, what=role, busy=busy))
    progress = ProgressWriter(attempt_dir, attempt_id)
    progress.write("started", pid=os.getpid())
    job = job_from_document(assignment["job"])
    slot = _slot(assignment["slot"])
    cancelled = threading.Event()
    hooks: WorkloadHooks | None = None
    source_check: Callable[[], None] | None = None
    outcome: dict[str, Any]
    try:
        placement = runtime.verify_device(slot)
        progress.write("device-verified", **placement)
        for check in runtime.extra_env_checks:
            check()
        if job.kind is JobKind.EXTRACTION:
            source_check = verify_source(job)
            progress.write("input-verified")
            signal.signal(signal.SIGTERM, lambda *_: cancelled.set())
        hooks = WorkloadHooks(
            progress,
            Path(job.work.output_root),
            int(assignment["reserve_floor_bytes"]),
            cancelled,
            attempt_dir,
            source_check,
        )
        done = runtime.workloads[job.kind].run(job, slot, hooks)
        if source_check is not None:
            source_check()  # after publication too: report the run as unbound, never as valid
        outcome = {
            "outcome": "succeeded",
            "artifact": {
                "identity": done.artifact_identity,
                "root": done.artifact_root,
                "evidence": done.evidence,
            },
            "placement": placement,
        }
    except JobCancelledError as exc:
        outcome = {"outcome": "cancelled", **_error_fields(exc)}
    except Exception as exc:  # every failure is reported as a typed result
        outcome = {"outcome": "failed", **_error_fields(exc)}
        identity = _announced(hooks)
        if runtime.contamination() is not None and identity is not None:
            evidence = runtime.workloads[job.kind].published(job, identity)
            if evidence is not None:  # published and verified before the restore failed
                outcome = {
                    "outcome": "succeeded",
                    "artifact": {
                        "identity": identity,
                        "root": job.work.output_root,
                        "evidence": evidence,
                    },
                    "failure_after_publication": _error_fields(exc),
                }
    contamination = runtime.contamination()
    outcome["contaminated"] = contamination is not None
    if contamination is not None:
        outcome["contamination"] = contamination
    try:
        progress.write("finished", outcome=outcome["outcome"])
        write_result(attempt_dir, attempt_id, outcome)
    except OSError as exc:  # a reporting failure: reconciliation decides from the artifacts
        print(f"result could not be published: {exc}", file=sys.stderr)
        return EXIT_NO_RESULT
    finally:
        progress.close()
    return EXIT_SUCCEEDED if outcome["outcome"] == "succeeded" else EXIT_FAILED


def _announced(hooks: WorkloadHooks | None) -> str | None:
    if hooks is not None and len(hooks.announced) == 1:
        return next(iter(hooks.announced))
    return None
