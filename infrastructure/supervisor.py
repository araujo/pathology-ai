"""The orchestration supervisor (SPEC-009 Unit 004): the single owner and writer of a job ledger.

It never imports torch and never initializes CUDA: devices come from `nvidia-smi`; numerical work
happens only in workers, each a fresh process executed (never forked) for exactly one job.

**Lock order** (acquired in this order, released in reverse; never held while waiting):
1. ledger ownership (`<run>/.locks/ledger.lock`): held for the supervisor's lifetime;
2. device allocation (`<namespace>/<GPU UUID>.lock`, `mps.lock`, or ledger-local CPU slots);
3. attempt liveness (`<run>/.locks/attempt-<id>.lock`).
Locks 2 and 3 are taken immediately before launch and handed to the worker, so the worker owns
them until it exits. Artifact locks and claims (Unit 001) are taken by workers only; the
supervisor never takes, waits for or breaks them.

**Crash behaviour**
- Supervisor crash: workers continue (own session). Their device and attempt locks stay held,
  so no other supervisor can use their GPU and no replacement work is scheduled. On restart,
  `reconcile` adopts live attempts (lock held) and finishes ended ones (lock free).
- Worker crash: the kernel releases both locks. The attempt's result (if any) and its artifacts
  decide the outcome; an expired lease alone never does.

**What is decided from what**: completion from verified artifacts; liveness from attempt locks;
signalling from a held lock plus a matching process start token; retries from the domain matrix
(`domain.orchestration.classify`). Retries never change any scientific or numerical setting.
"""

from __future__ import annotations

import json
import os
import secrets
import signal
import socket
import subprocess
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from domain.errors import (
    DeviceSlotBusyError,
    DomainError,
    LedgerConflictError,
)
from domain.orchestration import (
    WALL_TIME_EXCEEDED,
    WORKER_CRASH,
    AttemptEnd,
    AttemptState,
    BlockReason,
    DeviceClass,
    Disposition,
    ExtractionWork,
    JobKind,
    JobSpec,
    JobState,
    MILWork,
    Slot,
    StorageReserve,
    admissible,
    classify,
    job_from_document,
    same_physical_device,
)
from infrastructure.attempts import (
    LOG,
    attempt_directory,
    read_progress,
    read_result,
    write_assignment,
)
from infrastructure.durable import publish_new
from infrastructure.embedding_store import NumpyEmbeddingStoreProvider
from infrastructure.filesystems import capacity
from infrastructure.gpu_inventory import DeviceLocks
from infrastructure.ledger import SLOT_AVAILABLE, SLOT_QUARANTINED, AttemptRow, JobLedger, JobRow
from infrastructure.locking import SharedFileLock
from infrastructure.reconciliation import (
    ABSENT,
    CORRUPT,
    FINALIZED,
    PARTIAL,
    UNAUTHORIZED,
    ArtifactFinding,
    inspect_job_artifact,
)
from infrastructure.source_binding import discard_bound_sources
from infrastructure.storage_pools import StoragePools
from infrastructure.worker_processes import (
    attempt_lock,
    attempt_terminated,
    launch,
    signal_verified,
    start_token,
)

INBOX = "inbox"
PROCESSED = "processed"
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
# Variables that could change numerics behind the numerical context: removed or pinned.
_NUMERICS_ENV_REMOVED = ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "PYTORCH_ENABLE_MPS_FALLBACK")
ALLOWED_CUBLAS_WORKSPACE = (":4096:8", ":16:8")


@dataclass
class SupervisorConfig:
    run_root: Path
    slots: tuple[Slot, ...]
    launcher: tuple[str, ...]  # the worker command; the attempt directory is appended
    device_locks: DeviceLocks
    authorized: Callable[[str], bool]  # resolves a hardware-validation authorization now
    # Pipelines for reconciliation's scientific-binding check (O-C3). None: no finalized
    # extraction artifact is ever accepted without a worker report (fail closed).
    definitions_root: Path | None
    # Recomputes an extraction job's (plan digest, patch-manifest digest); None: unverifiable.
    recompute_plan: Callable[[JobSpec], tuple[str, str]] | None
    reserve: StorageReserve = field(default_factory=StorageReserve)
    # Storage-pool coordination namespace (O-C5); defaults to the device-lock namespace. Every
    # ledger sharing a filesystem must use the same one.
    storage_pool_directory: Path | None = None
    threads: int = 1
    lease_s: float = 300.0
    poll_s: float = 0.5
    cancel_grace_s: float = 30.0
    cublas_workspace: str = ":4096:8"
    worker_cwd: Path | None = None
    extra_env: Mapping[str, str] = field(default_factory=dict)
    hostname: str = field(default_factory=socket.gethostname)
    clock: Callable[[], float] = time.time

    def __post_init__(self) -> None:
        if self.cublas_workspace not in ALLOWED_CUBLAS_WORKSPACE:
            raise ValueError(f"CUBLAS_WORKSPACE_CONFIG must be one of {ALLOWED_CUBLAS_WORKSPACE}")
        if self.threads < 1:
            raise ValueError("threads must be at least 1")
        ids = [s.slot_id for s in self.slots]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate slots")


@dataclass
class _Cancel:
    sent_term: float | None = None
    sent_kill: float | None = None


# --------------------------------------------------------------------------- inbox (Q-O3)


def deliver(run_root: Path, request: dict[str, Any]) -> Path:
    """Queue a ledger request (submit, cancel, release) for the ledger owner. Requests are
    write-once files; ingestion is idempotent."""
    directory = Path(run_root) / INBOX
    directory.mkdir(parents=True, exist_ok=True)
    name = f"{time.time_ns():020d}-{os.getpid()}-{secrets.token_hex(6)}.json"
    path = directory / name
    publish_new(path, (json.dumps(request, sort_keys=True) + "\n").encode())
    return path


def ingest_inbox(ledger: JobLedger, run_root: Path) -> list[dict[str, Any]]:
    """Apply queued requests in arrival order; each file then moves to `inbox/processed/`."""
    from domain.orchestration import SlideBatch, SlideEntry

    directory = Path(run_root) / INBOX
    if not directory.is_dir():
        return []
    done = directory / PROCESSED
    done.mkdir(exist_ok=True)
    out: list[dict[str, Any]] = []
    for path in sorted(p for p in directory.iterdir() if p.suffix == ".json"):
        try:
            request = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue  # being written (it appears atomically) or foreign: skipped
        kind = request.get("kind")
        result: dict[str, Any] = {"request": path.name, "kind": kind}
        try:
            if kind == "submit":
                ids: list[dict[str, Any]] = []
                for doc in request["jobs"]:
                    job_id, created = ledger.submit(job_from_document(doc))
                    ids.append({"job_id": job_id, "created": created})
                if request.get("batch"):
                    b = request["batch"]
                    batch = SlideBatch(tuple(SlideEntry(**e) for e in b["entries"]))
                    ledger.record_batch(batch, [i["job_id"] for i in ids])
                result["jobs"] = ids
            elif kind == "cancel":
                result["state"] = ledger.request_cancel(request["job_id"]).state.value
            elif kind == "release":
                result["state"] = release(ledger, request["job_id"], request.get("note"))
            elif kind == "unquarantine":
                ledger.set_slot_state(request["slot"], SLOT_AVAILABLE, request.get("note"))
                result["slot"] = request["slot"]
            else:
                result["error"] = f"unknown request kind {kind!r}"
        except DomainError as exc:
            result["error"] = f"{exc.code}: {exc}"
        ledger.event("request", None, None, **result)
        os.replace(path, done / path.name)
        out.append(result)
    return out


def release(ledger: JobLedger, job_id: str, note: str | None) -> str:
    """Operator decision: a BLOCKED job is queued again (every check runs again at dispatch;
    nothing about the job or its artifacts changes)."""
    # A job with prerequisites waits again, so they are re-verified before it can run.
    target = JobState.WAITING if ledger.prerequisites(job_id) else JobState.QUEUED
    row = ledger.transition(
        job_id,
        JobState.BLOCKED,
        target,
        event="released",
        payload={"note": note},
        block_reason=None,
        not_before=0,
        busy_waited=0,
        busy_count=0,
    )
    return row.state.value


# --------------------------------------------------------------------------- supervisor


class Supervisor:
    def __init__(self, ledger: JobLedger, config: SupervisorConfig) -> None:
        if ledger.owner is None or not ledger.owner.held:
            raise LedgerConflictError("the supervisor must own the ledger")
        self.ledger = ledger
        self.config = config
        self._procs: dict[str, subprocess.Popen[bytes]] = {}
        self._cancels: dict[str, _Cancel] = {}
        self._noted: set[tuple[str, str]] = set()  # (job or slot, condition) already evented
        self._clock = config.clock
        self._pools = StoragePools(
            config.storage_pool_directory or config.device_locks.directory,
            ledger.ledger_id,
            config.device_locks.file_mode,
        )
        ledger.on_close(self._pools.release_all)
        ledger.register_slots(
            [(s.slot_id, s.kind.value, s.physical_device, s.model) for s in config.slots]
        )

    # ------------------------------------------------------------------ helpers

    @property
    def run_root(self) -> Path:
        return self.config.run_root

    def _note_once(
        self,
        key: str,
        condition: str,
        *,
        job_id: str | None = None,
        attempt_id: str | None = None,
        **payload: Any,
    ) -> None:
        """Record a recurring condition once per supervisor lifetime (keeps the log readable)."""
        if (key, condition) not in self._noted:
            self._noted.add((key, condition))
            job = job_id or (key if key.startswith("pai-job-") else None)
            self.ledger.event(condition, job, attempt_id, **payload)

    def _slot(self, slot_id: str) -> Slot | None:
        return next((s for s in self.config.slots if s.slot_id == slot_id), None)

    def _quarantined(self) -> set[str]:
        return {r.slot for r in self.ledger.slots() if r.state == SLOT_QUARANTINED}

    # ------------------------------------------------------------------ main loop

    def step(self) -> None:
        ingest_inbox(self.ledger, self.run_root)
        self._poll_attempts()
        self._deadlines()
        self._cancellations()
        self._timers()
        self._blocked_rechecks()
        self._dependencies()
        self._dispatch()

    def idle(self) -> bool:
        """Nothing active, nothing timed, and nothing this inventory can still dispatch now."""
        if self.ledger.attempts(states=(AttemptState.CLAIMED, AttemptState.RUNNING)):
            return False
        # With nothing active and no timer pending, WAITING and stranded QUEUED jobs cannot change
        # until something external does (a resubmission, an operator decision, more slots).
        now = self._clock()
        for job in self.ledger.jobs((JobState.RETRY_WAIT, JobState.QUEUED)):
            if job.not_before > now:
                return False
        return True

    def run(self, *, until_idle: bool = True, max_seconds: float | None = None) -> None:
        start = self._clock()
        self.reconcile()
        while True:
            self.step()
            if until_idle and self.idle():
                return
            if max_seconds is not None and self._clock() - start > max_seconds:
                return
            time.sleep(self.config.poll_s)

    # ------------------------------------------------------------------ reconciliation

    def reconcile(self) -> None:
        """Run at start-up (and by `reconcile`): adopt live attempts, finish ended ones."""
        ingest_inbox(self.ledger, self.run_root)
        for a in self.ledger.attempts(states=(AttemptState.CLAIMED, AttemptState.RUNNING)):
            if a.attempt_id in self._procs:
                continue
            if attempt_terminated(self.run_root, a.attempt_id):
                self._finish(a, exit_status=None, signal_number=None)
            else:
                self.ledger.event(
                    "adopted-live-attempt",
                    a.job_id,
                    a.attempt_id,
                    pid=a.pid,
                    lease_expired=a.lease_expiry < self._clock(),
                )
        self._blocked_rechecks()

    # ------------------------------------------------------------------ attempts

    def _poll_attempts(self) -> None:
        for a in self.ledger.attempts(states=(AttemptState.CLAIMED, AttemptState.RUNNING)):
            self._ingest_progress(a)
            proc = self._procs.get(a.attempt_id)
            if proc is not None:
                code = proc.poll()
                if code is None:
                    continue
                if not attempt_terminated(self.run_root, a.attempt_id):
                    # The process exited but another process still holds its attempt lock.
                    self._note_once(a.job_id, "worker-exited-lock-held", attempt=a.attempt_id)
                    continue
                del self._procs[a.attempt_id]
                status = code if code >= 0 else None
                sig = -code if code < 0 else None
                self._finish(
                    self.ledger.attempt(a.attempt_id), exit_status=status, signal_number=sig
                )
            elif attempt_terminated(self.run_root, a.attempt_id):
                self._finish(
                    self.ledger.attempt(a.attempt_id), exit_status=None, signal_number=None
                )
            elif a.lease_expiry < self._clock():
                # Not proof of anything: the worker still holds its attempt lock.
                self._note_once(
                    a.attempt_id,
                    "lease-expired-worker-alive",
                    job_id=a.job_id,
                    attempt_id=a.attempt_id,
                    pid=a.pid,
                )

    def _ingest_progress(self, a: AttemptRow) -> None:
        directory = Path(a.attempt_dir)
        read = read_progress(directory, a.attempt_id)
        if read.lines <= a.progress_lines:
            return
        summary = dict(a.progress)
        identity = None
        materialized = None
        for r in read.records:
            kind = r.get("kind")
            summary["phase"] = kind
            if kind == "heartbeat":
                summary.update(
                    unit=r.get("unit"),
                    index=r.get("index"),
                    total=r.get("total"),
                    heartbeats=int(summary.get("heartbeats", 0)) + 1,
                )
                if r.get("materialized_bytes") is not None:
                    materialized = int(r["materialized_bytes"])
                    summary["materialized_bytes"] = materialized
            elif kind == "artifact":
                identity = str(r["identity"])
            elif kind == "device-verified":
                summary["placement"] = {
                    k: v for k, v in r.items() if k not in ("schema_version", "attempt", "kind")
                }
        summary["updated"] = self._clock()
        self.ledger.heartbeat(
            a.attempt_id,
            progress=summary,
            lines=read.lines,
            materialized_bytes=materialized,
            lease_expiry=self._clock() + self.config.lease_s,
            artifact_identity=identity,
        )

    def _finish(self, a: AttemptRow, *, exit_status: int | None, signal_number: int | None) -> None:
        """Termination is confirmed (attempt lock free): classify and move the job on."""
        self._ingest_progress(a)
        a = self.ledger.attempt(a.attempt_id)
        job = self.ledger.job(a.job_id)
        directory = Path(a.attempt_dir)
        try:  # a killed worker's bound source view (Unit 005-A); its owner has terminated
            if discard_bound_sources(directory):
                self.ledger.event("bound-source-discarded", a.job_id, a.attempt_id)
        except OSError as exc:
            self.ledger.event("bound-source-not-discarded", a.job_id, a.attempt_id, detail=str(exc))
        result = read_result(directory, a.attempt_id)
        if (
            a.state is AttemptState.CLAIMED
            and result is None
            and not read_progress(directory, a.attempt_id).records
        ):
            # No process ever ran this attempt (crash between claim and launch): undo it.
            target = JobState.CANCELLED if job.cancel_requested else JobState.QUEUED
            self.ledger.abandon_attempt(a.attempt_id, job_state=target, reason="never-started")
            return
        end = AttemptEnd(
            has_result=result is not None,
            outcome=None if result is None else result.get("outcome"),
            error_code=None if result is None else result.get("error_code"),
            errno_name=None if result is None else result.get("errno"),
            contaminated=bool(result and result.get("contaminated")),
            exit_status=exit_status,
            signal=_signal_name(signal_number),
        )
        disposition, reason = classify(end)
        common: dict[str, Any] = {
            "exit_status": exit_status,
            "signal": signal_number,
            "outcome": end.outcome,
            "error_code": end.error_code if result is not None else WORKER_CRASH,
            "error_detail": None if result is None else result.get("error_detail"),
            "contaminated": end.contaminated,
        }
        if disposition in (Disposition.SUCCEEDED, Disposition.SUCCEEDED_WITH_INCIDENT):
            assert result is not None
            art = result["artifact"]
            self.ledger.end_attempt(
                a.attempt_id,
                disposition=disposition.value,
                counted=False,
                job_state=JobState.SUCCEEDED,
                job_fields={
                    "artifact_identity": art["identity"],
                    "artifact_root": art["root"],
                    "artifact_evidence": {"source": "worker-result", **art["evidence"]},
                    "error_code": None,
                    "error_detail": None,
                    "block_reason": None,
                },
                payload={"failure_after_publication": result.get("failure_after_publication")},
                **common,
            )
            return
        if job.cancel_requested:
            # Whatever the worker reported or however it ended: the job is cancelled, unless
            # its artifact was already finalized (cancellation never discards artifacts).
            finding = self._inspect(job)
            if finding.status == FINALIZED:
                self.ledger.end_attempt(
                    a.attempt_id,
                    disposition="reconciled-success",
                    counted=False,
                    job_state=JobState.SUCCEEDED,
                    job_fields={
                        "artifact_identity": finding.identity,
                        "artifact_root": job.spec.work.output_root,
                        "artifact_evidence": {"source": "reconciliation", **finding.evidence},
                    },
                    payload={
                        "cancel": "too late: the artifact was already finalized",
                        "reason": job.cancel_reason,
                    },
                    **common,
                )
                return
            if job.cancel_reason == "timeout":
                # A timeout is a failure, not a user's decision; terminal, never retried with
                # any changed setting (resubmit a new generation, e.g. with more wall time).
                self.ledger.end_attempt(
                    a.attempt_id,
                    disposition="wall-time-exceeded",
                    counted=False,
                    job_state=JobState.FAILED,
                    job_fields={
                        "error_code": WALL_TIME_EXCEEDED,
                        "error_detail": f"wall time {job.spec.resources.wall_time_s} s exceeded"
                        f"; {finding.status}: {finding.detail}",
                    },
                    payload={"inspection": finding.status, "detail": finding.detail},
                    **common,
                )
                return
            self.ledger.end_attempt(
                a.attempt_id,
                disposition=Disposition.CANCELLED.value,
                counted=False,
                job_state=JobState.CANCELLED,
                payload={"inspection": finding.status, "detail": finding.detail},
                **common,
            )
            return
        if disposition is Disposition.CANCELLED:
            # Not requested here (e.g. an external SIGTERM): a crash, retried after inspection.
            disposition = Disposition.RETRY
        if disposition is Disposition.BUSY:
            self._busy(job, a, common)
        elif disposition is Disposition.STORAGE_WAIT:
            self.ledger.end_attempt(
                a.attempt_id,
                disposition=disposition.value,
                counted=False,
                job_state=JobState.QUEUED,
                job_fields={"not_before": 0},
                **common,
            )
            self.ledger.event(
                "admissions-suspended-storage",
                job.job_id,
                a.attempt_id,
                detail=common["error_detail"],
            )
        elif disposition is Disposition.STORAGE_CHECK:
            self.ledger.end_attempt(
                a.attempt_id,
                disposition=disposition.value,
                counted=False,
                job_state=JobState.BLOCKED,
                job_fields={"block_reason": BlockReason.STORAGE_CHECK.value},
                **common,
            )
        elif disposition in (Disposition.RETRY, Disposition.PIN):
            self._after_crash_or_refusal(job, a, disposition, common)
        elif disposition is Disposition.BLOCKED:
            assert reason is not None
            if reason is BlockReason.DEVICE_MISMATCH:
                self.ledger.set_slot_state(a.slot, SLOT_QUARANTINED, common["error_detail"])
            self.ledger.end_attempt(
                a.attempt_id,
                disposition=disposition.value,
                counted=False,
                job_state=JobState.BLOCKED,
                job_fields={
                    "block_reason": reason.value,
                    "error_code": end.error_code,
                    "error_detail": common["error_detail"],
                },
                **common,
            )
        else:  # TERMINAL
            self.ledger.end_attempt(
                a.attempt_id,
                disposition=disposition.value,
                counted=False,
                job_state=JobState.FAILED,
                job_fields={"error_code": end.error_code, "error_detail": common["error_detail"]},
                **common,
            )

    def _busy(self, job: JobRow, a: AttemptRow, common: dict[str, Any]) -> None:
        policy = job.spec.operational.retry
        count = job.busy_count + 1
        delay = policy.busy_delay(count)
        waited = job.busy_waited + delay
        if waited > policy.busy_max_wait_s:
            self.ledger.end_attempt(
                a.attempt_id,
                disposition=Disposition.BUSY.value,
                counted=False,
                job_state=JobState.BLOCKED,
                job_fields={
                    "block_reason": BlockReason.BUSY_TIMEOUT.value,
                    "busy_count": count,
                    "error_code": common["error_code"],
                },
                **common,
            )
            return
        self.ledger.end_attempt(
            a.attempt_id,
            disposition=Disposition.BUSY.value,
            counted=False,
            job_state=JobState.QUEUED,
            job_fields={
                "busy_count": count,
                "busy_waited": waited,
                "not_before": self._clock() + delay,
            },
            payload={"backoff_s": delay},
            **common,
        )

    def _inspect(self, job: JobRow) -> ArtifactFinding:
        attempts = self.ledger.attempts(job.job_id)
        return inspect_job_artifact(
            job.spec,
            reported_identity=job.artifact_identity,
            attempt_ids=[x.attempt_id for x in attempts],
            authorized=self.config.authorized,
            definitions_root=self.config.definitions_root,
            recompute_plan=self.config.recompute_plan,
            attempt_dirs=[Path(x.attempt_dir) for x in reversed(attempts)],
        )

    def _after_crash_or_refusal(
        self, job: JobRow, a: AttemptRow, disposition: Disposition, common: dict[str, Any]
    ) -> None:
        """Reconcile from the artifacts, then decide (spec §3.5, §6)."""
        finding = self._inspect(job)
        counted = disposition is Disposition.RETRY
        payload = {"inspection": finding.status, "detail": finding.detail}
        if finding.status == FINALIZED:
            self.ledger.end_attempt(
                a.attempt_id,
                disposition="reconciled-success",
                counted=False,
                job_state=JobState.SUCCEEDED,
                job_fields={
                    "artifact_identity": finding.identity,
                    "artifact_root": job.spec.work.output_root,
                    "artifact_evidence": {"source": "reconciliation", **finding.evidence},
                    "block_reason": None,
                },
                payload=payload,
                **common,
            )
            return
        blocked: BlockReason | None = None
        if finding.status == CORRUPT:
            blocked = BlockReason.CORRUPT_ARTIFACT
        elif finding.status == UNAUTHORIZED:
            blocked = BlockReason.AUTHORIZATION
        elif finding.status not in (PARTIAL, ABSENT):
            blocked = BlockReason.OPERATOR
        elif finding.status == PARTIAL:
            pin = self.ledger.pin(job.job_id)
            if finding.writer_device is None:
                blocked = BlockReason.CROSS_DEVICE  # the writer device is unknown or mixed
            elif pin is not None and not same_physical_device(pin, finding.writer_device):
                blocked = BlockReason.CROSS_DEVICE
            elif pin is not None and disposition is Disposition.PIN:
                blocked = BlockReason.CROSS_DEVICE  # refused although already pinned
            else:
                self.ledger.set_pin(job.job_id, finding.writer_device, "provenance")
        elif disposition is Disposition.PIN:
            blocked = BlockReason.CROSS_DEVICE  # refused, yet nothing partial is found
        if blocked is not None:
            self.ledger.end_attempt(
                a.attempt_id,
                disposition=disposition.value,
                counted=False,
                job_state=JobState.BLOCKED,
                job_fields={
                    "block_reason": blocked.value,
                    "error_code": common["error_code"],
                    "error_detail": finding.detail,
                },
                payload=payload,
                **common,
            )
            return
        policy = job.spec.operational.retry
        if counted and job.retries >= policy.max_crash_retries:
            self.ledger.end_attempt(
                a.attempt_id,
                disposition=disposition.value,
                counted=True,
                job_state=JobState.FAILED,
                job_fields={
                    "error_code": common["error_code"],
                    "error_detail": "retries exhausted after reconciliation",
                },
                payload=payload,
                **common,
            )
            return
        retries = job.retries + (1 if counted else 0)
        delay = policy.retry_delay(retries) if counted else 0.0
        self.ledger.end_attempt(
            a.attempt_id,
            disposition=disposition.value,
            counted=counted,
            job_state=JobState.RETRY_WAIT,
            job_fields={"retries": retries, "not_before": self._clock() + delay},
            payload={**payload, "backoff_s": delay},
            **common,
        )

    # ------------------------------------------------------------------ wall time (O-C2)

    def _deadlines(self) -> None:
        """An attempt past its persisted deadline enters the ordinary cancellation lifecycle
        (SIGTERM, then SIGKILL after the grace period, verified ownership only). Resources are
        released only when its termination is confirmed, as for any attempt."""
        now = self._clock()
        for a in self.ledger.attempts(states=(AttemptState.RUNNING,)):
            if a.deadline is not None and now > a.deadline:
                self.ledger.request_timeout(a.job_id, a.attempt_id, a.deadline)

    # ------------------------------------------------------------------ cancellation

    def _cancellations(self) -> None:
        grace = self.config.cancel_grace_s
        now = self._clock()
        for job in self.ledger.jobs((JobState.CANCELLING,)):
            for a in self.ledger.attempts(job.job_id, (AttemptState.RUNNING, AttemptState.CLAIMED)):
                c = self._cancels.setdefault(a.attempt_id, _Cancel())
                if c.sent_term is None:
                    if self._signal(a, signal.SIGTERM, group=False):
                        c.sent_term = now
                        self.ledger.event("sigterm-sent", job.job_id, a.attempt_id)
                elif c.sent_kill is None and now - c.sent_term >= grace:
                    if self._signal(a, signal.SIGKILL, group=True):
                        c.sent_kill = now
                        self.ledger.event("sigkill-sent", job.job_id, a.attempt_id, grace_s=grace)

    def _signal(self, a: AttemptRow, sig: int, *, group: bool) -> bool:
        proc = self._procs.get(a.attempt_id)
        if proc is not None:
            if proc.poll() is not None:
                return False
            if group:
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    return False
            else:
                proc.send_signal(sig)
            return True
        if attempt_terminated(self.run_root, a.attempt_id):
            return False  # nothing to signal; the attempt is finished by `_poll_attempts`
        if a.pid is None or a.start_token is None:
            self._note_once(
                a.attempt_id,
                "ownership-unknown",
                job_id=a.job_id,
                attempt_id=a.attempt_id,
                reason="no recorded identity",
            )
            return False
        try:
            if signal_verified(a.pid, a.start_token, sig, group=group):
                return True
        except DomainError as exc:
            self._note_once(
                a.attempt_id,
                "ownership-unknown",
                job_id=a.job_id,
                attempt_id=a.attempt_id,
                reason=str(exc),
            )
            return False
        self._note_once(
            a.attempt_id,
            "ownership-unknown",
            job_id=a.job_id,
            attempt_id=a.attempt_id,
            reason="the process is not the recorded worker (pid reuse?)",
        )
        return False

    # ------------------------------------------------------------------ timers and rechecks

    def _timers(self) -> None:
        now = self._clock()
        for job in self.ledger.jobs((JobState.RETRY_WAIT,)):
            if job.not_before <= now:
                self.ledger.transition(
                    job.job_id, JobState.RETRY_WAIT, JobState.QUEUED, event="retry-due"
                )

    def _blocked_rechecks(self) -> None:
        for job in self.ledger.jobs((JobState.BLOCKED,)):
            if job.block_reason is BlockReason.AUTHORIZATION and job.spec.authorization:
                if self.config.authorized(job.spec.authorization):
                    self.ledger.transition(
                        job.job_id,
                        JobState.BLOCKED,
                        JobState.QUEUED,
                        event="authorization-restored",
                        block_reason=None,
                    )
            elif job.block_reason is BlockReason.STORAGE_CHECK:
                self._storage_check(job)

    def _storage_check(self, job: JobRow) -> None:
        """SIGBUS: retry only once capacity is back and the artifact inspects clean."""
        cap = capacity(Path(job.spec.work.output_root))
        floor = self.config.reserve.floor(cap.total_bytes)
        if cap.free_bytes < floor:
            self._note_once(job.job_id, "storage-check-pending", free=cap.free_bytes, floor=floor)
            return
        finding = self._inspect(job)
        if finding.status == FINALIZED:
            self.ledger.transition(
                job.job_id,
                JobState.BLOCKED,
                JobState.RETRY_WAIT,
                event="storage-check-passed",
                payload={"inspection": finding.status},
                block_reason=None,
                not_before=0,
            )
            return  # dispatched again; the worker reuses the finalized store
        if finding.status in (PARTIAL, ABSENT):
            if finding.status == PARTIAL:
                if finding.writer_device is None:
                    self.ledger.update_job(job.job_id, block_reason=BlockReason.CROSS_DEVICE)
                    return
                self.ledger.set_pin(job.job_id, finding.writer_device, "provenance")
            policy = job.spec.operational.retry
            if job.retries >= policy.max_crash_retries:
                self.ledger.transition(
                    job.job_id,
                    JobState.BLOCKED,
                    JobState.FAILED,
                    event="storage-check-passed",
                    error_code=WORKER_CRASH,
                    error_detail="retries exhausted (SIGBUS)",
                )
                return
            self.ledger.transition(
                job.job_id,
                JobState.BLOCKED,
                JobState.RETRY_WAIT,
                event="storage-check-passed",
                payload={"inspection": finding.status},
                block_reason=None,
                retries=job.retries + 1,
                not_before=self._clock() + policy.retry_delay(job.retries + 1),
            )
            return
        self.ledger.update_job(
            job.job_id, block_reason=BlockReason.CORRUPT_ARTIFACT, error_detail=finding.detail
        )

    # ------------------------------------------------------------------ dependencies

    def _dependencies(self) -> None:
        for job in self.ledger.jobs((JobState.WAITING,)):
            prereqs = [self.ledger.job(r) for r in self.ledger.prerequisites(job.job_id)]
            failed = [p.job_id for p in prereqs if p.state in (JobState.FAILED, JobState.CANCELLED)]
            if failed:
                self.ledger.transition(
                    job.job_id,
                    JobState.WAITING,
                    JobState.BLOCKED,
                    event="dependency-failed",
                    payload={"prerequisites": failed},
                    block_reason=BlockReason.DEPENDENCY.value,
                    error_detail=f"prerequisites failed or were cancelled: {failed}",
                )
                continue
            if not all(p.state is JobState.SUCCEEDED for p in prereqs):
                continue
            problem = self._verify_prerequisites(job.spec, prereqs)
            if problem is not None:
                self.ledger.transition(
                    job.job_id,
                    JobState.WAITING,
                    JobState.BLOCKED,
                    event="dependency-invalid",
                    payload={"detail": problem},
                    block_reason=BlockReason.DEPENDENCY.value,
                    error_detail=problem,
                )
                continue
            self.ledger.transition(
                job.job_id,
                JobState.WAITING,
                JobState.QUEUED,
                event="dependencies-satisfied",
                payload={"prerequisites": [p.job_id for p in prereqs]},
            )

    def _verify_prerequisites(self, spec: JobSpec, prereqs: list[JobRow]) -> str | None:
        """Every required store is finalized, verified (re-hashed), v2 and enforced, and lies
        under one of the MIL job's store roots."""
        assert isinstance(spec.work, MILWork)
        roots = {str(Path(r).resolve()) for r in spec.work.store_roots}
        for p in prereqs:
            if p.spec.kind is not JobKind.EXTRACTION or p.artifact_identity is None:
                return f"{p.job_id} is not a finished extraction job"
            work = p.spec.work
            assert isinstance(work, ExtractionWork)
            if str(Path(work.output_root).resolve()) not in roots:
                return f"{p.job_id} wrote its store outside the MIL job's store roots"
            try:
                store = NumpyEmbeddingStoreProvider(Path(work.output_root)).open_existing(
                    p.artifact_identity
                )
                try:
                    body = store.finalized_manifest()
                finally:
                    store.close()
            except DomainError as exc:
                return f"{p.job_id}: {exc.code}: {exc}"
            profile = body.get("execution_profile") or {}
            if profile.get("schema_version") != "pathology-ai.execution-profile/2":
                return f"{p.job_id}: the store's profile is not enforced"
        return None

    # ------------------------------------------------------------------ dispatch

    def _occupied(self) -> set[str]:
        return {
            a.slot
            for a in self.ledger.attempts(states=(AttemptState.CLAIMED, AttemptState.RUNNING))
        }

    def _dispatch(self) -> None:
        now = self._clock()
        occupied = self._occupied()
        quarantined = self._quarantined()
        for job in self.ledger.jobs((JobState.QUEUED,)):
            if job.not_before > now:
                continue
            spec = job.spec
            if spec.compute.device_kind is DeviceClass.CUDA:
                if not (spec.authorization and self.config.authorized(spec.authorization)):
                    self.ledger.transition(
                        job.job_id,
                        JobState.QUEUED,
                        JobState.BLOCKED,
                        event="authorization-missing",
                        block_reason=BlockReason.AUTHORIZATION.value,
                        error_detail=f"authorization {spec.authorization!r} does not resolve",
                    )
                    continue
            pin = self.ledger.pin(job.job_id)
            candidates = [s for s in self.config.slots if s.satisfies(spec.compute, pin)]
            if pin is not None and not [s for s in candidates if s.slot_id not in quarantined]:
                self.ledger.transition(
                    job.job_id,
                    JobState.QUEUED,
                    JobState.BLOCKED,
                    event="pinned-device-missing",
                    block_reason=BlockReason.PINNED_DEVICE_UNAVAILABLE.value,
                    error_detail=f"pinned to {pin}, which this supervisor does not manage",
                )
                continue
            free = [s for s in candidates if s.slot_id not in occupied | quarantined]
            if not free:
                if not candidates:
                    self._note_once(
                        job.job_id,
                        "no-matching-slot",
                        device=spec.compute.device_kind.value,
                        model=spec.compute.accelerator_model,
                    )
                continue
            if not self._storage_admits(job):
                continue
            for slot in free:
                if self._launch(job, slot):
                    occupied.add(slot.slot_id)
                    break

    def _storage_admits(self, job: JobRow) -> bool:
        root = Path(job.spec.work.output_root)
        cap = capacity(root)
        if not self._pools.acquire(cap.filesystem):
            self._note_once(
                job.job_id,
                "storage-pool-owned-elsewhere",
                filesystem=cap.filesystem,
                owner=self._pools.owner(cap.filesystem),
            )
            return False
        estimate = max(0, job.spec.resources.disk_bytes - job.materialized_bytes)
        ok = admissible(
            cap.free_bytes,
            cap.total_bytes,
            self.config.reserve,
            self.ledger.reservations(cap.filesystem),
            estimate,
        )
        if not ok:
            self._note_once(
                job.job_id, "admission-deferred-storage", free=cap.free_bytes, estimate=estimate
            )
        return ok

    def worker_environment(self, slot: Slot, attempt_id: str) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in _NUMERICS_ENV_REMOVED}
        env.update(self.config.extra_env)
        env["CUDA_VISIBLE_DEVICES"] = (slot.uuid or "") if slot.kind is DeviceClass.CUDA else ""
        env["CUBLAS_WORKSPACE_CONFIG"] = self.config.cublas_workspace
        env["NVIDIA_TF32_OVERRIDE"] = "0"
        for name in THREAD_VARIABLES:
            env[name] = str(self.config.threads)
        env["PATHOLOGY_AI_WORKER_ID"] = attempt_id
        env["PYTHONHASHSEED"] = "0"
        return env

    def _launch(self, job: JobRow, slot: Slot) -> bool:
        try:
            device_lock = self.config.device_locks.acquire(slot)
        except DeviceSlotBusyError:
            self._note_once(slot.slot_id, "device-busy-elsewhere", slot=slot.slot_id)
            return False
        self._noted.discard((slot.slot_id, "device-busy-elsewhere"))
        attempt_id = f"{job.job_id[8:20]}-{secrets.token_hex(4)}"
        directory = attempt_directory(self.run_root, attempt_id)
        cap = capacity(Path(job.spec.work.output_root))
        try:
            self.ledger.claim(
                job.job_id,
                attempt_id=attempt_id,
                slot=slot.slot_id,
                physical_device=slot.physical_device,
                device=slot.device,
                host=self.config.hostname,
                attempt_dir=str(directory),
                lease_expiry=self._clock() + self.config.lease_s,
                filesystem=cap.filesystem,
                reserve_bytes=max(0, job.spec.resources.disk_bytes - job.materialized_bytes),
            )
        except LedgerConflictError:
            device_lock.release()
            return False
        alive = attempt_lock(self.run_root, attempt_id)
        writers: SharedFileLock | None = None
        try:
            alive.acquire()
            writers = self._pools.writer(cap.filesystem)
            write_assignment(
                directory,
                {
                    "attempt_id": attempt_id,
                    "job": job.spec.document(),
                    "slot": {
                        "slot_id": slot.slot_id,
                        "kind": slot.kind.value,
                        "physical_device": slot.physical_device,
                        "model": slot.model,
                        "uuid": slot.uuid,
                    },
                    "reserve_floor_bytes": self.config.reserve.floor(cap.total_bytes),
                    "locks": [
                        {"role": "attempt", "fd": alive.descriptor(), "path": str(alive.path)},
                        {
                            "role": "device",
                            "fd": device_lock.descriptor(),
                            "path": str(device_lock.path),
                        },
                        {
                            "role": "storage-pool",
                            "fd": writers.descriptor(),
                            "path": str(writers.path),
                        },
                    ],
                },
            )
            proc = launch(
                [*self.config.launcher, str(directory)],
                env=self.worker_environment(slot, attempt_id),
                cwd=self.config.worker_cwd or self.run_root,
                log_path=directory / LOG,
                handoff=(alive, device_lock, writers),
            )
        except (OSError, DomainError) as exc:
            if writers is not None:
                writers.release()
            if alive.held:
                alive.release()
            if device_lock.held:
                device_lock.release()
            self.ledger.abandon_attempt(
                attempt_id,
                job_state=JobState.BLOCKED,
                reason="launch-failed",
                job_fields={
                    "block_reason": BlockReason.OPERATOR.value,
                    "error_detail": f"worker launch failed: {exc}",
                },
            )
            return False
        self._procs[attempt_id] = proc
        try:
            token = start_token(proc.pid)
        except DomainError:
            token = None
        wall = job.spec.resources.wall_time_s
        self.ledger.started(
            attempt_id,
            pid=proc.pid,
            start_token=token,
            lease_expiry=self._clock() + self.config.lease_s,
            deadline=None if wall is None else self._clock() + wall,
        )
        return True


def _signal_name(number: int | None) -> str | None:
    if number is None:
        return None
    try:
        return signal.Signals(number).name
    except ValueError:
        return f"SIG{number}"
