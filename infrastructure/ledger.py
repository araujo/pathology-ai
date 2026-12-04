"""The persistent job ledger (SPEC-009 Unit 004): SQLite in WAL mode, one file per run root.

**Single writer (Q-O3).** Only the process holding the ledger ownership lock
(`<run>/.locks/ledger.lock`, Unit 001 `ExclusiveFileLock`) writes. That is the supervisor, or an
administrative command (`submit`, `cancel`, `reconcile`) while no supervisor runs. Workers never
open the ledger: they report through their attempt directory, which the owner ingests. Readers
(`status`, `inspect`, `report`) open the database read-only at any time.

**Transactions.** Every state change is one `BEGIN IMMEDIATE` transaction that checks the expected
current state (compare-and-set) and appends its event. A lost race raises `LedgerConflictError`
and writes nothing. The compare-and-set holds even between several writers (defence in depth;
exercised by test O2), although ownership admits only one.

**Durability.** `journal_mode=WAL`, `synchronous=FULL`. Attempts and events are never deleted.
Retry counters, BUSY waits and backoff deadlines are columns, so they survive restarts.
Local POSIX filesystems only (`filesystems.require_local`).
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from domain.errors import (
    LedgerBusyError,
    LedgerConflictError,
    LedgerError,
    NotFoundError,
)
from domain.hashing import canonical_json, digest
from domain.orchestration import (
    AttemptState,
    BlockReason,
    JobSpec,
    JobState,
    Reservation,
    SlideBatch,
    job_from_document,
    require_transition,
)
from infrastructure.filesystems import require_local
from infrastructure.locking import ExclusiveFileLock, lock_path

# /2 (2026-12-03, review O-C2): per-attempt wall-time deadlines and the cancellation reason.
LEDGER_SCHEMA = "pathology-ai.ledger/2"
LEDGER_FILE = "ledger.sqlite"
OWNER_LOCK = "ledger"

_DDL = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE jobs (
  job_id TEXT PRIMARY KEY,
  kind TEXT NOT NULL,
  spec TEXT NOT NULL,
  spec_digest TEXT NOT NULL,
  state TEXT NOT NULL,
  priority INTEGER NOT NULL,
  created REAL NOT NULL,
  updated REAL NOT NULL,
  retries INTEGER NOT NULL DEFAULT 0,
  busy_count INTEGER NOT NULL DEFAULT 0,
  busy_waited REAL NOT NULL DEFAULT 0,
  not_before REAL NOT NULL DEFAULT 0,
  artifact_identity TEXT,
  artifact_root TEXT,
  artifact_evidence TEXT,
  error_code TEXT,
  error_detail TEXT,
  block_reason TEXT,
  cancel_requested INTEGER NOT NULL DEFAULT 0,
  cancel_reason TEXT,
  materialized_bytes INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX jobs_state ON jobs (state, priority, created);
CREATE TABLE attempts (
  attempt_id TEXT PRIMARY KEY,
  job_id TEXT NOT NULL REFERENCES jobs (job_id),
  number INTEGER NOT NULL,
  slot TEXT NOT NULL,
  physical_device TEXT NOT NULL,
  device TEXT NOT NULL,
  host TEXT NOT NULL,
  attempt_dir TEXT NOT NULL,
  state TEXT NOT NULL,
  pid INTEGER,
  start_token TEXT,
  lease_expiry REAL NOT NULL,
  deadline REAL,
  created REAL NOT NULL,
  started REAL,
  ended REAL,
  exit_status INTEGER,
  signal INTEGER,
  outcome TEXT,
  error_code TEXT,
  error_detail TEXT,
  disposition TEXT,
  counted INTEGER NOT NULL DEFAULT 0,
  contaminated INTEGER NOT NULL DEFAULT 0,
  progress TEXT NOT NULL DEFAULT '{}',
  progress_lines INTEGER NOT NULL DEFAULT 0,
  UNIQUE (job_id, number)
);
CREATE INDEX attempts_state ON attempts (state);
CREATE TABLE workers (
  worker_id TEXT PRIMARY KEY,
  attempt_id TEXT NOT NULL REFERENCES attempts (attempt_id),
  slot TEXT NOT NULL,
  pid INTEGER,
  state TEXT NOT NULL,
  heartbeat REAL,
  updated REAL NOT NULL
);
CREATE TABLE reservations (
  attempt_id TEXT PRIMARY KEY REFERENCES attempts (attempt_id),
  job_id TEXT NOT NULL,
  filesystem TEXT NOT NULL,
  reserved_bytes INTEGER NOT NULL,
  materialized_bytes INTEGER NOT NULL DEFAULT 0,
  created REAL NOT NULL,
  released REAL
);
CREATE TABLE pins (
  job_id TEXT PRIMARY KEY REFERENCES jobs (job_id),
  physical_device TEXT NOT NULL,
  source TEXT NOT NULL,
  created REAL NOT NULL
);
CREATE TABLE dependencies (
  job_id TEXT NOT NULL REFERENCES jobs (job_id),
  requires TEXT NOT NULL,
  PRIMARY KEY (job_id, requires)
);
CREATE TABLE batches (
  batch_digest TEXT PRIMARY KEY,
  document TEXT NOT NULL,
  created REAL NOT NULL
);
CREATE TABLE batch_jobs (
  batch_digest TEXT NOT NULL REFERENCES batches (batch_digest),
  job_id TEXT NOT NULL REFERENCES jobs (job_id),
  PRIMARY KEY (batch_digest, job_id)
);
CREATE TABLE slots (
  slot TEXT PRIMARY KEY,
  kind TEXT NOT NULL,
  physical_device TEXT NOT NULL,
  model TEXT,
  state TEXT NOT NULL,
  detail TEXT,
  updated REAL NOT NULL
);
CREATE TABLE events (
  seq INTEGER PRIMARY KEY AUTOINCREMENT,
  time REAL NOT NULL,
  job_id TEXT,
  attempt_id TEXT,
  kind TEXT NOT NULL,
  payload TEXT NOT NULL
);
CREATE INDEX events_job ON events (job_id, seq);
"""

SLOT_AVAILABLE = "available"
SLOT_QUARANTINED = "quarantined"


@dataclass(frozen=True, slots=True)
class JobRow:
    job_id: str
    spec: JobSpec
    state: JobState
    priority: int
    created: float
    updated: float
    retries: int
    busy_count: int
    busy_waited: float
    not_before: float
    artifact_identity: str | None
    artifact_root: str | None
    artifact_evidence: dict[str, Any] | None
    error_code: str | None
    error_detail: str | None
    block_reason: BlockReason | None
    cancel_requested: bool
    cancel_reason: str | None  # "user" | "timeout"
    materialized_bytes: int


@dataclass(frozen=True, slots=True)
class AttemptRow:
    attempt_id: str
    job_id: str
    number: int
    slot: str
    physical_device: str
    device: str
    host: str
    attempt_dir: str
    state: AttemptState
    pid: int | None
    start_token: str | None
    lease_expiry: float
    deadline: float | None  # wall-time limit of this attempt (persisted; O-C2)
    created: float
    started: float | None
    ended: float | None
    exit_status: int | None
    signal: int | None
    outcome: str | None
    error_code: str | None
    error_detail: str | None
    disposition: str | None
    counted: bool
    contaminated: bool
    progress: dict[str, Any]
    progress_lines: int


@dataclass(frozen=True, slots=True)
class EventRow:
    seq: int
    time: float
    job_id: str | None
    attempt_id: str | None
    kind: str
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class SlotRow:
    slot: str
    kind: str
    physical_device: str
    model: str | None
    state: str
    detail: str | None
    updated: float


def _job(r: sqlite3.Row) -> JobRow:
    return JobRow(
        job_id=r["job_id"],
        spec=job_from_document(json.loads(r["spec"])),
        state=JobState(r["state"]),
        priority=r["priority"],
        created=r["created"],
        updated=r["updated"],
        retries=r["retries"],
        busy_count=r["busy_count"],
        busy_waited=r["busy_waited"],
        not_before=r["not_before"],
        artifact_identity=r["artifact_identity"],
        artifact_root=r["artifact_root"],
        artifact_evidence=json.loads(r["artifact_evidence"]) if r["artifact_evidence"] else None,
        error_code=r["error_code"],
        error_detail=r["error_detail"],
        block_reason=BlockReason(r["block_reason"]) if r["block_reason"] else None,
        cancel_requested=bool(r["cancel_requested"]),
        cancel_reason=r["cancel_reason"],
        materialized_bytes=r["materialized_bytes"],
    )


def _attempt(r: sqlite3.Row) -> AttemptRow:
    return AttemptRow(
        attempt_id=r["attempt_id"],
        job_id=r["job_id"],
        number=r["number"],
        slot=r["slot"],
        physical_device=r["physical_device"],
        device=r["device"],
        host=r["host"],
        attempt_dir=r["attempt_dir"],
        state=AttemptState(r["state"]),
        pid=r["pid"],
        start_token=r["start_token"],
        lease_expiry=r["lease_expiry"],
        deadline=r["deadline"],
        created=r["created"],
        started=r["started"],
        ended=r["ended"],
        exit_status=r["exit_status"],
        signal=r["signal"],
        outcome=r["outcome"],
        error_code=r["error_code"],
        error_detail=r["error_detail"],
        disposition=r["disposition"],
        counted=bool(r["counted"]),
        contaminated=bool(r["contaminated"]),
        progress=json.loads(r["progress"]),
        progress_lines=r["progress_lines"],
    )


def _connect(path: Path, *, readonly: bool) -> sqlite3.Connection:
    if readonly:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True, isolation_level=None, timeout=30)
    else:
        conn = sqlite3.connect(path, isolation_level=None, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.execute("PRAGMA foreign_keys = ON")
    if not readonly:
        mode = conn.execute("PRAGMA journal_mode = WAL").fetchone()[0]
        if str(mode).lower() != "wal":
            conn.close()
            raise LedgerError(f"the ledger cannot use WAL journaling (got {mode!r})")
        conn.execute("PRAGMA synchronous = FULL")
    return conn


class LedgerReader:
    """Read-only queries. Safe while a supervisor writes (WAL readers see committed state)."""

    def __init__(self, conn: sqlite3.Connection, path: Path) -> None:
        self._conn = conn
        self.path = path
        schema = self._meta("schema")
        if schema != LEDGER_SCHEMA:
            raise LedgerError(f"unknown ledger schema {schema!r} (expected {LEDGER_SCHEMA})")

    def close(self) -> None:
        self._conn.close()

    def _meta(self, key: str) -> str | None:
        try:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        except sqlite3.DatabaseError as exc:
            raise LedgerError(f"the ledger cannot be read: {exc}") from None
        return None if row is None else str(row[0])

    def meta(self, key: str) -> str | None:
        return self._meta(key)

    def job(self, job_id: str) -> JobRow:
        row = self._conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"no job {job_id} in this ledger")
        return _job(row)

    def jobs(self, states: Iterable[JobState] | None = None) -> list[JobRow]:
        if states is None:
            rows = self._conn.execute("SELECT * FROM jobs ORDER BY created, job_id").fetchall()
        else:
            s = [x.value for x in states]
            marks = ",".join("?" * len(s))
            rows = self._conn.execute(
                f"SELECT * FROM jobs WHERE state IN ({marks}) "
                "ORDER BY priority DESC, created, job_id",
                s,
            ).fetchall()
        return [_job(r) for r in rows]

    def attempt(self, attempt_id: str) -> AttemptRow:
        row = self._conn.execute(
            "SELECT * FROM attempts WHERE attempt_id = ?", (attempt_id,)
        ).fetchone()
        if row is None:
            raise NotFoundError(f"no attempt {attempt_id}")
        return _attempt(row)

    def attempts(
        self, job_id: str | None = None, states: Iterable[AttemptState] | None = None
    ) -> list[AttemptRow]:
        sql, args = "SELECT * FROM attempts WHERE 1 = 1", []
        if job_id is not None:
            sql += " AND job_id = ?"
            args.append(job_id)
        if states is not None:
            s = [x.value for x in states]
            sql += f" AND state IN ({','.join('?' * len(s))})"
            args.extend(s)
        rows = self._conn.execute(sql + " ORDER BY created, number", args).fetchall()
        return [_attempt(r) for r in rows]

    def reservations(self, filesystem: str | None = None) -> list[Reservation]:
        sql = "SELECT * FROM reservations WHERE released IS NULL"
        args: list[Any] = []
        if filesystem is not None:
            sql += " AND filesystem = ?"
            args.append(filesystem)
        return [
            Reservation(r["job_id"], r["filesystem"], r["reserved_bytes"], r["materialized_bytes"])
            for r in self._conn.execute(sql, args).fetchall()
        ]

    def pin(self, job_id: str) -> str | None:
        row = self._conn.execute(
            "SELECT physical_device FROM pins WHERE job_id = ?", (job_id,)
        ).fetchone()
        return None if row is None else str(row[0])

    def prerequisites(self, job_id: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT requires FROM dependencies WHERE job_id = ? ORDER BY requires", (job_id,)
        ).fetchall()
        return [str(r[0]) for r in rows]

    def batch_jobs(self, batch_digest: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT job_id FROM batch_jobs WHERE batch_digest = ? ORDER BY job_id",
            (batch_digest,),
        ).fetchall()
        return [str(r[0]) for r in rows]

    def batches(self) -> list[tuple[str, int]]:
        rows = self._conn.execute(
            "SELECT b.batch_digest, COUNT(j.job_id) FROM batches b "
            "LEFT JOIN batch_jobs j ON j.batch_digest = b.batch_digest "
            "GROUP BY b.batch_digest ORDER BY b.created"
        ).fetchall()
        return [(str(r[0]), int(r[1])) for r in rows]

    def slots(self) -> list[SlotRow]:
        return [
            SlotRow(
                r["slot"],
                r["kind"],
                r["physical_device"],
                r["model"],
                r["state"],
                r["detail"],
                r["updated"],
            )
            for r in self._conn.execute("SELECT * FROM slots ORDER BY slot").fetchall()
        ]

    def events(self, job_id: str | None = None, after: int = 0) -> list[EventRow]:
        sql = "SELECT * FROM events WHERE seq > ?"
        args: list[Any] = [after]
        if job_id is not None:
            sql += " AND job_id = ?"
            args.append(job_id)
        return [
            EventRow(
                r["seq"],
                r["time"],
                r["job_id"],
                r["attempt_id"],
                r["kind"],
                json.loads(r["payload"]),
            )
            for r in self._conn.execute(sql + " ORDER BY seq", args).fetchall()
        ]

    def workers(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self._conn.execute("SELECT * FROM workers ORDER BY updated")]


class JobLedger(LedgerReader):
    """The writable ledger. Construct through `open_owner` (holds the ownership lock)."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        path: Path,
        *,
        owner: ExclusiveFileLock | None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._owner = owner
        self._clock = clock
        self._closers: list[Callable[[], None]] = []
        super().__init__(conn, path)

    # ------------------------------------------------------------------ lifecycle

    @classmethod
    def open_owner(cls, run_root: Path, *, clock: Callable[[], float] = time.time) -> JobLedger:
        """Acquire ledger ownership (fail fast: `LedgerBusyError`), then open or create it."""
        run_root = Path(run_root)
        run_root.mkdir(parents=True, exist_ok=True)
        require_local(run_root, "the run root")
        owner = ExclusiveFileLock(
            lock_path(run_root, OWNER_LOCK), what="the job ledger", busy=LedgerBusyError
        )
        owner.acquire()
        try:
            return cls._open(run_root / LEDGER_FILE, owner=owner, clock=clock)
        except BaseException:
            owner.release()
            raise

    @classmethod
    def _open(
        cls,
        path: Path,
        *,
        owner: ExclusiveFileLock | None,
        clock: Callable[[], float] = time.time,
    ) -> JobLedger:
        conn = _connect(path, readonly=False)
        try:
            conn.execute("BEGIN IMMEDIATE")
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meta'"
            ).fetchone()
            if not exists:
                for statement in _DDL.split(";"):
                    if statement.strip():
                        conn.execute(statement)
                conn.execute("INSERT INTO meta VALUES ('schema', ?)", (LEDGER_SCHEMA,))
                conn.execute("INSERT INTO meta VALUES ('created', ?)", (repr(clock()),))
                # Names this ledger to storage-pool authorities (O-C5); never reused.
                conn.execute("INSERT INTO meta VALUES ('ledger_id', ?)", (uuid.uuid4().hex,))
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            conn.close()
            raise
        return cls(conn, path, owner=owner, clock=clock)

    @property
    def owner(self) -> ExclusiveFileLock | None:
        return self._owner

    @property
    def ledger_id(self) -> str:
        value = self.meta("ledger_id")
        if value is None:
            raise LedgerError("the ledger has no ledger_id")
        return value

    def on_close(self, callback: Callable[[], None]) -> None:
        """Run `callback` when the owner closes the ledger (before ownership is released)."""
        self._closers.append(callback)

    def close(self) -> None:
        try:
            for callback in self._closers:
                callback()
            super().close()
        finally:
            if self._owner is not None:
                self._owner.release()

    def __enter__(self) -> JobLedger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        if self._owner is not None:
            self._owner.require_owner()
        conn = self._conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")

    def _event(
        self,
        conn: sqlite3.Connection,
        name: str,
        job_id: str | None,
        attempt_id: str | None = None,
        **payload: Any,
    ) -> None:
        conn.execute(
            "INSERT INTO events (time, job_id, attempt_id, kind, payload) VALUES (?, ?, ?, ?, ?)",
            (self._clock(), job_id, attempt_id, name, canonical_json(payload)),
        )

    def event(
        self, name: str, job_id: str | None = None, attempt_id: str | None = None, **payload: Any
    ) -> None:
        with self._write() as c:
            self._event(c, name, job_id, attempt_id, **payload)

    def set_meta(self, key: str, value: str) -> None:
        with self._write() as c:
            c.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (key, value))

    # ------------------------------------------------------------------ submission

    def record_batch(self, batch: SlideBatch, job_ids: Sequence[str]) -> None:
        doc = canonical_json(
            {
                "schema_version": batch.schema_version,
                "digest": batch.digest,
                "entries": [
                    {"image_id": e.image_id, "sha256": e.sha256, "scene": e.scene}
                    for e in batch.entries
                ],
            }
        )
        with self._write() as c:
            c.execute(
                "INSERT OR IGNORE INTO batches VALUES (?, ?, ?)", (batch.digest, doc, self._clock())
            )
            c.executemany(
                "INSERT OR IGNORE INTO batch_jobs VALUES (?, ?)",
                [(batch.digest, j) for j in job_ids],
            )
            self._event(c, "batch-recorded", None, batch=batch.digest, jobs=len(job_ids))

    def submit(self, spec: JobSpec) -> tuple[str, bool]:
        """(job id, created). Idempotent: an identical specification returns the existing job."""
        job_id = spec.job_id
        identity = digest(spec.identity_document())
        now = self._clock()
        with self._write() as c:
            row = c.execute(
                "SELECT spec_digest, state FROM jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
            if row is not None:
                if row["spec_digest"] != identity:
                    raise LedgerError(f"job {job_id} exists with another identity document")
                self._event(c, "duplicate-submission", job_id, state=row["state"])
                return job_id, False
            for r in spec.requires:
                if c.execute("SELECT 1 FROM jobs WHERE job_id = ?", (r,)).fetchone() is None:
                    raise NotFoundError(f"prerequisite {r} is not a job in this ledger")
            state = JobState.WAITING if spec.requires else JobState.QUEUED
            c.execute(
                "INSERT INTO jobs (job_id, kind, spec, spec_digest, state, priority, created, "
                "updated) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    job_id,
                    spec.kind.value,
                    canonical_json(spec.document()),
                    identity,
                    state.value,
                    spec.operational.priority,
                    now,
                    now,
                ),
            )
            c.executemany(
                "INSERT INTO dependencies VALUES (?, ?)", [(job_id, r) for r in spec.requires]
            )
            self._event(c, "submitted", job_id, state=state.value, job_kind=spec.kind.value)
        return job_id, True

    # ------------------------------------------------------------------ transitions

    def transition(
        self,
        job_id: str,
        expected: JobState | Iterable[JobState],
        new: JobState,
        *,
        event: str | None = None,
        payload: dict[str, Any] | None = None,
        **fields: Any,
    ) -> JobRow:
        """Compare-and-set: `expected` → `new`, with column updates, in one transaction."""
        allowed = {expected} if isinstance(expected, JobState) else set(expected)
        with self._write() as c:
            self._transition(c, job_id, allowed, new, event, payload or {}, fields)
        return self.job(job_id)

    def _transition(
        self,
        c: sqlite3.Connection,
        job_id: str,
        allowed: set[JobState],
        new: JobState,
        event: str | None,
        payload: dict[str, Any],
        fields: dict[str, Any],
    ) -> None:
        row = c.execute("SELECT state FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"no job {job_id}")
        current = JobState(row["state"])
        if current not in allowed:
            raise LedgerConflictError(
                f"job {job_id} is {current.value}, not {sorted(s.value for s in allowed)}"
            )
        if current is not new:
            require_transition(current, new)
        values = {"state": new.value, "updated": self._clock(), **_columns(fields)}
        sets = ", ".join(f"{k} = ?" for k in values)
        marks = ",".join("?" * len(allowed))
        cur = c.execute(
            f"UPDATE jobs SET {sets} WHERE job_id = ? AND state IN ({marks})",
            [*values.values(), job_id, *(s.value for s in allowed)],
        )
        if cur.rowcount != 1:
            raise LedgerConflictError(f"job {job_id} changed concurrently")
        self._event(
            c, event or "state", job_id, None, previous=current.value, state=new.value, **payload
        )

    def update_job(self, job_id: str, **fields: Any) -> None:
        values = {"updated": self._clock(), **_columns(fields)}
        with self._write() as c:
            c.execute(
                f"UPDATE jobs SET {', '.join(f'{k} = ?' for k in values)} WHERE job_id = ?",
                [*values.values(), job_id],
            )

    def request_cancel(self, job_id: str) -> JobRow:
        """Queued, waiting, retrying or blocked jobs are cancelled at once; active jobs are
        marked and moved to CANCELLING (the owner then stops the worker)."""
        with self._write() as c:
            row = c.execute("SELECT state FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise NotFoundError(f"no job {job_id}")
            state = JobState(row["state"])
            if state in (JobState.QUEUED, JobState.WAITING, JobState.RETRY_WAIT, JobState.BLOCKED):
                self._transition(
                    c,
                    job_id,
                    {state},
                    JobState.CANCELLED,
                    "cancelled",
                    {"while": state.value},
                    {"cancel_requested": 1, "cancel_reason": "user", "not_before": 0},
                )
            elif state in (JobState.CLAIMED, JobState.RUNNING):
                self._transition(
                    c,
                    job_id,
                    {state},
                    JobState.CANCELLING,
                    "cancel-requested",
                    {},
                    {"cancel_requested": 1, "cancel_reason": "user"},
                )
            elif state is JobState.CANCELLING:
                # A user request during a timeout termination: the user's intent is recorded.
                c.execute("UPDATE jobs SET cancel_reason = 'user' WHERE job_id = ?", (job_id,))
                self._event(c, "cancel-requested", job_id, state=state.value)
            else:
                self._event(c, "cancel-ignored", job_id, state=state.value)
        return self.job(job_id)

    def request_timeout(self, job_id: str, attempt_id: str, deadline: float) -> bool:
        """The attempt's wall time is exceeded: the job enters the cancellation lifecycle with
        reason `timeout`. False if the job is no longer running (a race with its end)."""
        with self._write() as c:
            state = self._state(c, job_id)
            if state not in (JobState.CLAIMED, JobState.RUNNING):
                return False
            self._transition(
                c,
                job_id,
                {state},
                JobState.CANCELLING,
                "wall-time-exceeded",
                {"attempt": attempt_id, "deadline": deadline},
                {"cancel_requested": 1, "cancel_reason": "timeout"},
            )
        return True

    # ------------------------------------------------------------------ attempts

    def claim(
        self,
        job_id: str,
        *,
        attempt_id: str,
        slot: str,
        physical_device: str,
        device: str,
        host: str,
        attempt_dir: str,
        lease_expiry: float,
        filesystem: str,
        reserve_bytes: int,
    ) -> AttemptRow:
        """QUEUED → CLAIMED, the attempt row and the storage reservation: one transaction."""
        now = self._clock()
        with self._write() as c:
            self._transition(
                c,
                job_id,
                {JobState.QUEUED},
                JobState.CLAIMED,
                "claimed",
                {"attempt": attempt_id, "slot": slot},
                {"block_reason": None},
            )
            number = c.execute(
                "SELECT COALESCE(MAX(number), 0) + 1 FROM attempts WHERE job_id = ?", (job_id,)
            ).fetchone()[0]
            c.execute(
                "INSERT INTO attempts (attempt_id, job_id, number, slot, physical_device, device,"
                " host, attempt_dir, state, lease_expiry, created) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    attempt_id,
                    job_id,
                    number,
                    slot,
                    physical_device,
                    device,
                    host,
                    attempt_dir,
                    AttemptState.CLAIMED.value,
                    lease_expiry,
                    now,
                ),
            )
            c.execute(
                "INSERT INTO reservations (attempt_id, job_id, filesystem, reserved_bytes, "
                "created) VALUES (?, ?, ?, ?, ?)",
                (attempt_id, job_id, filesystem, reserve_bytes, now),
            )
            c.execute(
                "INSERT INTO workers VALUES (?, ?, ?, NULL, 'starting', NULL, ?)",
                (attempt_id, attempt_id, slot, now),
            )
        return self.attempt(attempt_id)

    def started(
        self,
        attempt_id: str,
        *,
        pid: int,
        start_token: str | None,
        lease_expiry: float,
        deadline: float | None = None,
    ) -> None:
        """CLAIMED → RUNNING once the worker process exists (pid and start token recorded)."""
        now = self._clock()
        with self._write() as c:
            a = c.execute(
                "SELECT job_id, state FROM attempts WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
            if a is None or a["state"] != AttemptState.CLAIMED.value:
                raise LedgerConflictError(f"attempt {attempt_id} is not claimed")
            c.execute(
                "UPDATE attempts SET state = ?, pid = ?, start_token = ?, started = ?, "
                "lease_expiry = ?, deadline = ? WHERE attempt_id = ?",
                (
                    AttemptState.RUNNING.value,
                    pid,
                    start_token,
                    now,
                    lease_expiry,
                    deadline,
                    attempt_id,
                ),
            )
            c.execute(
                "UPDATE workers SET pid = ?, state = 'busy', heartbeat = ?, updated = ? "
                "WHERE worker_id = ?",
                (pid, now, now, attempt_id),
            )
            current = self._state(c, a["job_id"])
            self._transition(
                c,
                a["job_id"],
                {JobState.CLAIMED, JobState.CANCELLING},
                JobState.RUNNING if current is JobState.CLAIMED else JobState.CANCELLING,
                "worker-started",
                {"attempt": attempt_id, "pid": pid},
                {},
            )

    def _state(self, c: sqlite3.Connection, job_id: str) -> JobState:
        return JobState(
            c.execute("SELECT state FROM jobs WHERE job_id = ?", (job_id,)).fetchone()["state"]
        )

    def heartbeat(
        self,
        attempt_id: str,
        *,
        progress: dict[str, Any],
        lines: int,
        materialized_bytes: int | None,
        lease_expiry: float,
        artifact_identity: str | None = None,
    ) -> None:
        now = self._clock()
        with self._write() as c:
            a = c.execute(
                "SELECT job_id FROM attempts WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
            if a is None:
                raise NotFoundError(f"no attempt {attempt_id}")
            c.execute(
                "UPDATE attempts SET progress = ?, progress_lines = ?, lease_expiry = ? "
                "WHERE attempt_id = ?",
                (canonical_json(progress), lines, lease_expiry, attempt_id),
            )
            c.execute(
                "UPDATE workers SET heartbeat = ?, updated = ? WHERE worker_id = ?",
                (now, now, attempt_id),
            )
            if materialized_bytes is not None:
                c.execute(
                    "UPDATE reservations SET materialized_bytes = ? WHERE attempt_id = ?",
                    (materialized_bytes, attempt_id),
                )
                c.execute(
                    "UPDATE jobs SET materialized_bytes = ? WHERE job_id = ?",
                    (materialized_bytes, a["job_id"]),
                )
            if artifact_identity is not None:
                known = c.execute(
                    "SELECT artifact_identity FROM jobs WHERE job_id = ?", (a["job_id"],)
                ).fetchone()[0]
                if known is None:
                    c.execute(
                        "UPDATE jobs SET artifact_identity = ? WHERE job_id = ?",
                        (artifact_identity, a["job_id"]),
                    )
                    self._event(
                        c, "artifact-identity", a["job_id"], attempt_id, identity=artifact_identity
                    )
                elif known != artifact_identity:
                    self._event(
                        c,
                        "artifact-identity-mismatch",
                        a["job_id"],
                        attempt_id,
                        recorded=known,
                        reported=artifact_identity,
                    )

    def end_attempt(
        self,
        attempt_id: str,
        *,
        exit_status: int | None,
        signal: int | None,
        outcome: str | None,
        error_code: str | None,
        error_detail: str | None,
        disposition: str,
        counted: bool,
        contaminated: bool,
        job_state: JobState,
        job_fields: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> JobRow:
        """Termination confirmed: the attempt ends, its reservation and worker are released, and
        the job moves on, in one transaction. Called only after the attempt lock was acquired
        (the worker process no longer exists)."""
        now = self._clock()
        with self._write() as c:
            a = c.execute(
                "SELECT job_id, state FROM attempts WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
            if a is None:
                raise NotFoundError(f"no attempt {attempt_id}")
            if a["state"] in (AttemptState.ENDED.value, AttemptState.ABANDONED.value):
                raise LedgerConflictError(f"attempt {attempt_id} already ended")
            c.execute(
                "UPDATE attempts SET state = ?, ended = ?, exit_status = ?, signal = ?, "
                "outcome = ?, error_code = ?, error_detail = ?, disposition = ?, counted = ?, "
                "contaminated = ? WHERE attempt_id = ?",
                (
                    AttemptState.ENDED.value,
                    now,
                    exit_status,
                    signal,
                    outcome,
                    error_code,
                    error_detail,
                    disposition,
                    int(counted),
                    int(contaminated),
                    attempt_id,
                ),
            )
            c.execute(
                "UPDATE reservations SET released = ? WHERE attempt_id = ? AND released IS NULL",
                (now, attempt_id),
            )
            c.execute(
                "UPDATE workers SET state = ?, updated = ? WHERE worker_id = ?",
                ("contaminated" if contaminated else "terminated", now, attempt_id),
            )
            current = self._state(c, a["job_id"])
            self._transition(
                c,
                a["job_id"],
                {current},
                job_state,
                "attempt-ended",
                {
                    "attempt": attempt_id,
                    "disposition": disposition,
                    "error_code": error_code,
                    "exit_status": exit_status,
                    "signal": signal,
                    **(payload or {}),
                },
                dict(job_fields or {}),
            )
            if contaminated:
                self._event(
                    c,
                    "incident",
                    a["job_id"],
                    attempt_id,
                    incident="contaminated-worker",
                    detail="the worker process is contaminated and is never reused",
                )
        return self.job(a["job_id"])

    def abandon_attempt(
        self,
        attempt_id: str,
        *,
        job_state: JobState,
        reason: str,
        job_fields: dict[str, Any] | None = None,
    ) -> None:
        """A claimed attempt that never got a process (spawn failed or the device was busy)."""
        now = self._clock()
        with self._write() as c:
            a = c.execute(
                "SELECT job_id, state FROM attempts WHERE attempt_id = ?", (attempt_id,)
            ).fetchone()
            if a is None or a["state"] != AttemptState.CLAIMED.value:
                raise LedgerConflictError(f"attempt {attempt_id} is not claimed")
            c.execute(
                "UPDATE attempts SET state = ?, ended = ?, disposition = ? WHERE attempt_id = ?",
                (AttemptState.ABANDONED.value, now, reason, attempt_id),
            )
            c.execute(
                "UPDATE reservations SET released = ? WHERE attempt_id = ? AND released IS NULL",
                (now, attempt_id),
            )
            c.execute(
                "UPDATE workers SET state = 'terminated', updated = ? WHERE worker_id = ?",
                (now, attempt_id),
            )
            current = self._state(c, a["job_id"])
            self._transition(
                c,
                a["job_id"],
                {current},
                job_state,
                "attempt-abandoned",
                {"attempt": attempt_id, "reason": reason},
                dict(job_fields or {}),
            )

    # ------------------------------------------------------------------ pins and slots

    def set_pin(self, job_id: str, physical_device: str, source: str) -> None:
        with self._write() as c:
            existing = c.execute(
                "SELECT physical_device FROM pins WHERE job_id = ?", (job_id,)
            ).fetchone()
            if existing is not None:
                if existing[0] != physical_device:
                    raise LedgerConflictError(
                        f"job {job_id} is pinned to {existing[0]}, not {physical_device}"
                    )
                return
            c.execute(
                "INSERT INTO pins VALUES (?, ?, ?, ?)",
                (job_id, physical_device, source, self._clock()),
            )
            self._event(c, "pinned", job_id, device=physical_device, source=source)

    def register_slots(self, slots: Sequence[tuple[str, str, str, str | None]]) -> None:
        """(slot, kind, physical device, model) seen at start-up; quarantine survives."""
        now = self._clock()
        with self._write() as c:
            for slot, kind, physical, model in slots:
                c.execute(
                    "INSERT INTO slots VALUES (?, ?, ?, ?, ?, NULL, ?) ON CONFLICT (slot) DO "
                    "UPDATE SET physical_device = excluded.physical_device, model = "
                    "excluded.model, updated = excluded.updated",
                    (slot, kind, physical, model, SLOT_AVAILABLE, now),
                )
            self._event(c, "inventory", None, slots=[s[0] for s in slots])

    def set_slot_state(self, slot: str, state: str, detail: str | None) -> None:
        with self._write() as c:
            c.execute(
                "UPDATE slots SET state = ?, detail = ?, updated = ? WHERE slot = ?",
                (state, detail, self._clock(), slot),
            )
            self._event(c, "slot-state", None, slot=slot, state=state, detail=detail)


_JOB_COLUMNS = {
    "retries",
    "busy_count",
    "busy_waited",
    "not_before",
    "artifact_identity",
    "artifact_root",
    "artifact_evidence",
    "error_code",
    "error_detail",
    "block_reason",
    "cancel_requested",
    "cancel_reason",
    "materialized_bytes",
}


def _columns(fields: dict[str, Any]) -> dict[str, Any]:
    unknown = set(fields) - _JOB_COLUMNS
    if unknown:
        raise LedgerError(f"unknown job columns {sorted(unknown)}")
    out: dict[str, Any] = {}
    for k, v in fields.items():
        if k == "artifact_evidence" and v is not None:
            v = canonical_json(v)
        elif k == "block_reason" and v is not None:
            v = BlockReason(v).value
        out[k] = v
    return out


def open_reader(run_root: Path) -> LedgerReader:
    path = Path(run_root) / LEDGER_FILE
    if not path.is_file():
        raise NotFoundError(f"no job ledger under {run_root}")
    return LedgerReader(_connect(path, readonly=True), path)
