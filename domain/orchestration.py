"""Multi-worker orchestration model (SPEC-009 Unit 004). Pure: no I/O, no processes, no clock.

**Identities are kept apart**
- A *job* is operational: `pai-job-<digest>` of the canonical job specification without its
  operational fields (source locator, retry policy, submitter, note). Resubmitting the same
  specification yields the same job.
- An *artifact* identity (embedding store id, experiment identity) is scientific. Workers compute
  it after the enforced profile is attested. It is recorded against the job once known, never
  derived from the job id, and the job id never enters it.

**What orchestration may never change** (on submission, admission or retry): scientific
configuration, batch size, identity version, numerical policy, device kind, profile constraints.
Every orchestrated job is identity version 2 under `strict-fp32@1` (Unit 003).

**Execution is at least once.** Completion is decided by the artifacts (identity, Unit 001 locks
and claims, reuse), never by the ledger. Duplicate attempts are possible and recorded; duplicate
writers of one artifact are impossible.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from domain.errors import (
    AttemptOwnershipError,
    CheckpointIntegrityError,
    CrossDeviceContinuationError,
    DeviceAssignmentMismatchError,
    DeviceSlotBusyError,
    EmbeddingCompatibilityError,
    EmbeddingStoreBusyError,
    EmbeddingStoreConflictError,
    EmbeddingStoreCorruptError,
    EmbeddingStoreIncompatibleError,
    ExecutionProfileError,
    ExecutionProfileIncompleteError,
    ExecutionProfileUnqualifiedError,
    ExperimentBusyError,
    ExperimentConflictError,
    InvalidJobTransitionError,
    JobCancelledError,
    JobInputIntegrityError,
    JobSpecError,
    LegacyExecutionRefusedError,
    NondeterministicOperationError,
    NumericalContextConflictError,
    NumericalContextRestoreError,
    NumericalPolicyError,
    NumericalPolicyViolationError,
    NumericalPreflightError,
    ProcessContaminatedError,
    StorageCapacityError,
    StorageIOError,
)
from domain.execution import STRICT_FP32
from domain.hashing import digest, to_canonical

# /2 (2026-12-03, review O-C1): MIL jobs bind the digests of every external scientific input
# (configuration, label table, split table). /1 documents are refused, never reinterpreted.
JOB_SCHEMA = "pathology-ai.job/2"
SUPERSEDED_JOB_SCHEMAS = frozenset({"pathology-ai.job/1"})
JOB_BATCH_SCHEMA = "pathology-ai.job-batch/1"
WORKER_ASSIGNMENT_SCHEMA = "pathology-ai.worker-assignment/1"
WORKER_RESULT_SCHEMA = "pathology-ai.worker-result/1"
WORKER_PROGRESS_SCHEMA = "pathology-ai.worker-progress/1"
ORCHESTRATED_IDENTITY_VERSION = 2
JOB_PREFIX = "pai-job-"
ENGINEERING_ONLY = (
    "CPU/MPS orchestration is engineering validation only (SPEC-009 Q-O8, N-5); production "
    "scientific CUDA execution is not authorized (N-6)"
)

_SHA256 = re.compile(r"[0-9a-f]{64}")
_JOB_ID = re.compile(r"pai-job-[0-9a-f]{32}")
_IMAGE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_UUID_HEX = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _require(cond: bool, why: str) -> None:
    if not cond:
        raise JobSpecError(why)


def require_job_id(text: str) -> str:
    _require(bool(_JOB_ID.fullmatch(text)), f"not a job id: {text!r}")
    return text


# --------------------------------------------------------------------------- kinds and states


class JobKind(StrEnum):
    EXTRACTION = "embedding-extraction"
    MIL_TRAINING = "mil-training"


class DeviceClass(StrEnum):
    CPU = "cpu"
    MPS = "mps"
    CUDA = "cuda"


class JobState(StrEnum):
    WAITING = "WAITING"  # prerequisites (extraction jobs) not yet succeeded
    QUEUED = "QUEUED"
    CLAIMED = "CLAIMED"  # slot and reservation taken, attempt created, worker not yet running
    RUNNING = "RUNNING"
    RETRY_WAIT = "RETRY_WAIT"
    BLOCKED = "BLOCKED"  # needs a decision or a condition (authorization, storage, operator)
    CANCELLING = "CANCELLING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


TERMINAL_STATES = frozenset({JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED})
ACTIVE_STATES = frozenset({JobState.CLAIMED, JobState.RUNNING, JobState.CANCELLING})

_TRANSITIONS: dict[JobState, frozenset[JobState]] = {
    JobState.WAITING: frozenset({JobState.QUEUED, JobState.BLOCKED, JobState.CANCELLED}),
    JobState.QUEUED: frozenset(
        {JobState.CLAIMED, JobState.WAITING, JobState.BLOCKED, JobState.CANCELLED}
    ),
    JobState.CLAIMED: frozenset(
        {
            JobState.RUNNING,
            JobState.QUEUED,
            JobState.RETRY_WAIT,
            JobState.BLOCKED,
            JobState.FAILED,
            JobState.CANCELLING,
            JobState.CANCELLED,
            JobState.SUCCEEDED,
        }
    ),
    JobState.RUNNING: frozenset(
        {
            JobState.SUCCEEDED,
            JobState.RETRY_WAIT,
            JobState.QUEUED,
            JobState.BLOCKED,
            JobState.FAILED,
            JobState.CANCELLING,
        }
    ),
    JobState.CANCELLING: frozenset(
        {JobState.CANCELLED, JobState.SUCCEEDED, JobState.FAILED, JobState.BLOCKED}
    ),
    JobState.RETRY_WAIT: frozenset(
        {JobState.QUEUED, JobState.BLOCKED, JobState.CANCELLED, JobState.FAILED}
    ),
    JobState.BLOCKED: frozenset(
        {
            JobState.QUEUED,
            JobState.WAITING,
            JobState.RETRY_WAIT,
            JobState.CANCELLED,
            JobState.FAILED,
        }
    ),
    JobState.SUCCEEDED: frozenset(),
    JobState.FAILED: frozenset(),
    JobState.CANCELLED: frozenset(),
}


def require_transition(current: JobState, new: JobState) -> None:
    if new not in _TRANSITIONS[current]:
        raise InvalidJobTransitionError(f"job {current.value} -> {new.value} is not allowed")


class AttemptState(StrEnum):
    CLAIMED = "claimed"  # created with the claim; no process yet
    RUNNING = "running"  # a worker process was started (pid and start token recorded)
    ENDED = "ended"  # termination confirmed (attempt lock released) and classified
    ABANDONED = "abandoned"  # never started: the claim was undone before a process existed


class BlockReason(StrEnum):
    AUTHORIZATION = "authorization"
    STORAGE_CHECK = "storage-check"  # SIGBUS: storage capacity and artifact integrity pending
    STORAGE_IO = "storage-io"
    CORRUPT_ARTIFACT = "corrupt-artifact"
    CONFLICT = "artifact-conflict"
    DEVICE_MISMATCH = "device-mismatch"
    PINNED_DEVICE_UNAVAILABLE = "pinned-device-unavailable"
    CROSS_DEVICE = "cross-device"
    DEPENDENCY = "dependency"
    BUSY_TIMEOUT = "busy-timeout"
    OWNERSHIP_UNKNOWN = "ownership-unknown"
    OPERATOR = "operator"


# --------------------------------------------------------------------------- job specification


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Operational retry and backoff settings (Q-O4). Persisted with the job; never part of the
    job identity. Retries never change any scientific or numerical setting."""

    max_crash_retries: int = 2  # crash / SIGKILL, each after reconciliation
    busy_backoff_initial_s: float = 2.0
    busy_backoff_max_s: float = 60.0
    busy_max_wait_s: float = 1800.0  # cumulative; BUSY never consumes an attempt
    retry_backoff_initial_s: float = 30.0
    retry_backoff_max_s: float = 900.0

    def __post_init__(self) -> None:
        _require(0 <= self.max_crash_retries <= 10, "max_crash_retries must be within 0..10")
        for name in (
            "busy_backoff_initial_s",
            "busy_backoff_max_s",
            "busy_max_wait_s",
            "retry_backoff_initial_s",
            "retry_backoff_max_s",
        ):
            _require(float(getattr(self, name)) >= 0.0, f"{name} must not be negative")
        _require(
            self.busy_backoff_initial_s <= self.busy_backoff_max_s
            and self.retry_backoff_initial_s <= self.retry_backoff_max_s,
            "a backoff's initial value exceeds its maximum",
        )

    def busy_delay(self, busy_count: int) -> float:
        """Exponential: initial · 2^(n-1), capped (n ≥ 1 is the count of BUSY outcomes)."""
        return float(
            min(self.busy_backoff_max_s, self.busy_backoff_initial_s * 2 ** max(0, busy_count - 1))
        )

    def retry_delay(self, retries: int) -> float:
        return float(
            min(self.retry_backoff_max_s, self.retry_backoff_initial_s * 2 ** max(0, retries - 1))
        )


@dataclass(frozen=True, slots=True)
class ComputeRequest:
    device_kind: DeviceClass
    accelerator_model: str | None = None  # exact model constraint (heterogeneous hosts)
    identity_version: int = ORCHESTRATED_IDENTITY_VERSION
    numerics: str = STRICT_FP32

    def __post_init__(self) -> None:
        _require(
            self.identity_version == ORCHESTRATED_IDENTITY_VERSION,
            "orchestrated jobs run under identity version 2 only (the default stays 1)",
        )
        _require(self.numerics == STRICT_FP32, f"orchestrated jobs need {STRICT_FP32}")
        if self.accelerator_model is not None:
            _require(
                self.device_kind is DeviceClass.CUDA and bool(self.accelerator_model.strip()),
                "an accelerator model constraint applies to CUDA jobs only",
            )


@dataclass(frozen=True, slots=True)
class ResourceRequest:
    disk_bytes: int
    host_memory_bytes: int | None = None
    accelerator_memory_bytes: int | None = None
    wall_time_s: float | None = None

    def __post_init__(self) -> None:
        _require(self.disk_bytes >= 0, "the disk estimate must not be negative")
        _require(self.wall_time_s is None or self.wall_time_s > 0, "the wall time must be positive")


@dataclass(frozen=True, slots=True)
class ExtractionWork:
    """One WSI through a declarative v2 pipeline into one store root."""

    pipeline: str  # "<id>@<version>"
    pipeline_digest: str  # digest of the loaded definition, bound at submission
    overrides: tuple[tuple[str, str, Any], ...]
    image_id: str
    source_sha256: str  # required input integrity binding (Q-O7)
    scene: int | None
    output_root: str
    backend: str | None = None

    def __post_init__(self) -> None:
        _require("@" in self.pipeline, "pipeline must be <id>@<version>")
        _require(bool(_SHA256.fullmatch(self.pipeline_digest)), "invalid pipeline digest")
        _require(bool(_IMAGE_ID.fullmatch(self.image_id)), f"invalid image id {self.image_id!r}")
        _require(
            bool(_SHA256.fullmatch(self.source_sha256)),
            f"{self.image_id}: a SHA-256 source checksum (64 lowercase hex) is required",
        )
        _require(bool(self.output_root), "an output root is required")
        for stage, key, _ in self.overrides:
            _require(
                (stage, key) not in _ORCHESTRATOR_OWNED,
                f"{stage}.{key} is set by the orchestrator from the job's compute request",
            )


# The orchestrator derives these from the compute request; a job may not override them.
_ORCHESTRATOR_OWNED = frozenset(
    {("embed", "device"), ("embed", "identity_version"), ("embed", "numerics")}
)


@dataclass(frozen=True, slots=True)
class MILWork:
    """One `mil-experiment-config/2` experiment over finalized v2 stores.

    `inputs` binds every other external scientific input the configuration references, by role
    (`labels`; `split` for an external split): SHA-256 of the bytes at submission. The worker
    trains only from verified private copies of exactly these bytes (O-C1)."""

    config_sha256: str  # bytes of the configuration file, bound at submission
    inputs: tuple[tuple[str, str], ...]  # (role, SHA-256), sorted by role
    store_roots: tuple[str, ...]
    output_root: str

    def __post_init__(self) -> None:
        _require(bool(_SHA256.fullmatch(self.config_sha256)), "invalid configuration digest")
        roles = [r for r, _ in self.inputs]
        _require(roles == sorted(set(roles)), "input roles must be unique and sorted")
        _require(
            set(roles) <= MIL_INPUT_ROLES,
            f"unknown input roles {sorted(set(roles) - MIL_INPUT_ROLES)}",
        )
        _require("labels" in roles, "a MIL job must bind its label table")
        for role, sha in self.inputs:
            _require(bool(_SHA256.fullmatch(sha)), f"invalid digest for input {role!r}")
        _require(bool(self.store_roots), "a MIL job needs at least one store root")
        _require(bool(self.output_root), "an output root is required")


MIL_INPUT_ROLES = frozenset({"labels", "split"})


@dataclass(frozen=True, slots=True)
class Operational:
    """Never part of the job identity."""

    locator: str  # source WSI path (extraction) or configuration path (MIL)
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    priority: int = 0
    submitted_by: str | None = None
    note: str | None = None
    batch: str | None = None  # slide-list digest the job came from


@dataclass(frozen=True, slots=True)
class JobSpec:
    kind: JobKind
    work: ExtractionWork | MILWork
    compute: ComputeRequest
    resources: ResourceRequest
    authorization: str | None
    requires: tuple[str, ...]
    operational: Operational
    # Terminal jobs stay terminal. Running the same work again after FAILED or CANCELLED is a
    # deliberate new job: the same specification with the next generation. Its artifact
    # identity is unchanged, so a partial store resumes (on its pinned device).
    generation: int = 0
    schema_version: str = JOB_SCHEMA

    def __post_init__(self) -> None:
        _require(self.schema_version == JOB_SCHEMA, f"unknown job schema {self.schema_version!r}")
        _require(0 <= self.generation <= 1000, "generation must be within 0..1000")
        if self.kind is JobKind.EXTRACTION:
            _require(isinstance(self.work, ExtractionWork), "extraction needs extraction work")
            _require(not self.requires, "extraction jobs have no prerequisites")
        else:
            _require(isinstance(self.work, MILWork), "MIL training needs MIL work")
        for r in self.requires:
            require_job_id(r)
        _require(len(set(self.requires)) == len(self.requires), "duplicate prerequisites")
        if self.compute.device_kind is DeviceClass.CUDA:
            _require(
                bool(self.authorization),
                "a CUDA job must name a hardware-validation authorization (no bypass)",
            )
        else:
            _require(self.authorization is None, "authorizations apply to CUDA jobs only")

    def identity_document(self) -> dict[str, Any]:
        body = to_canonical(self)
        del body["operational"]
        return {"domain": f"{JOB_SCHEMA}", **body}

    @property
    def job_id(self) -> str:
        return JOB_PREFIX + digest(self.identity_document())[:32]

    def document(self) -> dict[str, Any]:
        return {"job_id": self.job_id, **to_canonical(self)}


def job_from_document(doc: Mapping[str, Any]) -> JobSpec:
    """Parse a canonical job document, rejecting unknown or missing fields."""
    try:
        schema = doc.get("schema_version")
        _require(
            schema not in SUPERSEDED_JOB_SCHEMAS,
            f"job schema {schema} is superseded by {JOB_SCHEMA} (bound MIL inputs); resubmit",
        )
        _require(schema == JOB_SCHEMA, "unknown job schema")
        kind = JobKind(doc["kind"])
        w = dict(doc["work"])
        work: ExtractionWork | MILWork
        if kind is JobKind.EXTRACTION:
            work = ExtractionWork(
                pipeline=w.pop("pipeline"),
                pipeline_digest=w.pop("pipeline_digest"),
                overrides=tuple((s, k, v) for s, k, v in w.pop("overrides")),
                image_id=w.pop("image_id"),
                source_sha256=w.pop("source_sha256"),
                scene=w.pop("scene"),
                output_root=w.pop("output_root"),
                backend=w.pop("backend"),
            )
        else:
            work = MILWork(
                config_sha256=w.pop("config_sha256"),
                inputs=tuple((r, h) for r, h in w.pop("inputs")),
                store_roots=tuple(w.pop("store_roots")),
                output_root=w.pop("output_root"),
            )
        _require(not w, f"unknown work fields {sorted(w)}")
        c, r, o = dict(doc["compute"]), dict(doc["resources"]), dict(doc["operational"])
        spec = JobSpec(
            kind=kind,
            work=work,
            compute=ComputeRequest(
                device_kind=DeviceClass(c.pop("device_kind")),
                accelerator_model=c.pop("accelerator_model"),
                identity_version=c.pop("identity_version"),
                numerics=c.pop("numerics"),
            ),
            resources=ResourceRequest(**r),
            authorization=doc["authorization"],
            requires=tuple(doc["requires"]),
            generation=doc["generation"],
            operational=Operational(
                locator=o.pop("locator"),
                retry=RetryPolicy(**o.pop("retry")),
                priority=o.pop("priority"),
                submitted_by=o.pop("submitted_by"),
                note=o.pop("note"),
                batch=o.pop("batch"),
            ),
        )
        _require(not c and not o, "unknown compute or operational fields")
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, JobSpecError):
            raise
        raise JobSpecError(f"malformed job document: {exc}") from None
    stated = doc.get("job_id")
    _require(stated in (None, spec.job_id), "the job document's id does not match its content")
    return spec


def pipeline_digest(definition: object) -> str:
    """The digest a job binds for its pipeline definition; re-derived by the worker before it
    runs and by reconciliation before it accepts an artifact."""
    return digest({"domain": "pathology-ai.job-pipeline/1", "definition": definition})


# --------------------------------------------------------------------------- slide lists (Q-O7)


@dataclass(frozen=True, slots=True)
class SlideEntry:
    image_id: str
    source: str  # operational locator
    sha256: str
    scene: int | None = None
    max_patches: int | None = None

    def __post_init__(self) -> None:
        _require(bool(_IMAGE_ID.fullmatch(self.image_id)), f"invalid image id {self.image_id!r}")
        _require(bool(self.source), f"{self.image_id}: a source locator is required")
        _require(
            bool(_SHA256.fullmatch(self.sha256)),
            f"{self.image_id}: a SHA-256 checksum (64 lowercase hex) is required",
        )
        _require(self.scene is None or self.scene >= 0, f"{self.image_id}: invalid scene")
        _require(self.max_patches is None or self.max_patches > 0, f"{self.image_id}: max_patches")


@dataclass(frozen=True, slots=True)
class SlideBatch:
    """A versioned, validated slide list (`pathology-ai.job-batch/1`). Its digest binds the image
    ids and input checksums; locators are operational and excluded."""

    entries: tuple[SlideEntry, ...]
    schema_version: str = JOB_BATCH_SCHEMA

    def __post_init__(self) -> None:
        _require(self.schema_version == JOB_BATCH_SCHEMA, "unknown slide-list schema")
        _require(bool(self.entries), "a slide list needs at least one slide")
        ids = [e.image_id for e in self.entries]
        _require(len(set(ids)) == len(ids), "a slide list may not repeat an image id")

    @property
    def digest(self) -> str:
        return digest(
            {
                "domain": JOB_BATCH_SCHEMA,
                "entries": [
                    {"image_id": e.image_id, "sha256": e.sha256, "scene": e.scene}
                    for e in self.entries
                ],
            }
        )


def parse_slide_rows(rows: Sequence[Mapping[str, str]]) -> SlideBatch:
    """Rows of a generic CSV with the columns `image_id`, `source`, `sha256` and, optionally,
    `scene` and `max_patches`. No cohort-specific column exists or is interpreted."""
    known = {"image_id", "source", "sha256", "scene", "max_patches"}
    entries = []
    for n, row in enumerate(rows, start=2):
        unknown = set(row) - known
        _require(not unknown, f"slide list line {n}: unknown columns {sorted(unknown)}")
        try:
            entries.append(
                SlideEntry(
                    image_id=(row.get("image_id") or "").strip(),
                    source=(row.get("source") or "").strip(),
                    sha256=(row.get("sha256") or "").strip(),
                    scene=int(row["scene"]) if (row.get("scene") or "").strip() else None,
                    max_patches=int(row["max_patches"])
                    if (row.get("max_patches") or "").strip()
                    else None,
                )
            )
        except ValueError as exc:
            raise JobSpecError(f"slide list line {n}: {exc}") from None
    return SlideBatch(tuple(entries))


# --------------------------------------------------------------------------- storage capacity

# Per-row bytes besides the embeddings: level-0 coordinates (2 · float64) plus record overhead.
_ROW_OVERHEAD = 32 + 16
_EXTRACTION_MARGIN = 1.05
_MIL_STAGING_FACTOR = 2


def estimate_extraction_bytes(max_rows: int, embedding_dim: int, chunk_rows: int = 8) -> int:
    """Upper bound for one store: float32 embeddings, coordinates, chunk records and manifest."""
    _require(max_rows > 0 and embedding_dim > 0 and chunk_rows > 0, "invalid size estimate")
    chunks = -(-max_rows // chunk_rows)
    raw = max_rows * (embedding_dim * 4 + _ROW_OVERHEAD) + chunks * 512 + 65536
    return int(raw * _EXTRACTION_MARGIN)


def estimate_mil_bytes(parameter_count: int) -> int:
    """Published checkpoint (float32 parameters) plus its staging copy and documents."""
    _require(parameter_count > 0, "invalid parameter count")
    return parameter_count * 4 * _MIL_STAGING_FACTOR + (1 << 20)


@dataclass(frozen=True, slots=True)
class StorageReserve:
    """Free space that admissions and workers never consume: max(absolute, fraction · size)."""

    absolute_bytes: int = 10 * 2**30
    fraction: float = 0.05

    def __post_init__(self) -> None:
        _require(self.absolute_bytes >= 0 and 0.0 <= self.fraction < 1.0, "invalid reserve")

    def floor(self, total_bytes: int) -> int:
        return max(self.absolute_bytes, int(self.fraction * total_bytes))


@dataclass(frozen=True, slots=True)
class Reservation:
    job_id: str
    filesystem: str
    reserved_bytes: int
    materialized_bytes: int  # already allocated on disk by the job (reported by its worker)

    @property
    def outstanding(self) -> int:
        """What the job may still allocate. Bytes already on disk are counted by `statvfs` and
        are not counted twice."""
        return max(0, self.reserved_bytes - self.materialized_bytes)


def admissible(
    free_bytes: int,
    total_bytes: int,
    reserve: StorageReserve,
    open_reservations: Sequence[Reservation],
    estimate: int,
) -> bool:
    """`free − Σ outstanding − reserve ≥ estimate` on one filesystem. Reservations are logical
    admission control, not a filesystem guarantee."""
    outstanding = sum(r.outstanding for r in open_reservations)
    return free_bytes - outstanding - reserve.floor(total_bytes) >= estimate


# --------------------------------------------------------------------------- device slots


def normalize_gpu_uuid(text: str) -> str:
    """`GPU-<lowercase uuid>` from nvidia-smi or torch spellings; anything else is rejected."""
    t = text.strip().lower()
    if t.startswith("gpu-"):
        t = t[4:]
    if not _UUID_HEX.fullmatch(t):
        raise JobSpecError(f"not a GPU UUID: {text!r}")
    return f"GPU-{t}"


@dataclass(frozen=True, slots=True)
class Slot:
    """One schedulable execution device. CUDA slots are identified by physical UUID, never by
    index. CPU slots share one physical device per host; MPS is one slot per host."""

    slot_id: str
    kind: DeviceClass
    physical_device: str  # the Q-N7 form: "cuda:GPU-…", "cpu@<host>", "mps@<host>"
    model: str | None = None
    uuid: str | None = None

    @property
    def device(self) -> str:
        """The device string inside the worker: CUDA workers see exactly one GPU."""
        return "cuda:0" if self.kind is DeviceClass.CUDA else self.kind.value

    def satisfies(self, compute: ComputeRequest, pin: str | None) -> bool:
        if self.kind is not compute.device_kind:
            return False
        if compute.accelerator_model is not None and self.model != compute.accelerator_model:
            return False
        return pin is None or same_physical_device(self.physical_device, pin)


def cuda_slot(uuid: str, model: str | None) -> Slot:
    u = normalize_gpu_uuid(uuid)
    return Slot(u, DeviceClass.CUDA, f"cuda:{u}", model, u)


def host_slot(kind: DeviceClass, index: int, hostname: str) -> Slot:
    if kind is DeviceClass.MPS:
        return Slot("mps", kind, f"mps@{hostname}", None, None)
    return Slot(f"cpu-{index}", kind, f"cpu@{hostname}", None, None)


def canonical_physical_device(text: str) -> str:
    kind, sep, rest = text.partition(":")
    if kind == "cuda" and sep:
        return f"cuda:{normalize_gpu_uuid(rest)}"
    return text


def same_physical_device(a: str, b: str) -> bool:
    try:
        return canonical_physical_device(a) == canonical_physical_device(b)
    except JobSpecError:
        return False


# --------------------------------------------------------------------------- outcome classes


class Disposition(StrEnum):
    SUCCEEDED = "succeeded"
    SUCCEEDED_WITH_INCIDENT = "succeeded-with-incident"  # valid artifact, contaminated worker
    BUSY = "busy"  # requeue with BUSY backoff; no attempt consumed
    RETRY = "retry"  # crash / kill: reconcile, then retry (counted)
    PIN = "pin"  # cross-device refusal: reconcile, pin, requeue only on the pinned device
    STORAGE_WAIT = "storage-wait"  # capacity: requeue, suspend admissions; not counted
    STORAGE_CHECK = "storage-check"  # SIGBUS: block until storage and integrity are checked
    CANCELLED = "cancelled"
    BLOCKED = "blocked"  # operator decision
    TERMINAL = "terminal"


ACCELERATOR_OOM = "ACCELERATOR_OUT_OF_MEMORY"
WALL_TIME_EXCEEDED = "JOB_WALL_TIME_EXCEEDED"  # recorded by the supervisor; never retried
WORKER_EXCEPTION = "WORKER_EXCEPTION"
WORKER_CRASH = "WORKER_CRASH"
INPUT_UNAVAILABLE = "JOB_INPUT_UNAVAILABLE"

_BUSY = {EmbeddingStoreBusyError.code, ExperimentBusyError.code, DeviceSlotBusyError.code}
_TERMINAL = {
    ACCELERATOR_OOM,  # never an automatic batch-size or numerics change
    NumericalPolicyError.code,
    NumericalPreflightError.code,
    NumericalPolicyViolationError.code,
    NumericalContextConflictError.code,
    NumericalContextRestoreError.code,
    ProcessContaminatedError.code,
    NondeterministicOperationError.code,
    ExecutionProfileError.code,
    ExecutionProfileIncompleteError.code,
    EmbeddingCompatibilityError.code,
    LegacyExecutionRefusedError.code,
    JobInputIntegrityError.code,
    JobSpecError.code,
    INPUT_UNAVAILABLE,
}
_BLOCKED: dict[str, BlockReason] = {
    ExecutionProfileUnqualifiedError.code: BlockReason.AUTHORIZATION,
    DeviceAssignmentMismatchError.code: BlockReason.DEVICE_MISMATCH,
    EmbeddingStoreCorruptError.code: BlockReason.CORRUPT_ARTIFACT,
    CheckpointIntegrityError.code: BlockReason.CORRUPT_ARTIFACT,
    EmbeddingStoreConflictError.code: BlockReason.CONFLICT,
    EmbeddingStoreIncompatibleError.code: BlockReason.CONFLICT,
    ExperimentConflictError.code: BlockReason.CONFLICT,
    AttemptOwnershipError.code: BlockReason.OWNERSHIP_UNKNOWN,
}
_NO_SPACE = {"ENOSPC", "EDQUOT"}
# Signals by name: their numbers differ between platforms (SIGBUS is 7 on Linux, 10 on macOS).
SIGBUS, SIGKILL = "SIGBUS", "SIGKILL"


@dataclass(frozen=True, slots=True)
class AttemptEnd:
    """How an attempt ended. `outcome` and `error_code` come from the worker's result document;
    with no result the process crashed and only its exit status or signal is known."""

    has_result: bool
    outcome: str | None = None  # "succeeded" | "failed" | "cancelled"
    error_code: str | None = None
    errno_name: str | None = None
    contaminated: bool = False
    exit_status: int | None = None
    signal: str | None = None  # the signal's name, e.g. "SIGKILL"


def classify(end: AttemptEnd) -> tuple[Disposition, BlockReason | None]:
    """The retry and recovery matrix (Unit 004 spec §6 as amended by the authorization)."""
    if not end.has_result:
        if end.signal == SIGBUS:
            return Disposition.STORAGE_CHECK, BlockReason.STORAGE_CHECK
        return Disposition.RETRY, None  # crash, SIGKILL, unknown exit: reconcile, then retry
    if end.outcome == "succeeded":
        if end.contaminated:
            return Disposition.SUCCEEDED_WITH_INCIDENT, None
        return Disposition.SUCCEEDED, None
    code = end.error_code or WORKER_EXCEPTION
    if end.outcome == "cancelled" or code == JobCancelledError.code:
        return Disposition.CANCELLED, None
    if code in _BUSY:
        return Disposition.BUSY, None
    if code == StorageCapacityError.code:
        return Disposition.STORAGE_WAIT, None
    if code == StorageIOError.code:
        if end.errno_name in _NO_SPACE:
            return Disposition.STORAGE_WAIT, None
        return Disposition.BLOCKED, BlockReason.STORAGE_IO
    if code == CrossDeviceContinuationError.code:
        return Disposition.PIN, None
    if code in _BLOCKED:
        return Disposition.BLOCKED, _BLOCKED[code]
    if code in _TERMINAL:
        return Disposition.TERMINAL, None
    if code == WORKER_EXCEPTION:
        return Disposition.RETRY, None  # an unexpected exception is a crash: bounded retries
    return Disposition.TERMINAL, None  # any other typed refusal: fail closed, never retried
