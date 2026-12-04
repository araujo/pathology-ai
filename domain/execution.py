"""Computational execution profiles, operational placement and provenance (SPEC-009 Unit 002).

Three tiers (ADR-009A D1):

* **scientific identity:** what was computed. It lives in the run and experiment identities;
* **computational compatibility:** `ExecutionProfile`, the observed hardware, software and
  numerical settings that can change floating-point results. Its digest enters v2 identities
  and the `exact@2` compatibility key;
* **operational provenance:** `ExecutionPlacement` (GPU ordinal, physical UUID, host, worker,
  pid). It is persisted as append-only `ExecutionProvenance` records beside the artifacts and is
  never digested into an identity, a compatibility key, a manifest, a dataset or a checkpoint.

A profile describes what was **observed**. It is not a guarantee:
- `NumericsProfile.status` is `observed` unless the numerical policy of ADR-009B was enforced
  and read back (SPEC-009 Unit 003). Unit 002 never produces `enforced`.
- Equal profiles make results *comparable under one declared configuration*. They do not prove
  bitwise numerical equality between physical devices.

Every field is a string, `None` (not applicable to this device kind) or a sorted tuple of string
pairs, so canonical serialization is exact. The literal `unknown` marks an applicable value that
could not be observed. Such a profile is incomplete and never qualifies (`require_qualified`);
`unknown` is never treated as equal to anything.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import StrEnum

from domain.errors import (
    CrossDeviceContinuationError,
    ExecutionProfileError,
    ExecutionProfileIncompleteError,
    ExecutionProfileUnqualifiedError,
    LegacyExecutionRefusedError,
)
from domain.hashing import digest, to_canonical

EXECUTION_PROFILE_SCHEMA = "pathology-ai.execution-profile/1"  # observed numerics (Unit 002)
# SPEC-009 Unit 003 (Q-N2): enforced numerics only. /1 keeps its schema, key sets and digests;
# an observed profile is never rewritten into an enforced one.
EXECUTION_PROFILE_SCHEMA_V2 = "pathology-ai.execution-profile/2"
PROFILE_SCHEMAS = (EXECUTION_PROFILE_SCHEMA, EXECUTION_PROFILE_SCHEMA_V2)
EXECUTION_PROVENANCE_SCHEMA = "pathology-ai.execution-provenance/1"
UNKNOWN = "unknown"
DEVICE_KINDS = ("cpu", "cuda", "mps")
NUMERICS_UNENFORCED = "unenforced"
STRICT_FP32 = "strict-fp32@1"  # ADR-009B; produced only by SPEC-009 Unit 003

# Numerics settings a torch runtime must report, by device kind (ADR-009B D3/D4).
TORCH_NUMERICS = ("deterministic_algorithms", "float32_matmul_precision", "fp32_precision_global")
CUDA_NUMERICS = (
    "cublas_workspace_config",
    "cudnn_benchmark",
    "cudnn_conv_fp32_precision",
    "cudnn_deterministic",
    "cudnn_rnn_fp32_precision",
    "matmul_fp32_precision",
)

# `strict-fp32@1` settings, read back from the runtime (spec 009-003 §4.2). Every precision level
# is set explicitly; the attention backend is bound (Q-N3).
STRICT_NUMERICS = (
    "autocast_cpu",
    "autocast_device",
    "cuda_matmul_fp32_precision",
    "cudnn_conv_fp32_precision",
    "cudnn_fp32_precision",
    "cudnn_rnn_fp32_precision",
    "deterministic_algorithms",
    "deterministic_warn_only",
    "float32_matmul_precision",
    "fp32_precision_global",
    "mkldnn_conv_fp32_precision",
    "mkldnn_fp32_precision",
    "mkldnn_matmul_fp32_precision",
    "mkldnn_rnn_fp32_precision",
    "sdpa_cudnn",
    "sdpa_flash",
    "sdpa_math",
    "sdpa_mem_efficient",
)
STRICT_CUDA_NUMERICS = ("cublas_workspace_config", "cudnn_benchmark", "cudnn_deterministic")
ENGINEERING_HARDWARE_VALIDATION = "engineering-hardware-validation"
CONTINUATION_POLICY = "same-physical-device@1"  # Q-N7: initial recovery contract

Pairs = tuple[tuple[str, str], ...]


class ProfileSource(StrEnum):
    RUNTIME = "runtime-observed"
    # Test observers only. A synthetic profile never equals a runtime one (source is digested).
    SYNTHETIC = "synthetic-test"


class NumericsStatus(StrEnum):
    OBSERVED = "observed"  # values read back; no policy applied
    ENFORCED = "enforced"  # policy applied and verified by read-back (SPEC-009 Unit 003 only)


def _pairs(name: str, value: Pairs, *, required: bool) -> None:
    keys = [k for k, _ in value]
    if keys != sorted(set(keys)):
        raise ExecutionProfileError(f"{name} must be sorted by unique key")
    if any(not isinstance(k, str) or not isinstance(v, str) or not k or not v for k, v in value):
        raise ExecutionProfileError(f"{name} entries must be non-empty strings")
    if required and not value:
        raise ExecutionProfileError(f"{name} is required for this device kind")


@dataclass(frozen=True, slots=True)
class NumericsProfile:
    """Numerical execution settings, as read back from the runtime."""

    policy: str
    status: NumericsStatus
    settings: Pairs

    def __post_init__(self) -> None:
        if self.policy not in (NUMERICS_UNENFORCED, STRICT_FP32):
            raise ExecutionProfileError(f"unknown numerical policy {self.policy!r}")
        if self.status is NumericsStatus.ENFORCED and self.policy == NUMERICS_UNENFORCED:
            raise ExecutionProfileError("an enforced status needs an enforced policy")
        if self.status is NumericsStatus.OBSERVED and self.policy != NUMERICS_UNENFORCED:
            raise ExecutionProfileError("a policy that was not enforced cannot be claimed")
        _pairs("numerics settings", self.settings, required=False)

    @property
    def enforced(self) -> bool:
        return self.status is NumericsStatus.ENFORCED


@dataclass(frozen=True, slots=True)
class ExecutionProfile:
    """The computational compatibility profile of one execution (`execution-profile/1`)."""

    source: ProfileSource
    device_kind: str
    isa: str
    isa_features: Pairs
    os_family: str
    os_version: str | None  # MPS: complete macOS version and build
    accelerator_model: str  # CPU brand, Apple chip, or exact GPU model string
    compute_capability: str | None  # CUDA
    frameworks: Pairs  # (package, version); always includes numpy
    blas: Pairs  # CPU: (framework, BLAS backend)
    thread_config: Pairs  # CPU: configured thread settings (not measured BLAS parallelism)
    cuda_runtime: str | None
    cudnn: str | None
    cublas: str | None
    nvidia_driver: str | None
    numerics: NumericsProfile
    schema_version: str = EXECUTION_PROFILE_SCHEMA

    def __post_init__(self) -> None:
        if self.schema_version not in PROFILE_SCHEMAS:
            raise ExecutionProfileError(f"unsupported execution profile {self.schema_version!r}")
        kind = self.device_kind
        if kind not in DEVICE_KINDS:
            raise ExecutionProfileError(f"unknown device kind {kind!r}")
        for name in ("isa", "os_family", "accelerator_model"):
            if not getattr(self, name):
                raise ExecutionProfileError(f"{name} is required")
        _pairs("isa_features", self.isa_features, required=True)
        _pairs("frameworks", self.frameworks, required=True)
        if "numpy" not in dict(self.frameworks):
            raise ExecutionProfileError("the numpy version is part of every profile")
        cpu, mps, cuda = kind == "cpu", kind == "mps", kind == "cuda"
        _pairs("blas", self.blas, required=cpu)
        _pairs("thread_config", self.thread_config, required=cpu)
        applicable = {
            "os_version": mps,
            "compute_capability": cuda,
            "cuda_runtime": cuda,
            "cudnn": cuda,
            "cublas": cuda,
            "nvidia_driver": cuda,
        }
        for name, needed in applicable.items():
            value = getattr(self, name)
            if needed and not value:
                raise ExecutionProfileError(f"{name} is required for {kind} profiles")
            if not needed and value is not None:
                raise ExecutionProfileError(f"{name} does not apply to {kind} profiles")
        for name, needed in (("blas", cpu), ("thread_config", cpu)):
            if not needed and getattr(self, name):
                raise ExecutionProfileError(f"{name} does not apply to {kind} profiles")
        torch = "torch" in dict(self.frameworks)
        if self.schema_version == EXECUTION_PROFILE_SCHEMA_V2:
            if not (self.numerics.enforced and self.numerics.policy == STRICT_FP32 and torch):
                raise ExecutionProfileError(
                    f"{EXECUTION_PROFILE_SCHEMA_V2} describes enforced {STRICT_FP32} torch "
                    "numerics only"
                )
            expected = set(STRICT_NUMERICS) | set(STRICT_CUDA_NUMERICS if cuda else ())
        else:
            expected = set(CUDA_NUMERICS if cuda else ()) | set(TORCH_NUMERICS if torch else ())
        if {k for k, _ in self.numerics.settings} != expected:
            raise ExecutionProfileError(
                f"numerics settings must be exactly {sorted(expected)} for this runtime"
            )

    @property
    def missing(self) -> tuple[str, ...]:
        """Applicable fields that could not be observed (`unknown`)."""
        out: list[str] = []
        for f in fields(self):
            value = getattr(self, f.name)
            if value == UNKNOWN:
                out.append(f.name)
            elif isinstance(value, tuple):
                out += [f"{f.name}.{k}" for k, v in value if v == UNKNOWN]
        out += [f"numerics.{k}" for k, v in self.numerics.settings if v == UNKNOWN]
        return tuple(out)

    @property
    def complete(self) -> bool:
        return not self.missing

    @property
    def digest(self) -> str:
        """Domain-separated: hashed under the profile schema tag, so it differs from digests of
        other document kinds unless SHA-256 collides (separation, not impossibility)."""
        return digest({"domain": self.schema_version, "profile": to_canonical(self)})

    @property
    def ref(self) -> str:
        return f"pai-execprof-{self.digest[:32]}"


def flatten_profile(profile: ExecutionProfile) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for f in fields(profile):
        value = getattr(profile, f.name)
        if isinstance(value, NumericsProfile):
            out["numerics.policy"] = value.policy
            out["numerics.status"] = value.status.value
            out.update({f"numerics.{k}": v for k, v in value.settings})
        elif isinstance(value, tuple):
            out.update({f"{f.name}.{k}": v for k, v in value})
        else:
            out[f.name] = None if value is None else str(value)
    return out


def describe_profile_difference(a: ExecutionProfile, b: ExecutionProfile) -> str:
    """The profile fields that differ, for typed error messages."""
    fa, fb = flatten_profile(a), flatten_profile(b)
    names = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
    return ", ".join(names) or "none"


@dataclass(frozen=True, slots=True)
class HardwareValidationAuthorization:
    """A recorded authorization for **engineering hardware validation** on CUDA (SPEC-009 Q-N1).

    It is not a bypass flag. It is loaded from the reviewed authorization registry by the
    composition root and names its purpose, scope, approver and reference. It never authorizes
    production scientific execution: that remains prohibited until G9-GPU-VALIDATION and a
    separate scientific authorization.
    """

    authorization_id: str
    purpose: str
    device_kinds: tuple[str, ...]
    approved_by: str
    approved_on: str
    reference: str

    def __post_init__(self) -> None:
        if self.purpose != ENGINEERING_HARDWARE_VALIDATION:
            raise ExecutionProfileError(f"unsupported authorization purpose {self.purpose!r}")
        for name in ("authorization_id", "approved_by", "approved_on", "reference"):
            if not getattr(self, name):
                raise ExecutionProfileError(f"authorization {name} is required")
        if not set(self.device_kinds) <= set(DEVICE_KINDS) or not self.device_kinds:
            raise ExecutionProfileError("authorization device kinds are invalid")

    @property
    def limitation(self) -> str:
        return (
            f"engineering hardware validation under authorization {self.authorization_id} "
            f"({self.reference}); not production scientific execution"
        )


@dataclass(frozen=True, slots=True)
class NumericsAttestation:
    """Issued only by an active, verified numerical context (`plugins.models.numerics`).

    `token` identifies the activation. Consumers must ask the issuing context whether the token
    is still current: a stale, inactive or violated attestation is refused.
    """

    token: str
    device: str
    numerics: NumericsProfile

    def __post_init__(self) -> None:
        if not self.numerics.enforced or self.numerics.policy != STRICT_FP32:
            raise ExecutionProfileError("an attestation carries enforced strict numerics only")


def refuse_unenforceable(
    device_kind: str, authorization: HardwareValidationAuthorization | None = None
) -> tuple[str, ...]:
    """Fail closed before any work when the device kind may not execute under identity v2.

    CUDA needs the enforced `strict-fp32@1` policy (SPEC-009 Unit 003) **and** an engineering
    hardware-validation authorization (Unit 005). Production scientific CUDA execution stays
    prohibited until G9-GPU-VALIDATION (I-6). Returns the limitations the authorization implies.
    """
    if device_kind != "cuda":
        return ()
    if (
        authorization is None
        or authorization.purpose != ENGINEERING_HARDWARE_VALIDATION
        or "cuda" not in authorization.device_kinds
    ):
        raise ExecutionProfileUnqualifiedError(
            "CUDA execution under identity version 2 requires the enforced numerical policy "
            f"{STRICT_FP32} (SPEC-009 Unit 003) and an engineering hardware-validation "
            "authorization (SPEC-009 Unit 005); production scientific CUDA execution is "
            "prohibited until G9-GPU-VALIDATION; refused before any work"
        )
    return (authorization.limitation,)


def require_qualified(
    profile: ExecutionProfile, authorization: HardwareValidationAuthorization | None = None
) -> tuple[str, ...]:
    """Fail closed unless `profile` may produce a v2 artifact; returns the limitations it implies.

    - An incomplete profile is always refused.
    - Enforced numerics exist only in `execution-profile/2`. Observed ones are never promoted.
    - CUDA additionally needs a runtime-observed, enforced profile and an engineering
      hardware-validation authorization. Synthetic profiles never authorize CUDA execution.
    - CPU and MPS are engineering validation only until G9-NUMERICS (I-5). The returned
      limitations say so.
    """
    if not profile.complete:
        raise ExecutionProfileIncompleteError(
            f"the execution profile is incomplete; unobserved: {', '.join(profile.missing)}"
        )
    n = profile.numerics
    notes: list[str] = list(refuse_unenforceable(profile.device_kind, authorization))
    if n.enforced and profile.schema_version != EXECUTION_PROFILE_SCHEMA_V2:
        raise ExecutionProfileUnqualifiedError(
            f"enforced numerics are valid only in {EXECUTION_PROFILE_SCHEMA_V2}"
        )
    if profile.device_kind == "cuda" and not (
        n.enforced and n.policy == STRICT_FP32 and profile.source is ProfileSource.RUNTIME
    ):
        raise ExecutionProfileUnqualifiedError(
            "CUDA needs a runtime-observed profile with enforced numerics"
        )
    if not n.enforced:
        notes.append(
            "numerics-unenforced: the numerical policy was observed, not enforced (SPEC-009 "
            "Unit 003 pending); engineering validation only, not for scientific use"
        )
    else:
        notes.append(
            f"numerics-enforced ({STRICT_FP32}): engineering validation only until "
            "G9-NUMERICS; equal profiles do not establish bitwise equivalence across devices"
        )
    if profile.source is ProfileSource.SYNTHETIC:
        notes.append("synthetic execution profile: produced by a test observer, tests only")
    return tuple(notes)


# --------------------------------------------------------------------------- provenance


@dataclass(frozen=True, slots=True)
class ExecutionPlacement:
    """Where one execution ran. Operational only: never part of an identity or a key."""

    device: str  # the requested device string, e.g. "cuda:1"
    physical_uuid: str | None
    pci_bus_id: str | None
    cuda_visible_devices: str | None
    hostname: str
    worker_id: str | None
    pid: int
    nvidia_driver: str | None


class ProvenanceOutcome(StrEnum):
    STARTED = "started"  # written before protected work begins (survives SIGKILL)
    CREATED = "created"
    RESUMED = "resumed"
    REUSED = "reused"
    TRAINED = "trained"
    FAILED = "failed"
    # The artifact was validated and published, but restoring the process's numerical settings
    # failed afterwards: execution integrity is intact, the process is contaminated.
    CONTAMINATED = "contaminated"


@dataclass(frozen=True, slots=True)
class ExecutionProvenance:
    """One execution's operational record, linked to the artifact identity it worked on.

    Records are append-only, one file each, so repeated executions of the same identity never
    overwrite or lose each other's provenance.
    """

    artifact_kind: str  # "embedding-store" | "mil-checkpoint"
    artifact_identity: str  # store id or experiment identity
    artifact_digest: str | None  # run identity value or checkpoint id, when known
    profile_ref: str
    placement: ExecutionPlacement
    outcome: ProvenanceOutcome
    error_code: str | None
    started_at: str
    finished_at: str
    schema_version: str = EXECUTION_PROVENANCE_SCHEMA

    def __post_init__(self) -> None:
        if self.schema_version != EXECUTION_PROVENANCE_SCHEMA:
            raise ExecutionProfileError(f"unsupported provenance schema {self.schema_version!r}")
        if self.artifact_kind not in ("embedding-store", "mil-checkpoint"):
            raise ExecutionProfileError(f"unknown artifact kind {self.artifact_kind!r}")
        coded = self.outcome in (ProvenanceOutcome.FAILED, ProvenanceOutcome.CONTAMINATED)
        if coded != (self.error_code is not None):
            raise ExecutionProfileError(
                "an error code is recorded exactly for failed and contaminated outcomes"
            )


def refuse_legacy_cuda(device: str, what: str) -> None:
    """Q-N6: new **v1** execution on CUDA is refused (fail closed). v1 CUDA numerics are
    unenforced (TF32 convolutions, no deterministic preflight, RNG not isolated). Reading and
    verifying existing v1 artifacts is unaffected. This is a deliberate legacy execution-policy
    change, approved in the SPEC-009 Unit 003 review."""
    if device.strip().partition(":")[0] == "cuda":
        raise LegacyExecutionRefusedError(
            f"new identity-version-1 {what} on CUDA ({device!r}) is refused (SPEC-009 Q-N6): "
            f"v1 CUDA numerics are unenforced; use identity version 2 with {STRICT_FP32}. "
            "Reading and verifying v1 artifacts is unaffected"
        )


def refuse_legacy_mps_mil_training(device: str) -> None:
    """F-1 (G9-NUMERICS): new **v1** MIL training on MPS is refused. On torch 2.14 MPS the v1
    float64 host conversion returns unwritten buffers, so v1 validation scores, metrics and
    checkpoint selection on MPS are unreliable. v1 CPU training, MPS embedding extraction,
    reading, verification and CPU inference are unaffected. v2 uses a correct conversion."""
    if device.strip().partition(":")[0] == "mps":
        raise LegacyExecutionRefusedError(
            f"new identity-version-1 MIL training on MPS ({device!r}) is refused (SPEC-009 F-1): "
            "v1 MPS validation scores are unreliable on this runtime; train v1 on CPU, or use "
            f"identity version 2 with {STRICT_FP32}. Reading and verifying v1 artifacts is "
            "unaffected"
        )


def physical_device(placement: ExecutionPlacement) -> str:
    """The physical execution device, for the recovery contract only (never for identity)."""
    kind = placement.device.partition(":")[0]
    if kind == "cuda":
        return f"cuda:{placement.physical_uuid}" if placement.physical_uuid else UNKNOWN
    return f"{kind}@{placement.hostname}"


# Outcomes that only a session which ran protected work can record.
_AUTHORING_OUTCOMES = frozenset(
    {
        ProvenanceOutcome.CREATED,
        ProvenanceOutcome.RESUMED,
        ProvenanceOutcome.REUSED,
        ProvenanceOutcome.TRAINED,
        ProvenanceOutcome.CONTAMINATED,
    }
)


def authoring_records(
    prior: tuple[ExecutionProvenance, ...],
) -> tuple[ExecutionProvenance, ...]:
    """The records that may have written the artifact.

    A session refused for cross-device continuation wrote nothing: neither its refusal nor the
    STARTED record it wrote before the check is evidence of authorship (finding F-2, Unit 004).
    A session is its start time and placement (host, pid, worker id, device), so a refusal can
    exclude only its own session's records, never another session's.

    If a refused session's key also carries an outcome that only protected work records
    (created, resumed, reused, trained, contaminated), the provenance is ambiguous: a session
    collision or tampered records. That fails closed instead of guessing (review O-C6).
    """
    refused = {
        (r.started_at, r.placement)
        for r in prior
        if r.error_code == CrossDeviceContinuationError.code
    }
    ambiguous = [
        r
        for r in prior
        if (r.started_at, r.placement) in refused and r.outcome in _AUTHORING_OUTCOMES
    ]
    if ambiguous:
        raise CrossDeviceContinuationError(
            f"{CONTINUATION_POLICY}: ambiguous provenance: a session refused for cross-device "
            f"continuation also records {sorted({r.outcome.value for r in ambiguous})}; "
            "continuation cannot be verified"
        )
    return tuple(r for r in prior if (r.started_at, r.placement) not in refused)


def require_same_device_continuation(
    prior: tuple[ExecutionProvenance, ...], current: ExecutionPlacement
) -> None:
    """`same-physical-device@1` (Q-N7): a partially written artifact may be continued only on
    the physical device that wrote it. Operational provenance enforces this; the scientific
    identity never binds placement. Unknown or mixed prior devices fail closed."""
    writers = authoring_records(prior)
    devices = {physical_device(r.placement) for r in writers}
    here = physical_device(current)
    if not writers:
        raise CrossDeviceContinuationError(
            f"{CONTINUATION_POLICY}: the artifact is partially written but no provenance names "
            "the device that wrote it; the physical device is unknown and continuation cannot "
            "be verified"
        )
    if UNKNOWN in devices or here == UNKNOWN:
        raise CrossDeviceContinuationError(
            f"{CONTINUATION_POLICY}: the physical device of a prior or the current execution is "
            "unknown; continuation cannot be verified"
        )
    if devices - {here}:
        raise CrossDeviceContinuationError(
            f"{CONTINUATION_POLICY}: this partially written artifact was produced on "
            f"{sorted(devices)}; continuing it on {here} is not authorized (SPEC-009 Q-N7)"
        )
