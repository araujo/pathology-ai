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
    ExecutionProfileError,
    ExecutionProfileIncompleteError,
    ExecutionProfileUnqualifiedError,
)
from domain.hashing import digest, to_canonical

EXECUTION_PROFILE_SCHEMA = "pathology-ai.execution-profile/1"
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
        if self.schema_version != EXECUTION_PROFILE_SCHEMA:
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
        expected = set(CUDA_NUMERICS if cuda else ()) | set(
            TORCH_NUMERICS if "torch" in dict(self.frameworks) else ()
        )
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
        return digest({"domain": EXECUTION_PROFILE_SCHEMA, "profile": to_canonical(self)})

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


def refuse_unenforceable(device_kind: str) -> None:
    """Fail closed before any work when the device kind cannot meet its numerical contract.

    No CUDA numerical policy can be enforced until SPEC-009 Unit 003. Every CUDA v2 request is
    therefore refused before patches are read or training starts.
    """
    if device_kind == "cuda":
        raise ExecutionProfileUnqualifiedError(
            "CUDA execution under identity version 2 requires the enforced numerical policy "
            f"{STRICT_FP32} (SPEC-009 Unit 003, not implemented); refused before any work"
        )


def require_qualified(profile: ExecutionProfile) -> tuple[str, ...]:
    """Fail closed unless `profile` may produce a v2 artifact; returns the limitations it implies.

    - An incomplete profile is always refused.
    - CUDA additionally needs `numerics.status == enforced` and policy `strict-fp32@1`.
    - CPU and MPS with observed numerics are allowed for engineering validation only (review
      decision Q-A9). The returned limitations say so.
    """
    if not profile.complete:
        raise ExecutionProfileIncompleteError(
            f"the execution profile is incomplete; unobserved: {', '.join(profile.missing)}"
        )
    refuse_unenforceable(profile.device_kind)
    n = profile.numerics
    if profile.device_kind == "cuda" and not (n.enforced and n.policy == STRICT_FP32):
        raise ExecutionProfileUnqualifiedError("the CUDA numerical policy is not enforced")
    notes: list[str] = []
    if not n.enforced:
        notes.append(
            "numerics-unenforced: the numerical policy was observed, not enforced (SPEC-009 "
            "Unit 003 pending); engineering validation only, not for scientific use"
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
    CREATED = "created"
    RESUMED = "resumed"
    REUSED = "reused"
    TRAINED = "trained"
    FAILED = "failed"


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
        if (self.outcome is ProvenanceOutcome.FAILED) != (self.error_code is not None):
            raise ExecutionProfileError("an error code is recorded exactly for failed outcomes")
