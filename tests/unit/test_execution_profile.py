"""SPEC-009 Unit 002: execution profiles (canonical form, completeness, qualification)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from domain.errors import (
    ExecutionProfileError,
    ExecutionProfileIncompleteError,
    ExecutionProfileUnqualifiedError,
)
from domain.execution import (
    UNKNOWN,
    ExecutionProfile,
    NumericsProfile,
    NumericsStatus,
    ProfileSource,
    describe_profile_difference,
    refuse_unenforceable,
    require_qualified,
)
from domain.hashing import canonical_json, digest, to_canonical
from infrastructure.canonical import decode
from tests.execution_support import make_profile, with_profile
from tests.storage_support import REPO_ROOT, child_env

PINNED = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "spec009" / "goldens-v2.json").read_text()
)["profiles"]


# --------------------------------------------------------------------------- canonical form (T5)


@pytest.mark.parametrize("kind", ["cpu", "mps", "cuda"])
def test_canonical_form_and_digest_are_pinned(kind: str) -> None:
    p = make_profile(kind)
    assert canonical_json(p) == PINNED[kind]["canonical"]
    assert p.digest == PINNED[kind]["digest"] and p.ref == PINNED[kind]["ref"]


@pytest.mark.parametrize("kind", ["cpu", "mps", "cuda"])
def test_profiles_round_trip_and_reproduce_in_a_fresh_process(kind: str) -> None:
    p = make_profile(kind)
    again = decode(ExecutionProfile, json.loads(json.dumps(to_canonical(p))))
    assert again == p and again.digest == p.digest
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from tests.execution_support import make_profile; "
            "print(make_profile(sys.argv[1]).digest)",
            kind,
        ],
        cwd=REPO_ROOT,
        env=child_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == p.digest


def test_profile_digests_are_domain_separated() -> None:
    p = make_profile("cpu")
    assert p.digest != digest(p)  # never the plain canonical digest of the same fields
    assert p.digest == digest(
        {"domain": "pathology-ai.execution-profile/1", "profile": to_canonical(p)}
    )


def test_unsorted_pairs_are_refused_rather_than_silently_reordered() -> None:
    p = make_profile("cpu")
    with pytest.raises(ExecutionProfileError, match="sorted"):
        with_profile(p, frameworks=tuple(reversed(p.frameworks)))
    with pytest.raises(ExecutionProfileError, match="sorted"):
        with_profile(p, blas=(("x", "1"), ("x", "2")))


# --------------------------------------------------------------------------- field sensitivity (T3)

SENSITIVE: list[tuple[str, str, Any]] = [
    ("cuda", "accelerator_model", "NVIDIA H100 80GB HBM3"),
    ("cuda", "accelerator_model", "NVIDIA A100-PCIE-40GB"),
    ("cuda", "compute_capability", "9.0"),
    ("cuda", "nvidia_driver", "550.90.07"),
    ("cuda", "cuda_runtime", "12.1"),
    ("cuda", "cudnn", "90300"),
    ("cuda", "cublas", "12.1.3"),
    ("cuda", "frameworks", (("numpy", "2.5.4"), ("torch", "2.13.0"))),
    ("cuda", "frameworks", (("numpy", "2.4.0"), ("torch", "2.14.1"))),
    ("cpu", "accelerator_model", "Other CPU"),
    ("cpu", "isa", "arm64"),
    (
        "cpu",
        "isa_features",
        (
            ("numpy.simd_baseline", "SSE"),
            ("numpy.simd_dispatch", "AVX2"),
            ("torch.cpu_capability", "AVX2"),
        ),
    ),
    ("cpu", "blas", (("numpy", "accelerate"), ("torch", "mkl"))),
    (
        "cpu",
        "thread_config",
        (
            ("env.OMP_NUM_THREADS", "4"),
            ("torch.num_interop_threads", "8"),
            ("torch.num_threads", "8"),
        ),
    ),
    ("cpu", "os_family", "darwin"),
    ("mps", "os_version", "27.2.1 (26B140)"),
    ("mps", "os_version", "27.3 (27A100)"),
    ("mps", "accelerator_model", "Apple M3 Max"),
]


@pytest.mark.parametrize("kind,field,value", SENSITIVE)
def test_each_bound_field_alone_changes_the_profile(kind: str, field: str, value: Any) -> None:
    a = make_profile(kind)
    b = with_profile(a, **{field: value})
    assert a.digest != b.digest
    assert field in describe_profile_difference(a, b)


def test_numerics_status_and_source_are_bound() -> None:
    a = make_profile("cpu")
    assert a.digest != make_profile("cpu", enforced=True).digest
    assert a.digest != with_profile(a, source=ProfileSource.RUNTIME).digest


def test_cpu_mps_and_cuda_profiles_all_differ() -> None:
    digests = {make_profile(k).digest for k in ("cpu", "mps", "cuda")}
    assert len(digests) == 3


# --------------------------------------------------------------------------- completeness (T6)

APPLICABLE = {
    "cpu": ["isa", "accelerator_model", "os_family"],
    "mps": ["os_version", "accelerator_model", "isa"],
    "cuda": [
        "accelerator_model",
        "compute_capability",
        "cuda_runtime",
        "cudnn",
        "cublas",
        "nvidia_driver",
    ],
}


@pytest.mark.parametrize("kind,field", [(k, f) for k, fs in APPLICABLE.items() for f in fs])
def test_unknown_applicable_fields_make_the_profile_incomplete(kind: str, field: str) -> None:
    p = with_profile(make_profile(kind), **{field: UNKNOWN})
    assert not p.complete and field in p.missing
    with pytest.raises(ExecutionProfileIncompleteError, match=field):
        require_qualified(p)


@pytest.mark.parametrize(
    "field,value",
    [
        ("frameworks", (("numpy", UNKNOWN), ("torch", "2.14.1"))),
        ("blas", (("numpy", UNKNOWN), ("torch", "mkl"))),
        (
            "thread_config",
            (
                ("env.OMP_NUM_THREADS", "unset"),
                ("torch.num_interop_threads", "8"),
                ("torch.num_threads", UNKNOWN),
            ),
        ),
    ],
)
def test_unknown_pair_values_make_the_profile_incomplete(field: str, value: Any) -> None:
    p = with_profile(make_profile("cpu"), **{field: value})
    assert not p.complete
    with pytest.raises(ExecutionProfileIncompleteError):
        require_qualified(p)


def test_unknown_numerics_make_the_profile_incomplete() -> None:
    p = make_profile("cpu")
    settings = tuple(
        (k, UNKNOWN if k == "float32_matmul_precision" else v) for k, v in p.numerics.settings
    )
    q = with_profile(p, numerics=NumericsProfile(p.numerics.policy, p.numerics.status, settings))
    assert q.missing == ("numerics.float32_matmul_precision",)


def test_two_incomplete_profiles_are_never_treated_as_compatible() -> None:
    a = with_profile(make_profile("cuda"), nvidia_driver=UNKNOWN)
    b = with_profile(make_profile("cuda"), nvidia_driver=UNKNOWN)
    assert a == b  # equal as values...
    for p in (a, b):  # ...but neither may ever produce or join a v2 artifact
        with pytest.raises(ExecutionProfileIncompleteError):
            require_qualified(p)


@pytest.mark.parametrize(
    "kind,field,value",
    [
        ("cpu", "os_version", "27.2.1"),
        ("cpu", "nvidia_driver", "550"),
        ("mps", "blas", (("numpy", "accelerate"),)),
        ("mps", "compute_capability", "8.0"),
        ("cuda", "os_version", "27.2.1"),
        ("cuda", "thread_config", (("torch.num_threads", "8"),)),
        ("cpu", "frameworks", (("torch", "2.14.1"),)),  # numpy is mandatory (Q-A8)
    ],
)
def test_inapplicable_or_inconsistent_fields_are_refused(kind: str, field: str, value: Any) -> None:
    with pytest.raises(ExecutionProfileError):
        with_profile(make_profile(kind), **{field: value})


def test_missing_applicable_fields_are_refused() -> None:
    with pytest.raises(ExecutionProfileError, match="required"):
        with_profile(make_profile("cuda"), nvidia_driver=None)
    with pytest.raises(ExecutionProfileError, match="required"):
        with_profile(make_profile("mps"), os_version=None)
    with pytest.raises(ExecutionProfileError, match="required"):
        with_profile(make_profile("cpu"), thread_config=())


def test_numerics_keys_must_match_the_runtime() -> None:
    p = make_profile("cuda")
    cpu_numerics = make_profile("cpu").numerics
    with pytest.raises(ExecutionProfileError, match="numerics"):
        with_profile(p, numerics=cpu_numerics)


# --------------------------------------------------------------------------- qualification (T7)


def test_observed_numerics_cannot_claim_a_policy() -> None:
    with pytest.raises(ExecutionProfileError):
        NumericsProfile("strict-fp32@1", NumericsStatus.OBSERVED, ())
    with pytest.raises(ExecutionProfileError):
        NumericsProfile("unenforced", NumericsStatus.ENFORCED, ())


@pytest.mark.parametrize("enforced", [False, True])
def test_every_cuda_profile_is_unqualified_before_unit_003(enforced: bool) -> None:
    with pytest.raises(ExecutionProfileUnqualifiedError, match="Unit 003"):
        require_qualified(make_profile("cuda", enforced=enforced))
    with pytest.raises(ExecutionProfileUnqualifiedError):
        refuse_unenforceable("cuda")


@pytest.mark.parametrize("kind", ["cpu", "mps"])
def test_cpu_and_mps_qualify_for_engineering_validation_only(kind: str) -> None:
    notes = require_qualified(make_profile(kind))
    assert any("engineering validation only" in n for n in notes)
    assert any("synthetic execution profile" in n for n in notes)
    refuse_unenforceable(kind)


def test_unit_002_production_code_never_claims_enforcement() -> None:
    """B6, narrowed in SPEC-009 Unit 003 (spec 009-003 §7): only the domain and the numerical
    context (`plugins/models/numerics.py`) may produce `enforced` numerics. Other code may
    select the policy by name, but never construct an enforced status."""
    allowed = {"domain/execution.py", "plugins/models/numerics.py"}
    offenders = []
    for path in REPO_ROOT.glob("*/**/*.py"):
        rel = str(path.relative_to(REPO_ROOT))
        if path.relative_to(REPO_ROOT).parts[0] in ("tests", ".venv", "projects") or rel in allowed:
            continue
        if re.search(r"NumericsStatus\.ENFORCED", path.read_text(encoding="utf-8")):
            offenders.append(rel)
    assert offenders == []
