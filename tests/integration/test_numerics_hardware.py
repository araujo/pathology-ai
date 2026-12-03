"""SPEC-009 Unit 003: NVIDIA hardware tests H1–H8 (spec 009-003 §11), for Unit 005.

They run only on NVIDIA hardware, under a reviewed engineering hardware-validation authorization
(Q-N1) named by `PATHOLOGY_AI_HW_VALIDATION_AUTHORIZATION`, which must be listed in the
committed registry. Anywhere else they are reported as BLOCKED BY HARDWARE, never as passed.
They use synthetic tiles and synthetic cohorts only: no WSI, and no scientific execution.

- **Bitwise:** byte-identical outputs (content digest or SHA-256). Required for repeated runs on
  the same device under the same profile.
- **Tolerance:** bounded difference. Only across device kinds (CUDA vs CPU); the initial bounds
  are calibrated and recorded in Unit 005.
- **Cross-GPU equality (H4):** measured and reported, never assumed (I-8). It decides Q-N7.
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.cuda
# Proposed initial tolerances for H1 (CUDA strict vs CPU), to be calibrated in Unit 005.
REL_L2_MEDIAN, REL_L2_MAX, MIN_COSINE = 1e-5, 1e-4, 0.99999


def _authorization() -> object:
    from pathlib import Path

    from infrastructure.authorizations import hardware_validation_authorization

    name = os.environ.get("PATHOLOGY_AI_HW_VALIDATION_AUTHORIZATION")
    if not name:
        pytest.skip("BLOCKED BY HARDWARE: no reviewed hardware-validation authorization named")
    return hardware_validation_authorization(Path(__file__).resolve().parents[2], name)


def test_h1_uni_cuda_strict_matches_cpu_within_tolerance() -> None:
    _authorization()
    pytest.skip("defined for Unit 005: strict UNI CUDA vs CPU on synthetic tiles; report TF32 too")


def test_h2_repeated_uni_extraction_same_gpu_is_bitwise() -> None:
    _authorization()
    pytest.skip("defined for Unit 005: two strict runs on cuda:0, equal content digests")


def test_h3_repeated_mil_training_same_gpu_is_bitwise() -> None:
    _authorization()
    pytest.skip("defined for Unit 005: two strict trainings on cuda:0, equal weights SHA-256")


@pytest.mark.multi_gpu
def test_h4_equivalent_gpus_are_measured_not_assumed() -> None:
    _authorization()
    pytest.skip("defined for Unit 005: cuda:0 vs cuda:1 (same profile); report bitwise equality")


def test_h5_cuda_rng_isolation_and_unrelated_devices() -> None:
    _authorization()
    pytest.skip("defined for Unit 005: R1–R4 on cuda:i; cuda:j generator untouched")


def test_h6_deterministic_preflight_on_a_real_context() -> None:
    _authorization()
    pytest.skip("defined for Unit 005: missing/invalid CUBLAS_WORKSPACE_CONFIG in fresh workers")


def test_h7_sigkill_during_strict_cuda_extraction_resumes_bitwise() -> None:
    _authorization()
    pytest.skip("defined for Unit 005: K1 on CUDA, same physical GPU, identical content digest")


def test_h8_performance_of_strict_and_deterministic_execution() -> None:
    _authorization()
    pytest.skip(
        "defined for Unit 005: embedding/training throughput, peak accelerator and host memory, "
        "strict FP32, deterministic and SDPA-math overheads (measured; no thresholds, Q-N8)"
    )
