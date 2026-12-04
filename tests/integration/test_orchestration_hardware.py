"""SPEC-009 Unit 004 §11.2: orchestration hardware acceptance at 1, 2, 4, 8 and 16 GPUs (Unit 005).

They run only on an NVIDIA host with at least the stated number of GPUs, under a reviewed
engineering hardware-validation authorization named by `PATHOLOGY_AI_HW_VALIDATION_AUTHORIZATION`
and listed in the committed registry. Anywhere else they are reported as BLOCKED BY HARDWARE,
never as passed. Synthetic slides and synthetic cohorts only: no WSI and no scientific execution.
The AGDX topology (GPU count and models, disks, OS, driver, CUDA) is unconfirmed (Q-O1) and is
recorded by Unit 005 before these run.
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.cuda


def _require(gpus: int) -> None:
    from pathlib import Path

    from infrastructure.authorizations import hardware_validation_authorization

    try:
        import torch

        available = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except ModuleNotFoundError:
        available = 0
    if available < gpus:
        pytest.skip(f"BLOCKED BY HARDWARE: needs {gpus} NVIDIA GPUs ({available} available)")
    name = os.environ.get("PATHOLOGY_AI_HW_VALIDATION_AUTHORIZATION")
    if not name:
        pytest.skip("BLOCKED BY HARDWARE: no reviewed hardware-validation authorization named")
    hardware_validation_authorization(Path(__file__).resolve().parents[2], name)


def test_g1_end_to_end_strict_extraction_and_mil_with_same_gpu_sigkill_resume() -> None:
    _require(1)
    pytest.skip(
        "defined for Unit 005: strict extraction + MIL through `pathology-ai-orchestrate` on one "
        "GPU; SIGKILL mid-store resumes on the same UUID with an identical content digest; "
        "record the throughput baseline (patches/s, s/epoch) and worker start-up time (Q-O2)"
    )


@pytest.mark.multi_gpu
def test_g2_parallel_slides_are_assigned_by_uuid_and_cross_gpu_equality_is_measured() -> None:
    _require(2)
    pytest.skip(
        "defined for Unit 005: independent slides on 2 GPUs; every worker verifies its UUID "
        "(DEVICE_ASSIGNMENT_MISMATCH otherwise); the same slide on both GPUs is compared and "
        "bitwise equality is reported, never assumed (H4, I-8)"
    )


@pytest.mark.multi_gpu
def test_g4_admission_control_under_contention_with_mixed_extraction_and_mil() -> None:
    _require(4)
    pytest.skip(
        "defined for Unit 005: 4 GPUs, extraction and MIL jobs mixed, a reserve sized to admit "
        "fewer jobs than GPUs; no reservation overcommit; MIL waits for verified stores"
    )


@pytest.mark.multi_gpu
def test_g8_scheduler_fairness_and_supervisor_restart_mid_run() -> None:
    _require(8)
    pytest.skip(
        "defined for Unit 005: 8 GPUs; supervisor SIGKILL mid-run with live workers; restart "
        "adopts them (no GPU reused while its worker lives); no lost or duplicated artifacts"
    )


@pytest.mark.multi_gpu
def test_g16_full_host_throughput_disk_pressure_and_failure_injection() -> None:
    _require(16)
    pytest.skip(
        "defined for Unit 005: 16 GPUs; disk-pressure admission and STORAGE_CAPACITY stops; "
        "SIGKILL/SIGBUS/OOM injection at scale; OOM is terminal with no batch or numerics change"
    )
