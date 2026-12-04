"""The executable hardware-validation harness of SPEC-009 Unit 005 (Unit 005-A, work package C).

Every NVIDIA test (B01–B17, V01–V15) is declared once in `CATALOG`: originating requirement,
hardware prerequisites, input fixtures, the campaign operation it needs, resource limits, expected
result, numerical acceptance criterion, evidence file and failure classification. The catalog is
the traceability matrix (report §6); `tests/unit/test_hardware_catalog.py` keeps it complete.

`gate(test_id)` runs first in every hardware test. Four outcomes are kept apart (C-A5):
1. `BLOCKED BY HARDWARE` (skip): missing GPUs, a homogeneous host where different models are
   needed, or not the Linux target host.
2. `BLOCKED BY AUTHORIZATION` (skip): no authorization named. Nothing may run.
3. `BLOCKED BY DEPLOYMENT PREREQUISITES` (skip): no evidence directory or redaction salt, no second
   OS account or shared namespace (V09–V11), no operator-provided UNI checkpoint.
4. **FAILED**: a named authorization that does not resolve in the committed registry, has no
   campaign binding, is outside its window, or does not permit the operation, the devices, the code
   revision or the declared resources; and any limit exceeded at run time. A skip or a failure is
   never a hardware validation result.

**Campaign limits are enforced, not recorded** (`budget.json` in the evidence directory):
- before a test: cumulative GPU-seconds, slides, patches and storage plus the test's declared
  maxima must fit the campaign limits, and its patches per slide must not exceed the campaign's;
- during it: every scenario subprocess and every stage drive gets a hard timeout from the test's
  remaining GPU-time allowance (killed when it runs out);
- after it: slides, patches and bytes actually written under the test's work directory (stores and
  arrays found there) and the GPU time used are measured, charged to the ledger, and the test
  fails if any exceeds its declared maximum.

CUDA work itself runs in fresh interpreters (`tests.hardware_scenarios`), one workload per process
as in production, with `CUDA_VISIBLE_DEVICES=<GPU UUID>`, `CUBLAS_WORKSPACE_CONFIG` and
`NVIDIA_TF32_OVERRIDE=0` set before CUDA starts.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
AUTH_ENV = "PATHOLOGY_AI_HW_VALIDATION_AUTHORIZATION"
EVIDENCE_ENV = "PATHOLOGY_AI_HW_EVIDENCE_DIR"
SALT_ENV = "PATHOLOGY_AI_HW_REDACTION_SALT"
UNI_ENV = "PATHOLOGY_AI_UNI_CHECKPOINT"
SVS_FIXTURE_ENV = "PATHOLOGY_AI_WSI_FIXTURE_SVS"
SECOND_USER_ENV = "PATHOLOGY_AI_HW_SECOND_USER"
SHARED_NAMESPACE_ENV = "PATHOLOGY_AI_HW_SHARED_NAMESPACE"
CUBLAS = ":4096:8"

# Failure classification (report §6). A FINDING stops the campaign (TASK-009-005 §6).
FINDING_BITWISE = "FINDING-BITWISE"  # a bitwise item differs
FINDING_TOLERANCE = "FINDING-TOLERANCE"  # a tolerance bound is exceeded (never auto-calibrated)
FINDING_BEHAVIOUR = "FINDING-BEHAVIOUR"  # a refusal, state or event differs from the contract
FINDING_INTEGRITY = "FINDING-INTEGRITY"  # an artifact failed verification
FINDING_COORDINATION = "FINDING-COORDINATION"  # coordination was bypassed (overlap, reuse)
ENVIRONMENT = "ENVIRONMENT"  # a prerequisite vanished mid-test (driver, disk); rerun after fix
AUTHORIZATION = "AUTHORIZATION"  # the campaign binding refuses the run
BUDGET = "BUDGET"  # the campaign's GPU-hour budget would be exceeded


@dataclass(frozen=True)
class Limits:
    max_patches: int  # patches (tiles or rows) the test may produce in total
    gpu_seconds: int  # GPU-seconds the test may use (wall time x GPUs); enforced as a timeout
    storage_mib: int  # bytes the test may write under its work directory
    max_slides: int = 8  # stores the test may create (synthetic or fixture slides)
    patches_per_slide: int = 1024  # the largest slide the test extracts


@dataclass(frozen=True)
class HardwareTest:
    test_id: str
    nodeid: str
    requirement: str
    gpus: int
    models: str  # "any" | "identical" | "different"
    fixtures: tuple[str, ...]
    operation: str
    limits: Limits
    expected: str
    acceptance: str
    evidence: str
    failures: tuple[str, ...]
    linux: bool = False
    os_users: int = 1
    checkpoint: bool = False  # needs the real UNI checkpoint


def _t(test_id: str, nodeid: str, requirement: str, gpus: int, **kw: Any) -> HardwareTest:
    if kw.get("operation") == "orchestration":  # K slides per GPU, controls and fault jobs
        from dataclasses import replace

        kw["limits"] = replace(kw["limits"], max_slides=2 * 4 * max(1, gpus) + 8)
    return HardwareTest(test_id=test_id, nodeid=nodeid, requirement=requirement, gpus=gpus, **kw)


NUM = "tests/integration/test_numerics_hardware.py"
ORC = "tests/integration/test_orchestration_hardware.py"
IDN = "tests/integration/test_identity_v2_hardware.py"
VAL = "tests/integration/test_hardware_validation.py"
SYNTH_TILES = "synthetic-tiles/1 (seeded 224x224 RGB, texture + flat)"
SYNTH_SLIDE = "synthetic-slide/1 (tests.embedding_support.tissue_slide)"
SYNTH_FILES = "synthetic-slide-file/1 (tests.orchestration_support.write_slide)"
SYNTH_COHORT = "synthetic-cohort/1 (tests.mil_support.cohort, exact@2 stores)"
FIXTURE_CKPT = "torch-fixture checkpoint (generated per run; random weights)"
UNI = "UNI mass100k.b55a5ec (sha256 56ef09b4…, operator-provided)"
BEH = (FINDING_BEHAVIOUR, ENVIRONMENT)

CATALOG: dict[str, HardwareTest] = {
    t.test_id: t
    for t in (
        _t(
            "B01",
            "tests/unit/test_torch_encoders.py::test_cuda_inference_matches_cpu_within_tolerance",
            "SPEC-006 AC-012, re-expressed under strict-fp32@1 v2 (Q-V3); Q-N6",
            1,
            models="any",
            fixtures=(SYNTH_TILES, FIXTURE_CKPT),
            operation="fixture-encoder-inference",
            limits=Limits(256, 600, 64),
            expected="strict CUDA fixture-encoder output equals strict CPU output within "
            "atol 1e-4; peak device bytes > 0; new v1 CUDA extraction still refused",
            acceptance="max |cuda - cpu| <= 1e-4 (SPEC-006 AC-012 bound, unchanged)",
            evidence="B01-fixture-cuda-vs-cpu.json",
            failures=(FINDING_TOLERANCE, *BEH),
        ),
        _t(
            "B02",
            f"{IDN}::test_real_cuda_profile_is_completely_observed",
            "Unit 002 T16; I-1, I-2",
            1,
            models="any",
            fixtures=(),
            operation="runtime-inventory",
            limits=Limits(0, 300, 1),
            expected="complete observed profile (model, capability, CUDA, cuDNN, cuBLAS, "
            "driver) and physical UUID; the observed profile is refused by require_qualified",
            acceptance="behaviour",
            evidence="B02-profile.json",
            failures=BEH,
        ),
        _t(
            "B03",
            f"{IDN}::test_two_identical_gpus_share_one_profile",
            "Unit 002 acceptance; ADR-009A; Q9, Q10",
            2,
            models="identical",
            fixtures=(),
            operation="runtime-inventory",
            limits=Limits(0, 600, 1),
            expected="an identical pair: equal profile digests, distinct physical UUIDs",
            acceptance="behaviour",
            evidence="B03-identical-pair.json",
            failures=BEH,
        ),
        _t(
            "B04",
            f"{IDN}::test_different_gpu_models_never_share_a_profile",
            "ADR-009A; Q10; exact@2; Q-V4",
            2,
            models="different",
            fixtures=(),
            operation="runtime-inventory",
            limits=Limits(0, 600, 1),
            expected="a differing pair: different profile digests",
            acceptance="behaviour",
            evidence="B04-different-pair.json",
            failures=BEH,
        ),
        _t(
            "B05",
            f"{NUM}::test_h1_uni_cuda_strict_matches_cpu_within_tolerance",
            "Unit 003 H1; N-1, N-2; Q-V5",
            1,
            models="any",
            fixtures=(SYNTH_TILES, UNI),
            operation="uni-inference",
            limits=Limits(1024, 3600, 64),
            expected="strict CUDA UNI vs strict CPU UNI on identical tiles; the TF32-allowed "
            "deviation reported alongside (measurement only, never an artifact)",
            acceptance="per-row relative L2: median <= 1e-5 and max <= 1e-4; cosine >= 0.99999 "
            "(proposed H1 bounds, unchanged; full distribution recorded)",
            evidence="B05-H1-distribution.json",
            failures=(FINDING_TOLERANCE, *BEH),
            checkpoint=True,
        ),
        _t(
            "B06",
            f"{NUM}::test_h2_repeated_uni_extraction_same_gpu_is_bitwise",
            "Unit 003 H2; N-1",
            1,
            models="any",
            fixtures=(SYNTH_SLIDE, UNI),
            operation="uni-inference",
            limits=Limits(1024, 3600, 64),
            expected="two strict v2 UNI extractions on one GPU UUID: equal store ids and content "
            "digests; embeddings 1024-d float32, finite",
            acceptance="bitwise (content digest)",
            evidence="B06-H2-repeat.json",
            failures=(FINDING_BITWISE, *BEH),
            checkpoint=True,
        ),
        _t(
            "B07",
            f"{NUM}::test_h3_repeated_mil_training_same_gpu_is_bitwise",
            "Unit 003 H3; N-1",
            1,
            models="any",
            fixtures=(SYNTH_COHORT,),
            operation="mil-training-synthetic",
            limits=Limits(0, 1800, 64),
            expected="two strict v2 MIL trainings on one GPU: equal weights SHA-256 and "
            "validation-score digests",
            acceptance="bitwise (SHA-256)",
            evidence="B07-H3-repeat.json",
            failures=(FINDING_BITWISE, *BEH),
        ),
        _t(
            "B08",
            f"{NUM}::test_h4_equivalent_gpus_are_measured_not_assumed",
            "Unit 003 H4; I-8; Q-N7; Q-V6",
            2,
            models="identical",
            fixtures=(SYNTH_TILES, SYNTH_COHORT, FIXTURE_CKPT),
            operation="fixture-encoder-inference",
            limits=Limits(2048, 3600, 64),
            expected="the same inputs on two GPUs with equal profiles; bitwise equality "
            "REPORTED either way (UNI too when the checkpoint is provided)",
            acceptance="measured (no threshold; never assumed)",
            evidence="B08-H4-cross-gpu.json",
            failures=BEH,
        ),
        _t(
            "B09",
            f"{NUM}::test_h5_cuda_rng_isolation_and_unrelated_devices",
            "Unit 003 H5; R1–R4 on CUDA",
            1,
            models="any",
            fixtures=(),
            operation="mil-training-synthetic",
            limits=Limits(0, 900, 1),
            expected="solo, interleaved and disturbed v2 models give identical weights; external "
            "CPU and CUDA generator states restored; with 2 GPUs cuda:1 untouched",
            acceptance="bitwise",
            evidence="B09-H5-rng.json",
            failures=(FINDING_BITWISE, *BEH),
        ),
        _t(
            "B10",
            f"{NUM}::test_h6_deterministic_preflight_on_a_real_context",
            "Unit 003 H6; P1, P2; G7",
            1,
            models="any",
            fixtures=(),
            operation="fixture-encoder-inference",
            limits=Limits(0, 900, 1),
            expected="fresh workers without, with an invalid, or with a changed "
            "CUBLAS_WORKSPACE_CONFIG: NUMERICAL_PREFLIGHT; a nondeterministic op: "
            "NONDETERMINISTIC_OPERATION; no fallback; a contaminated worker is refused",
            acceptance="typed errors",
            evidence="B10-H6-preflight.json",
            failures=BEH,
        ),
        _t(
            "B11",
            f"{NUM}::test_h7_sigkill_during_strict_cuda_extraction_resumes_bitwise",
            "Unit 003 H7; Unit 001 K1 on CUDA",
            1,
            models="any",
            fixtures=(SYNTH_SLIDE, UNI),
            operation="uni-inference",
            limits=Limits(1024, 3600, 64),
            expected="SIGKILL mid-store, resume on the same GPU UUID: content digest equals "
            "the uninterrupted run",
            acceptance="bitwise (content digest)",
            evidence="B11-H7-kill-resume.json",
            failures=(FINDING_BITWISE, FINDING_INTEGRITY, *BEH),
            checkpoint=True,
        ),
        _t(
            "B12",
            f"{NUM}::test_h8_performance_of_strict_and_deterministic_execution",
            "Unit 003 H8; Q-N8; Q12; Q-V14",
            1,
            models="any",
            fixtures=(SYNTH_TILES, UNI),
            operation="performance-measurement",
            limits=Limits(4096, 3600, 64),
            expected="throughput, peak VRAM and host memory: strict + deterministic + SDPA "
            "math vs default (TF32, benchmark); measurement-only runs publish nothing",
            acceptance="measured (no threshold)",
            evidence="B12-H8-performance.json",
            failures=(ENVIRONMENT,),
            checkpoint=True,
        ),
        _t(
            "B13",
            f"{ORC}::test_g1_end_to_end_strict_extraction_and_mil_with_same_gpu_sigkill_resume",
            "Unit 004 §11.2 (1 GPU); O17; Q-O2",
            1,
            models="any",
            fixtures=(SYNTH_FILES, SYNTH_COHORT, FIXTURE_CKPT),
            operation="orchestration",
            limits=Limits(4096, 3600, 512),
            expected="orchestrated strict extraction + MIL on one GPU; SIGKILL resumes on the "
            "same UUID with the uninterrupted digest; stage-1 metrics recorded",
            acceptance="bitwise (content digest) + measurements",
            evidence="B13-G1-stage1.json",
            failures=(FINDING_BITWISE, FINDING_INTEGRITY, *BEH),
        ),
        _t(
            "B14",
            f"{ORC}::test_g2_parallel_slides_are_assigned_by_uuid_and_cross_gpu_equality_is_measured",
            "Unit 004 §11.2 (2 GPUs); H4",
            2,
            models="identical",
            fixtures=(SYNTH_FILES, FIXTURE_CKPT),
            operation="orchestration",
            limits=Limits(8192, 3600, 1024),
            expected="independent slides on 2 GPUs, each worker verifies its UUID; the same "
            "slide on both GPUs compared and reported; stage-2 metrics",
            acceptance="behaviour + measured equality",
            evidence="B14-G2-stage2.json",
            failures=(FINDING_COORDINATION, *BEH),
        ),
        _t(
            "B15",
            f"{ORC}::test_g4_admission_control_under_contention_with_mixed_extraction_and_mil",
            "Unit 004 §11.2 (4 GPUs); S-6",
            4,
            models="any",
            fixtures=(SYNTH_FILES, SYNTH_COHORT, FIXTURE_CKPT),
            operation="orchestration",
            limits=Limits(16384, 7200, 2048),
            expected="a reserve that admits fewer jobs than GPUs: no reservation overcommit; MIL "
            "waits for verified stores; one SIGKILL and one disk-pressure stop recovered",
            acceptance="behaviour",
            evidence="B15-G4-stage4.json",
            failures=(FINDING_COORDINATION, FINDING_INTEGRITY, *BEH),
        ),
        _t(
            "B16",
            f"{ORC}::test_g8_scheduler_fairness_and_supervisor_restart_mid_run",
            "Unit 004 §11.2 (8 GPUs)",
            8,
            models="any",
            fixtures=(SYNTH_FILES, FIXTURE_CKPT),
            operation="orchestration",
            limits=Limits(32768, 14400, 4096),
            expected="supervisor SIGKILL mid-run with live workers; restart adopts them, no GPU "
            "reused while its worker lives, no lost or duplicated artifacts; reconciliation time",
            acceptance="behaviour + measurements",
            evidence="B16-G8-stage8.json",
            failures=(FINDING_COORDINATION, FINDING_INTEGRITY, *BEH),
        ),
        _t(
            "B17",
            f"{ORC}::test_g16_full_host_throughput_disk_pressure_and_failure_injection",
            "Unit 004 §11.2 (16 GPUs)",
            16,
            models="any",
            fixtures=(SYNTH_FILES, FIXTURE_CKPT),
            operation="orchestration",
            limits=Limits(65536, 28800, 8192),
            expected="disk-pressure STORAGE_CAPACITY stops; SIGKILL, SIGBUS and OOM injection at "
            "scale; OOM terminal with no batch or numerics change; stage-16 metrics",
            acceptance="behaviour + measurements",
            evidence="B17-G16-stage16.json",
            failures=(FINDING_COORDINATION, FINDING_INTEGRITY, *BEH),
        ),
        _t(
            "V01",
            f"{VAL}::test_v01_physical_gpu_assignment_and_invalid_device_refusal",
            "N-12; spec 009-005 §6.1 (CUDA device validation)",
            1,
            models="any",
            fixtures=(),
            operation="orchestration",
            limits=Limits(0, 600, 1),
            expected="the assigned UUID verifies; another UUID, an unknown UUID, several visible "
            "devices or none: DEVICE_ASSIGNMENT_MISMATCH before any work",
            acceptance="typed errors",
            evidence="V01-assignment.json",
            failures=BEH,
        ),
        _t(
            "V02",
            f"{VAL}::test_v02_strict_runtime_profile_is_enforced_and_read_back",
            "ADR-009B; N4 on CUDA",
            1,
            models="any",
            fixtures=(),
            operation="runtime-inventory",
            limits=Limits(0, 600, 1),
            expected="every controlled setting read back as targeted (TF32 off, deterministic "
            "on, SDPA math only, cudnn benchmark off); attestation enforced; a conflicting "
            "external setter is a sticky violation",
            acceptance="behaviour",
            evidence="V02-enforcement.json",
            failures=BEH,
        ),
        _t(
            "V03",
            f"{VAL}::test_v03_tf32_is_disabled_and_verified_numerically",
            "N-2; spec 009-005 §6.1",
            1,
            models="any",
            fixtures=(SYNTH_TILES,),
            operation="fixture-encoder-inference",
            limits=Limits(0, 600, 1),
            expected="matmul and conv probes equal FP64 within the FP32 bound under strict, and "
            "deviate measurably with TF32 allowed (on TF32-capable GPUs)",
            acceptance="strict rel. error <= 1e-5; TF32 deviation reported (> strict on sm>=80)",
            evidence="V03-tf32.json",
            failures=(FINDING_TOLERANCE, *BEH),
        ),
        _t(
            "V04",
            f"{VAL}::test_v04_incompatible_profiles_are_refused",
            "exact@2; ADR-009A; Q-V4",
            1,
            models="any",
            fixtures=(SYNTH_SLIDE, FIXTURE_CKPT),
            operation="fixture-encoder-inference",
            limits=Limits(256, 1200, 64),
            expected="a CPU store and a CUDA store cannot be mixed (EMBEDDING_INCOMPATIBLE); with "
            "two GPU models, model A and model B stores cannot be mixed either",
            acceptance="typed refusal",
            evidence="V04-incompatible.json",
            failures=BEH,
        ),
        _t(
            "V05",
            f"{VAL}::test_v05_duplicate_mil_experiment_trains_once",
            "Unit 004 duplicate detection; spec 009-005 §6.4",
            2,
            models="identical",
            fixtures=(SYNTH_FILES, SYNTH_COHORT, FIXTURE_CKPT),
            operation="orchestration",
            limits=Limits(4096, 3600, 512),
            expected="the same experiment in two ledgers on two GPUs: exactly one trains, the "
            "other is EXPERIMENT_BUSY then reuses; one checkpoint",
            acceptance="behaviour",
            evidence="V05-duplicate-mil.json",
            failures=(FINDING_COORDINATION, *BEH),
        ),
        _t(
            "V06",
            f"{VAL}::test_v06_worker_termination_and_resume",
            "Unit 004 cancellation; O-C2",
            1,
            models="any",
            fixtures=(SYNTH_FILES, FIXTURE_CKPT),
            operation="orchestration",
            limits=Limits(2048, 1800, 256),
            expected="cooperative SIGTERM at a chunk boundary, resumed by the next generation; "
            "forced kill after grace; the GPU lock is freed only after the worker exited",
            acceptance="behaviour + bitwise resume",
            evidence="V06-termination.json",
            failures=(FINDING_COORDINATION, FINDING_BITWISE, *BEH),
        ),
        _t(
            "V07",
            f"{VAL}::test_v07_same_physical_device_continuation",
            "Q-N7 same-physical-device@1; N-7",
            2,
            models="identical",
            fixtures=(SYNTH_FILES, FIXTURE_CKPT),
            operation="orchestration",
            limits=Limits(2048, 1800, 256),
            expected="a partial store from GPU a with only GPU b managed: BLOCKED "
            "(pinned-device-unavailable), never dispatched to b; with a back: bitwise resume",
            acceptance="behaviour + bitwise",
            evidence="V07-continuation.json",
            failures=(FINDING_COORDINATION, FINDING_BITWISE, *BEH),
        ),
        _t(
            "V08",
            f"{VAL}::test_v08_supervisor_crash_and_reconciliation",
            "B16 scenario at 2 GPUs",
            2,
            models="any",
            fixtures=(SYNTH_FILES, FIXTURE_CKPT),
            operation="orchestration",
            limits=Limits(4096, 3600, 512),
            expected="supervisor SIGKILL with live workers on 2 GPUs; restart adopts them, never "
            "reuses their GPUs while alive; no lost or duplicated artifacts",
            acceptance="behaviour",
            evidence="V08-supervisor-crash.json",
            failures=(FINDING_COORDINATION, FINDING_INTEGRITY, *BEH),
        ),
        _t(
            "V09",
            f"{VAL}::test_v09_two_os_users_share_one_gpu_namespace",
            "O-C4, O-G2",
            1,
            models="any",
            fixtures=(SYNTH_FILES, FIXTURE_CKPT),
            operation="orchestration",
            limits=Limits(2048, 1800, 256),
            expected="two OS users, one shared namespace (2770, setgid), two ledgers, one GPU: "
            "serialized (device-busy-elsewhere), never concurrent",
            acceptance="behaviour",
            evidence="V09-multi-user-gpu.json",
            failures=(FINDING_COORDINATION, *BEH),
            linux=True,
            os_users=2,
        ),
        _t(
            "V10",
            f"{VAL}::test_v10_private_namespaces_do_not_coordinate",
            "O-G2 (negative documentation)",
            1,
            models="any",
            fixtures=(SYNTH_FILES, FIXTURE_CKPT),
            operation="orchestration",
            limits=Limits(2048, 1800, 256),
            expected="each user in private mode on the same GPU: not coordinated (the documented "
            "O-G2 warning); recorded, no claim beyond it",
            acceptance="observation",
            evidence="V10-private-namespaces.json",
            failures=(ENVIRONMENT,),
            linux=True,
            os_users=2,
        ),
        _t(
            "V11",
            f"{VAL}::test_v11_storage_admission_across_ledgers_and_users",
            "O-C5, O-G2",
            1,
            models="any",
            fixtures=(SYNTH_FILES, FIXTURE_CKPT),
            operation="orchestration",
            limits=Limits(2048, 1800, 256),
            expected="pool owned by ledger A: B sees storage-pool-owned-elsewhere while A's "
            "workers write, takes over after; lock files stay 0660 in the namespace group",
            acceptance="behaviour",
            evidence="V11-storage-admission.json",
            failures=(FINDING_COORDINATION, *BEH),
            linux=True,
            os_users=2,
        ),
        _t(
            "V12",
            f"{VAL}::test_v12_timeout_and_cancellation_under_load",
            "O-C2, O-G3 under load",
            2,
            models="any",
            fixtures=(SYNTH_FILES, FIXTURE_CKPT),
            operation="orchestration",
            limits=Limits(4096, 3600, 512),
            expected="every GPU busy plus host load: wall-time expiry and user cancellation on "
            "CUDA workers (barrier harness) distinguished; SIGKILL after grace; resources follow "
            "termination",
            acceptance="behaviour",
            evidence="V12-timeout-under-load.json",
            failures=(FINDING_COORDINATION, *BEH),
        ),
        _t(
            "V13",
            f"{VAL}::test_v13_linux_pidfd_signalling_and_pid_reuse",
            "O-G4",
            1,
            models="any",
            fixtures=(SYNTH_FILES, FIXTURE_CKPT),
            operation="orchestration",
            limits=Limits(1024, 1200, 128),
            expected="the supervisor signals through pidfd on Linux; an attempt whose pid "
            "identity cannot be verified gets ownership-unknown and no signal; method recorded",
            acceptance="behaviour",
            evidence="V13-pidfd.json",
            failures=BEH,
            linux=True,
        ),
        _t(
            "V14",
            f"{VAL}::test_v14_linux_certification_prerequisites",
            "S-1",
            0,
            models="any",
            fixtures=(),
            operation="runtime-inventory",
            limits=Limits(0, 0, 5120),
            expected="run root on local ext4/xfs, kernel >= 5.3 (pidfd), descriptor source "
            "binding available; then the full suite, stress (100 trials) and hard-kill (runbook "
            "§7 step 1) pass on that filesystem",
            acceptance="suite results as on macOS",
            evidence="V14-linux-certification.json",
            failures=(FINDING_BEHAVIOUR, ENVIRONMENT),
            linux=True,
        ),
        _t(
            "V15",
            f"{VAL}::test_v15_source_path_swap_on_the_target_host",
            "O-G5 residual (Q-V10); TASK-009-005-A A02–A05",
            0,
            models="any",
            fixtures=(SYNTH_FILES,),
            operation="runtime-inventory",
            limits=Limits(0, 0, 64),
            expected="on the target filesystem: the descriptor binding serves only the verified "
            "inode; path swap, symlink substitution and in-place writes are refused "
            "(JOB_INPUT_INTEGRITY)",
            acceptance="behaviour",
            evidence="V15-source-binding.json",
            failures=(FINDING_INTEGRITY, *BEH),
            linux=True,
        ),
    )
}


# --------------------------------------------------------------------------- devices


@dataclass(frozen=True)
class Gpu:
    index: int
    uuid: str
    name: str


def visible_gpus() -> tuple[Gpu, ...]:
    """GPUs from `nvidia-smi` (no CUDA context is created). Empty without NVIDIA tools."""
    from infrastructure.gpu_inventory import query_gpus

    try:
        return tuple(Gpu(d.index, d.uuid, d.name) for d in query_gpus())
    except Exception:  # noqa: BLE001 - no driver, no tool: no GPU
        return ()


def pick(gpus: Sequence[Gpu], count: int, models: str) -> tuple[Gpu, ...] | None:
    """`count` GPUs satisfying `models` ("any", "identical", "different"), or None."""
    if count == 0:
        return ()
    if models == "different":
        by_model: dict[str, Gpu] = {}
        for g in gpus:
            by_model.setdefault(g.name, g)
        return tuple(list(by_model.values())[:2]) if len(by_model) >= 2 else None
    if models == "identical":
        groups: dict[str, list[Gpu]] = {}
        for g in gpus:
            groups.setdefault(g.name, []).append(g)
        best = max(groups.values(), key=len, default=[])
        return tuple(best[:count]) if len(best) >= count else None
    return tuple(gpus[:count]) if len(gpus) >= count else None


def redact(value: str) -> str:
    """A salted short hash (spec 009-005 §10, Q-V8); the mapping stays with the operator."""
    salt = os.environ.get(SALT_ENV, "")
    return "h:" + hashlib.sha256((salt + value).encode()).hexdigest()[:8]


# --------------------------------------------------------------------------- the gate


@dataclass
class Session:
    """One authorized hardware test: its devices, campaign and evidence."""

    spec: HardwareTest
    gpus: tuple[Gpu, ...]
    authorization: str
    campaign: Any
    evidence_dir: Path
    started: float = field(default_factory=time.time)
    records: dict[str, Any] = field(default_factory=dict)
    workdirs: list[Path] = field(default_factory=list)

    def include(self, path: Path) -> None:
        """Account what the test writes under `path` too (for example a shared run area)."""
        self.workdirs.append(Path(path))

    def record(self, **fields: Any) -> None:
        self.records.update(fields)

    def uuids(self) -> tuple[str, ...]:
        return tuple(g.uuid for g in self.gpus)

    def write(self, outcome: str) -> Path:
        doc = {
            "test_id": self.spec.test_id,
            "nodeid": self.spec.nodeid,
            "requirement": self.spec.requirement,
            "authorization": self.authorization,
            "campaign": self.campaign.campaign_id,
            "code_revision": self.campaign.code_revision,
            "outcome": outcome,
            "wall_seconds": round(time.time() - self.started, 3),
            "gpus": [{"slot": g.index, "uuid": redact(g.uuid), "model": g.name} for g in self.gpus],
            "environment": environment_summary(),
            "acceptance": self.spec.acceptance,
            "results": self.records,
        }
        text = json.dumps(doc, indent=1, sort_keys=True, default=str)
        assert_redacted(text)
        path = self.evidence_dir / self.spec.evidence
        path.write_text(text + "\n")
        return path


def environment_summary() -> dict[str, Any]:
    import platform

    out: dict[str, Any] = {
        "os": platform.system(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "host": "host-A",
    }
    try:
        import torch

        out.update(
            torch=torch.__version__,
            cuda_build=torch.version.cuda,
        )
    except ModuleNotFoundError:
        pass
    for key in ("CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE", "PATHOLOGY_AI_STRESS_TRIALS"):
        out[key] = os.environ.get(key)
    return out


def assert_redacted(text: str) -> None:
    """Evidence never carries host names, home paths, user names or raw GPU UUIDs."""
    forbidden = [socket.gethostname(), str(Path.home()), os.environ.get("USER", "\0")]
    forbidden += [g.uuid for g in visible_gpus()]
    for token in forbidden:
        if token and token != "\0" and token in text:
            raise AssertionError("unredacted host-specific value in hardware evidence")


def _revision() -> tuple[str, bool]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    head = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain", "--untracked-files=no", "--", ".", ":!.claude")
    return head, not dirty


USAGE = ("gpu_seconds", "patches", "slides", "storage_mib")
_ACTIVE: list[Session] = []


def _budget(evidence: Path) -> dict[str, dict[str, float]]:
    """{test id: {gpu_seconds, patches, slides, storage_mib}} charged so far in the campaign."""
    path = evidence / "budget.json"
    return json.loads(path.read_text()) if path.exists() else {}


def used_totals(evidence: Path) -> dict[str, float]:
    ledger = _budget(evidence)
    return {k: sum(float(v.get(k, 0.0)) for v in ledger.values()) for k in USAGE}


def charge(session: Session, usage: Mapping[str, float]) -> None:
    ledger = _budget(session.evidence_dir)
    entry = ledger.setdefault(session.spec.test_id, {})
    for k in USAGE:
        entry[k] = entry.get(k, 0.0) + float(usage.get(k, 0.0))
    (session.evidence_dir / "budget.json").write_text(json.dumps(ledger, indent=1, sort_keys=True))


def account(workdir: Path | None) -> dict[str, float]:
    """What a test actually produced under its work directory: extracted slides (embedding
    stores) and patches (their rows, plus loose `.npy` tile arrays), and allocated bytes.
    Synthetic MIL bags (`synthetic-mil-bag` stores) are counted apart: they are generated
    inputs, not extracted slides."""
    out = {"patches": 0.0, "slides": 0.0, "storage_mib": 0.0, "synthetic_bags": 0.0}
    if workdir is None or not Path(workdir).exists():
        return out
    stores = set()
    for header in Path(workdir).rglob("pai-emb-*/header.json"):
        store = header.parent
        stores.add(store)
        try:
            body = json.loads(header.read_text())["body"]
            encoder = str(body["identity"]["encoder"]["component"]["name"])
            rows = int(np.load(store / "embeddings.npy", mmap_mode="r").shape[0])
        except Exception:  # noqa: BLE001 - an unreadable store still counts as a slide
            encoder, rows = "unknown", 0
        if encoder.startswith("synthetic"):
            out["synthetic_bags"] += 1
        else:
            out["slides"] += 1
            out["patches"] += rows
    allocated = 0
    for path in Path(workdir).rglob("*"):
        try:
            allocated += path.lstat().st_blocks * 512
        except OSError:
            continue
        if path.suffix == ".npy" and path.is_file() and not any(s in path.parents for s in stores):
            with contextlib.suppress(Exception):
                out["patches"] += int(np.load(path, mmap_mode="r").shape[0])
    out["storage_mib"] = allocated / 2**20
    return out


def remaining_seconds() -> float | None:
    """The active test's remaining wall-clock allowance (GPU-seconds / GPUs), or None."""
    if not _ACTIVE:
        return None
    s = _ACTIVE[-1]
    allowance = s.spec.limits.gpu_seconds / max(1, len(s.gpus))
    return allowance - (time.time() - s.started)


def bounded(timeout: float) -> float:
    left = remaining_seconds()
    if left is None:
        return timeout
    if left <= 0:
        pytest.fail(f"[{BUDGET}] the test's GPU-time allowance is used up")
    return min(timeout, left)


BLOCKED_HARDWARE = "BLOCKED BY HARDWARE"
BLOCKED_AUTHORIZATION = "BLOCKED BY AUTHORIZATION"
BLOCKED_PREREQUISITES = "BLOCKED BY DEPLOYMENT PREREQUISITES"


def blocked(reason: str, category: str = BLOCKED_HARDWARE) -> NoReturn:
    pytest.skip(f"{category}: {reason}")


def prerequisite(reason: str) -> NoReturn:
    blocked(reason, BLOCKED_PREREQUISITES)


def gate(test_id: str) -> Session:
    """See the module docstring. Returns the authorized session or skips/fails."""
    from infrastructure.authorizations import campaign_binding

    spec = CATALOG[test_id]
    if spec.linux and not sys.platform.startswith("linux"):
        blocked(f"{test_id} needs the Linux target host ({sys.platform} here)")
    gpus: tuple[Gpu, ...] = ()
    if spec.gpus:
        found = visible_gpus()
        picked = pick(found, spec.gpus, spec.models)
        if picked is None:
            if len(found) >= spec.gpus:  # enough GPUs, wrong mix (Q-V4)
                blocked(f"{test_id} needs {spec.gpus} GPUs of {spec.models} models")
            blocked(f"{test_id} needs {spec.gpus} NVIDIA GPUs ({len(found)} available)")
        gpus = picked
    name = os.environ.get(AUTH_ENV)
    if not name:
        blocked("no reviewed hardware-validation authorization named", BLOCKED_AUTHORIZATION)
    assert name is not None
    campaign = campaign_binding(REPO_ROOT, name)  # raises: unknown, invalid or expired
    if campaign is None:
        pytest.fail(f"[{AUTHORIZATION}] {name} has no campaign binding")
    if spec.operation not in campaign.operations:
        pytest.fail(f"[{AUTHORIZATION}] {spec.operation} is not authorized by {name}")
    head, clean = _revision()
    if head != campaign.code_revision or not clean:
        pytest.fail(f"[{AUTHORIZATION}] the code is not the approved revision (clean={clean})")
    if spec.gpus > campaign.max_gpus:
        pytest.fail(f"[{AUTHORIZATION}] {spec.gpus} GPUs exceed max_gpus {campaign.max_gpus}")
    for g in gpus:
        if g.name not in campaign.device_models:
            pytest.fail(f"[{AUTHORIZATION}] GPU model {g.name!r} is not permitted")
        if campaign.device_uuid_hashes and redact(g.uuid) not in campaign.device_uuid_hashes:
            pytest.fail(f"[{AUTHORIZATION}] GPU {redact(g.uuid)} is not permitted")
    if spec.limits.patches_per_slide > campaign.limit("max_patches_per_slide"):
        pytest.fail(f"[{AUTHORIZATION}] {test_id} extracts more patches per slide than permitted")
    if spec.os_users > 1 and not os.environ.get(SECOND_USER_ENV):
        prerequisite(f"{test_id} needs a second OS account ({SECOND_USER_ENV}, runbook §3)")
    evidence = os.environ.get(EVIDENCE_ENV)
    if not evidence or not os.environ.get(SALT_ENV):
        prerequisite(f"set {EVIDENCE_ENV} and {SALT_ENV}: evidence is mandatory and redacted")
    assert evidence is not None
    directory = Path(evidence)
    directory.mkdir(parents=True, exist_ok=True)
    used = used_totals(directory)
    caps = {
        "gpu_seconds": campaign.limit("max_gpu_hours") * 3600,
        "patches": campaign.limit("max_patches_total"),
        "slides": campaign.limit("max_slides"),
        "storage_mib": campaign.limit("max_storage_gib") * 1024,
    }
    declared = {
        "gpu_seconds": spec.limits.gpu_seconds,
        "patches": spec.limits.max_patches,
        "slides": spec.limits.max_slides,
        "storage_mib": spec.limits.storage_mib,
    }
    for k in USAGE:
        if used[k] + declared[k] > caps[k]:
            pytest.fail(
                f"[{BUDGET}] {k}: {used[k]:.0f} used + {declared[k]} declared by {test_id} "
                f"exceed the campaign limit {caps[k]:.0f}"
            )
    return Session(spec, gpus, name, campaign, directory)


@contextlib.contextmanager
def authorized(test_id: str, workdir: Path | None = None) -> Iterator[Session]:
    """`gate`; then, whatever the outcome, measure and charge what the test actually used,
    write the evidence, and fail the test if it exceeded any declared maximum."""
    session = gate(test_id)
    if workdir is not None:
        session.include(workdir)
    _ACTIVE.append(session)
    outcome = "failed"
    try:
        yield session
        outcome = "passed"
    except pytest.skip.Exception:
        outcome = "skipped"
        raise
    finally:
        _ACTIVE.remove(session)
        usage: dict[str, float] = {k: 0.0 for k in USAGE}
        usage["gpu_seconds"] = (time.time() - session.started) * max(1, len(session.gpus))
        for directory in session.workdirs:
            for k, v in account(directory).items():
                usage[k] = usage.get(k, 0.0) + v
        charge(session, usage)
        lim = session.spec.limits
        caps = {
            "gpu_seconds": lim.gpu_seconds,
            "patches": lim.max_patches,
            "slides": lim.max_slides,
            "storage_mib": lim.storage_mib,
        }
        over = {k: usage[k] for k in USAGE if usage[k] > caps[k]}
        session.record(usage=usage, limits=caps, exceeded=over)
        if over and outcome == "passed":
            outcome = "failed"
        session.write(outcome)
    if over:
        pytest.fail(f"[{BUDGET}] {test_id} exceeded its declared limits: {over}")


# --------------------------------------------------------------------------- scenarios


def worker_env(uuids: Sequence[str] = (), extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """The production worker environment for a fresh scenario interpreter."""
    env = dict(os.environ)
    for key in ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "PYTORCH_ENABLE_MPS_FALLBACK"):
        env.pop(key, None)
    env.update(
        PYTHONPATH=str(REPO_ROOT),
        CUDA_VISIBLE_DEVICES=",".join(uuids),
        CUBLAS_WORKSPACE_CONFIG=CUBLAS,
        NVIDIA_TF32_OVERRIDE="0",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONHASHSEED="0",
    )
    env.update(extra or {})
    return {k: v for k, v in env.items() if v is not None}


def scenario(
    name: str,
    args: Mapping[str, Any],
    *,
    uuids: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
    unset: Sequence[str] = (),
    timeout: float = 3600.0,
) -> dict[str, Any]:
    """Run `tests.hardware_scenarios <name>` in a fresh interpreter; its last stdout line is a
    JSON result. A crash is reported with its stderr tail (never retried)."""
    e = worker_env(uuids, env)
    for key in unset:
        e.pop(key, None)
    proc = subprocess.run(
        [sys.executable, "-m", "tests.hardware_scenarios", name, json.dumps(dict(args))],
        cwd=REPO_ROOT,
        env=e,
        capture_output=True,
        text=True,
        timeout=bounded(timeout),  # killed when the test's GPU-time allowance runs out
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    if proc.returncode != 0 or not lines:
        raise AssertionError(f"scenario {name} exited {proc.returncode}: {proc.stderr[-4000:]}")
    result: dict[str, Any] = json.loads(lines[-1])
    return result


def uni_checkpoint() -> tuple[Path, str]:
    """The operator-provided UNI checkpoint, verified against the pinned identity, or
    BLOCKED BY DEPLOYMENT PREREQUISITES when absent (never downloaded)."""
    from plugins.models.uni import CHECKPOINT

    value = os.environ.get(UNI_ENV)
    if not value:
        prerequisite(f"the real UNI checkpoint is not provided ({UNI_ENV}; runbook §5)")
    assert value is not None
    path = Path(value)
    if path.stat().st_mode & 0o007:
        pytest.fail("the UNI checkpoint must not be world-accessible (mode 0640 or stricter)")
    if path.stat().st_size != CHECKPOINT.size_bytes:
        pytest.fail("the UNI checkpoint size differs from the pinned identity")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    if h.hexdigest() != CHECKPOINT.sha256:
        pytest.fail("the UNI checkpoint SHA-256 differs from the pinned identity")
    return path, CHECKPOINT.sha256


# --------------------------------------------------------------------------- numerics


def row_comparison(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> dict[str, float]:
    """Per-row relative L2 and cosine distributions of `a` against reference `b` (H1)."""
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    diff = np.linalg.norm(a64 - b64, axis=1)
    ref = np.maximum(np.linalg.norm(b64, axis=1), np.finfo(np.float64).tiny)
    rel = diff / ref
    cos = np.sum(a64 * b64, axis=1) / (
        np.maximum(np.linalg.norm(a64, axis=1) * np.linalg.norm(b64, axis=1), 1e-300)
    )
    return {
        "rows": float(a.shape[0]),
        "rel_l2_median": float(np.median(rel)),
        "rel_l2_p95": float(np.quantile(rel, 0.95)),
        "rel_l2_max": float(rel.max()),
        "cosine_min": float(cos.min()),
        "cosine_median": float(np.median(cos)),
        "max_abs": float(np.abs(a64 - b64).max()),
        "bitwise_equal": float(np.array_equal(a, b)),
    }


# --------------------------------------------------------------------------- measurement


class ResourceSampler:
    """Read-only sampling at 1 s: GPU utilization and memory (`nvidia-smi`), host memory and
    run-root disk throughput (`/proc`). No sampler changes anything (spec 009-005 §8)."""

    def __init__(self, device_path: Path | None = None, interval: float = 1.0) -> None:
        self._interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._device = _block_device(device_path) if device_path else None
        self.gpu: list[tuple[float, str, float, float]] = []
        self.host_used_mib: list[float] = []
        self.disk: list[tuple[float, int, int]] = []

    def __enter__(self) -> ResourceSampler:
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join(timeout=10)

    def _run(self) -> None:
        while not self._stop.is_set():
            now = time.time()
            try:
                out = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=uuid,utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                ).stdout
                for line in out.splitlines():
                    uuid, util, mem = (x.strip() for x in line.split(","))
                    self.gpu.append((now, redact(uuid), float(util), float(mem)))
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            meminfo = _meminfo()
            if meminfo:
                self.host_used_mib.append((meminfo["MemTotal"] - meminfo["MemAvailable"]) / 1024)
            if self._device:
                sectors = _diskstats(self._device)
                if sectors:
                    self.disk.append((now, *sectors))
            self._stop.wait(self._interval)

    def summary(self) -> dict[str, Any]:
        by_gpu: dict[str, list[tuple[float, float]]] = {}
        for _, uuid, util, mem in self.gpu:
            by_gpu.setdefault(uuid, []).append((util, mem))
        out: dict[str, Any] = {
            "gpu": {
                u: {
                    "utilization_mean": float(np.mean([x[0] for x in v])),
                    "memory_peak_mib": float(max(x[1] for x in v)),
                }
                for u, v in by_gpu.items()
            },
            "host_used_peak_mib": max(self.host_used_mib, default=None),
        }
        if len(self.disk) >= 2:
            (t0, r0, w0), (t1, r1, w1) = self.disk[0], self.disk[-1]
            span = max(t1 - t0, 1e-9)
            out["disk_read_mib_s"] = (r1 - r0) * 512 / 2**20 / span
            out["disk_write_mib_s"] = (w1 - w0) * 512 / 2**20 / span
        return out


def _meminfo() -> dict[str, float]:
    try:
        text = Path("/proc/meminfo").read_text()
    except OSError:
        return {}
    return {ln.split(":")[0]: float(ln.split()[1]) for ln in text.splitlines() if ln.split()[1:]}


def _block_device(path: Path) -> str | None:
    try:
        st = os.stat(path)
        return f"{os.major(st.st_dev)}:{os.minor(st.st_dev)}"
    except OSError:
        return None


def _diskstats(device: str) -> tuple[int, int] | None:
    try:
        for line in Path("/proc/diskstats").read_text().splitlines():
            f = line.split()
            if f"{f[0]}:{f[1]}" == device:
                return int(f[5]), int(f[9])  # sectors read, sectors written
    except OSError:
        return None
    return None


def peak_rss_mib(pid: int | None = None) -> float | None:
    """VmHWM of a process (Linux), in MiB."""
    try:
        text = Path(f"/proc/{pid or 'self'}/status").read_text()
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("VmHWM:"):
            return float(line.split()[1]) / 1024
    return None


# --------------------------------------------------------------------------- orchestration


REGISTRY_FILE = "projects/spec009/hardware-validation-authorizations.yaml"


def permitted(session: Session, gpu: Gpu) -> bool:
    """Whether the campaign permits `gpu` (model and salted UUID hash)."""
    c = session.campaign
    return gpu.name in c.device_models and (
        not c.device_uuid_hashes or redact(gpu.uuid) in c.device_uuid_hashes
    )


def hardware_harness(tmp: Path, session: Session, name: str = "run") -> tuple[Any, tuple[Any, ...]]:
    """An orchestration harness on the session's real GPUs: the fixture v2 pipeline, the
    **committed** authorization registry copied verbatim (so the supervisor and the workers resolve
    exactly the reviewed entries), and test workers running the production CUDA runtime."""
    from domain.orchestration import cuda_slot
    from tests.orchestration_support import (
        Harness,
        definitions_root,
        fixture_checkpoint,
        pipeline_digest_for,
    )
    from tests.orchestration_worker import REAL_DEVICES_ENV

    tmp.mkdir(parents=True, exist_ok=True)
    ckpt, sha = fixture_checkpoint(tmp)
    root = definitions_root(tmp, sha)
    committed = (REPO_ROOT / REGISTRY_FILE).read_bytes()
    (root / REGISTRY_FILE).write_bytes(committed)
    h = Harness(tmp, (ckpt, root, pipeline_digest_for(root)), name)
    h.env[REAL_DEVICES_ENV] = "1"
    h.env["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS
    slots = tuple(cuda_slot(g.uuid, g.name) for g in session.gpus)
    return h, slots


def cuda_job(h: Any, session: Session, image_id: str, **kw: Any) -> Any:
    """An extraction job for the session's GPUs, under its authorization."""
    from domain.orchestration import DeviceClass

    kw.setdefault("accelerator_model", session.gpus[0].name)
    return h.job(image_id, device=DeviceClass.CUDA, authorization=session.authorization, **kw)


class PhaseClock:
    """Start-up overhead without changing the worker progress format: after each supervisor
    step, the first time each attempt is seen launched, device-verified and at its first
    heartbeat (resolution: the step interval, 0.1 s)."""

    def __init__(self) -> None:
        self.seen: dict[str, dict[str, float]] = {}

    def observe(self, sup: Any) -> None:
        from infrastructure.attempts import read_progress

        now = time.time()
        for a in sup.ledger.attempts():
            phases = self.seen.setdefault(a.attempt_id, {})
            phases.setdefault("launched", now)
            kinds = {
                str(r.get("kind")) for r in read_progress(Path(a.attempt_dir), a.attempt_id).records
            }
            for phase in ("device-verified", "heartbeat"):
                if phase in kinds:
                    phases.setdefault(phase, now)

    def startup(self) -> list[float]:
        return [
            p["device-verified"] - p["launched"]
            for p in self.seen.values()
            if "device-verified" in p
        ]

    def first_chunk(self) -> list[float]:
        return [p["heartbeat"] - p["launched"] for p in self.seen.values() if "heartbeat" in p]


def drive_measured(sup: Any, until: Any, phases: PhaseClock, timeout: float = 7200.0) -> None:
    deadline = time.time() + bounded(timeout)
    while not until():
        if time.time() > deadline:
            raise AssertionError("the stage did not complete in time")
        sup.step()
        phases.observe(sup)
        time.sleep(0.1)


def stage_metrics(
    sup: Any, job_ids: Sequence[str], sampler: ResourceSampler, phases: PhaseClock
) -> dict[str, Any]:
    """The spec 009-005 §8 metrics of one stage, from the ledger, the sampler and the phases."""
    jobs = [sup.ledger.job(j) for j in job_ids]
    attempts = [a for j in job_ids for a in sup.ledger.attempts(j)]
    starts = [a.started for a in attempts if a.started]
    ends = [a.ended for a in attempts if a.ended]
    wall = (max(ends) - min(starts)) if starts and ends else None
    rows = sum(int((j.artifact_evidence or {}).get("rows", 0) or 0) for j in jobs)
    slides = sum(1 for j in jobs if j.spec.kind.value == "embedding-extraction")
    failures: dict[str, int] = {}
    for a in attempts:
        if a.error_code:
            failures[a.error_code] = failures.get(a.error_code, 0) + 1
    startup, first = phases.startup(), phases.first_chunk()
    return {
        "wall_seconds": wall,
        "patches": rows,
        "patches_per_second": rows / wall if wall else None,
        "slides_per_hour": slides * 3600 / wall if wall else None,
        "attempts": len(attempts),
        "retries": sum(j.retries for j in jobs),
        "failures": failures,
        "states": sorted(j.state.value for j in jobs),
        "worker_startup_seconds": {
            "median": float(np.median(startup)) if startup else None,
            "max": max(startup, default=None),
        },
        "launch_to_first_chunk_seconds": {
            "median": float(np.median(first)) if first else None,
            "max": max(first, default=None),
        },
        "resources": sampler.summary(),
    }
