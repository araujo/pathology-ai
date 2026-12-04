"""SPEC-009 Unit 004: the pure orchestration model (job identity, slide lists, state machine,
retry matrix, storage admission, device slots). No processes, no files."""

from __future__ import annotations

import dataclasses

import pytest

from domain.errors import InvalidJobTransitionError, JobSpecError
from domain.orchestration import (
    ACCELERATOR_OOM,
    SIGBUS,
    SIGKILL,
    WORKER_EXCEPTION,
    AttemptEnd,
    BlockReason,
    ComputeRequest,
    DeviceClass,
    Disposition,
    ExtractionWork,
    JobKind,
    JobSpec,
    JobState,
    Operational,
    Reservation,
    ResourceRequest,
    RetryPolicy,
    StorageReserve,
    admissible,
    classify,
    cuda_slot,
    estimate_extraction_bytes,
    host_slot,
    job_from_document,
    normalize_gpu_uuid,
    parse_slide_rows,
    require_transition,
    same_physical_device,
)

SHA = "a" * 64
UUID = "GPU-6f9a3c2e-1b2d-4e5f-8a9b-0c1d2e3f4a5b"


def _job(**changes: object) -> JobSpec:
    base = JobSpec(
        kind=JobKind.EXTRACTION,
        work=ExtractionWork(
            pipeline="p@2.0.0",
            pipeline_digest="b" * 64,
            overrides=(("plan", "stride_x", 128),),
            image_id="slide-1",
            source_sha256=SHA,
            scene=None,
            output_root="/stores",
        ),
        compute=ComputeRequest(DeviceClass.CPU),
        resources=ResourceRequest(disk_bytes=1000),
        authorization=None,
        requires=(),
        operational=Operational(locator="/data/slide-1.svs"),
    )
    return dataclasses.replace(base, **changes)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- job identity


def test_job_id_ignores_operational_fields_only() -> None:
    a = _job()
    b = _job(
        operational=Operational(
            locator="/elsewhere",
            retry=RetryPolicy(max_crash_retries=0),
            priority=9,
            submitted_by="x",
            note="n",
            batch="c" * 64,
        )
    )
    assert a.job_id == b.job_id
    assert a.job_id.startswith("pai-job-") and len(a.job_id) == 8 + 32
    assert _job(generation=1).job_id != a.job_id
    work = dataclasses.replace(a.work, output_root="/other")
    assert _job(work=work).job_id != a.job_id
    assert _job(compute=ComputeRequest(DeviceClass.MPS)).job_id != a.job_id


def test_job_document_round_trips_and_rejects_tampering() -> None:
    a = _job()
    doc = a.document()
    assert job_from_document(doc) == a
    doc["work"]["image_id"] = "slide-2"
    with pytest.raises(JobSpecError, match="does not match"):
        job_from_document(doc)
    bad = a.document()
    bad["work"]["extra"] = 1
    with pytest.raises(JobSpecError):
        job_from_document(bad)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"source_sha256": "abc"}, "SHA-256"),
        ({"image_id": "../x"}, "invalid image id"),
        ({"overrides": (("embed", "device", "cuda"),)}, "set by the orchestrator"),
        ({"overrides": (("embed", "numerics", "observed"),)}, "set by the orchestrator"),
        ({"overrides": (("embed", "identity_version", 1),)}, "set by the orchestrator"),
    ],
)
def test_extraction_work_is_validated(kwargs: dict[str, object], match: str) -> None:
    fields = {
        "pipeline": "p@2.0.0",
        "pipeline_digest": "b" * 64,
        "overrides": (),
        "image_id": "slide-1",
        "source_sha256": SHA,
        "scene": None,
        "output_root": "/s",
        **kwargs,
    }
    with pytest.raises(JobSpecError, match=match):
        ExtractionWork(**fields)  # type: ignore[arg-type]


def test_orchestrated_jobs_are_v2_strict_and_cuda_needs_an_authorization() -> None:
    with pytest.raises(JobSpecError, match="identity version 2"):
        ComputeRequest(DeviceClass.CPU, identity_version=1)
    with pytest.raises(JobSpecError, match="strict-fp32"):
        ComputeRequest(DeviceClass.CPU, numerics="observed")
    with pytest.raises(JobSpecError, match="authorization"):
        _job(compute=ComputeRequest(DeviceClass.CUDA))
    with pytest.raises(JobSpecError, match="CUDA jobs only"):
        _job(authorization="hw-1")
    with pytest.raises(JobSpecError, match="CUDA jobs only"):
        ComputeRequest(DeviceClass.CPU, accelerator_model="H100")
    assert _job(compute=ComputeRequest(DeviceClass.CUDA, "H100"), authorization="hw-1")


def test_extraction_jobs_have_no_prerequisites() -> None:
    with pytest.raises(JobSpecError, match="no prerequisites"):
        _job(requires=("pai-job-" + "0" * 32,))


# --------------------------------------------------------------------------- slide lists (Q-O7)


def test_slide_list_is_versioned_validated_and_digested() -> None:
    rows = [
        {"image_id": "s1", "source": "a.svs", "sha256": SHA},
        {"image_id": "s2", "source": "b.svs", "sha256": "b" * 64, "scene": "1"},
    ]
    batch = parse_slide_rows(rows)
    assert batch.schema_version == "pathology-ai.job-batch/1"
    moved = parse_slide_rows([{**r, "source": "/new/" + r["source"]} for r in rows])
    assert moved.digest == batch.digest  # locators are operational
    changed = parse_slide_rows([rows[0], {**rows[1], "sha256": "c" * 64}])
    assert changed.digest != batch.digest
    with pytest.raises(JobSpecError, match="repeat"):
        parse_slide_rows([rows[0], rows[0]])
    with pytest.raises(JobSpecError, match="checksum"):
        parse_slide_rows([{"image_id": "s1", "source": "a", "sha256": ""}])
    with pytest.raises(JobSpecError, match="unknown columns"):
        parse_slide_rows([{**rows[0], "diagnosis": "x"}])


# --------------------------------------------------------------------------- state machine


def test_terminal_states_are_terminal() -> None:
    for terminal in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED):
        for target in JobState:
            if target is not terminal:
                with pytest.raises(InvalidJobTransitionError):
                    require_transition(terminal, target)


def test_running_jobs_cancel_through_cancelling() -> None:
    with pytest.raises(InvalidJobTransitionError):
        require_transition(JobState.RUNNING, JobState.CANCELLED)
    require_transition(JobState.RUNNING, JobState.CANCELLING)
    require_transition(JobState.CANCELLING, JobState.CANCELLED)
    with pytest.raises(InvalidJobTransitionError):
        require_transition(JobState.CANCELLING, JobState.QUEUED)


# --------------------------------------------------------------------------- retry matrix


@pytest.mark.parametrize(
    "end,expected",
    [
        (AttemptEnd(True, "succeeded"), (Disposition.SUCCEEDED, None)),
        (
            AttemptEnd(True, "succeeded", contaminated=True),
            (Disposition.SUCCEEDED_WITH_INCIDENT, None),
        ),
        (AttemptEnd(True, "failed", "EMBEDDING_STORE_BUSY"), (Disposition.BUSY, None)),
        (AttemptEnd(True, "failed", "EXPERIMENT_BUSY"), (Disposition.BUSY, None)),
        (AttemptEnd(True, "failed", "DEVICE_SLOT_BUSY"), (Disposition.BUSY, None)),
        (AttemptEnd(False, signal=SIGKILL), (Disposition.RETRY, None)),
        (AttemptEnd(False, exit_status=1), (Disposition.RETRY, None)),
        (AttemptEnd(False, signal=SIGBUS), (Disposition.STORAGE_CHECK, BlockReason.STORAGE_CHECK)),
        (AttemptEnd(True, "failed", "STORAGE_CAPACITY"), (Disposition.STORAGE_WAIT, None)),
        (
            AttemptEnd(True, "failed", "STORAGE_IO", errno_name="ENOSPC"),
            (Disposition.STORAGE_WAIT, None),
        ),
        (
            AttemptEnd(True, "failed", "STORAGE_IO", errno_name="EIO"),
            (Disposition.BLOCKED, BlockReason.STORAGE_IO),
        ),
        (AttemptEnd(True, "failed", ACCELERATOR_OOM), (Disposition.TERMINAL, None)),
        (AttemptEnd(True, "failed", "NUMERICAL_POLICY_VIOLATION"), (Disposition.TERMINAL, None)),
        (AttemptEnd(True, "failed", "NONDETERMINISTIC_OPERATION"), (Disposition.TERMINAL, None)),
        (AttemptEnd(True, "failed", "EXECUTION_PROFILE_INCOMPLETE"), (Disposition.TERMINAL, None)),
        (
            AttemptEnd(True, "failed", "EXECUTION_PROFILE_UNQUALIFIED"),
            (Disposition.BLOCKED, BlockReason.AUTHORIZATION),
        ),
        (
            AttemptEnd(True, "failed", "DEVICE_ASSIGNMENT_MISMATCH"),
            (Disposition.BLOCKED, BlockReason.DEVICE_MISMATCH),
        ),
        (
            AttemptEnd(True, "failed", "EMBEDDING_STORE_CORRUPT"),
            (Disposition.BLOCKED, BlockReason.CORRUPT_ARTIFACT),
        ),
        (
            AttemptEnd(True, "failed", "CHECKPOINT_INTEGRITY"),
            (Disposition.BLOCKED, BlockReason.CORRUPT_ARTIFACT),
        ),
        (AttemptEnd(True, "failed", "CROSS_DEVICE_CONTINUATION"), (Disposition.PIN, None)),
        (AttemptEnd(True, "failed", "LEGACY_EXECUTION_REFUSED"), (Disposition.TERMINAL, None)),
        (AttemptEnd(True, "failed", "JOB_INPUT_INTEGRITY"), (Disposition.TERMINAL, None)),
        (AttemptEnd(True, "cancelled", "JOB_CANCELLED"), (Disposition.CANCELLED, None)),
        (AttemptEnd(True, "failed", WORKER_EXCEPTION), (Disposition.RETRY, None)),
        (AttemptEnd(True, "failed", "SOMETHING_NEW"), (Disposition.TERMINAL, None)),
    ],
)
def test_retry_matrix(end: AttemptEnd, expected: tuple[Disposition, BlockReason | None]) -> None:
    assert classify(end) == expected


def test_retry_defaults_and_bounded_backoff() -> None:
    p = RetryPolicy()
    assert p.max_crash_retries == 2
    assert (p.busy_backoff_initial_s, p.busy_backoff_max_s, p.busy_max_wait_s) == (2, 60, 1800)
    assert [p.busy_delay(n) for n in (1, 2, 3, 6, 7, 30)] == [2, 4, 8, 60, 60, 60]
    assert p.retry_delay(1) == 30 and p.retry_delay(10) == 900
    with pytest.raises(JobSpecError):
        RetryPolicy(max_crash_retries=-1)
    with pytest.raises(JobSpecError):
        RetryPolicy(busy_backoff_initial_s=61, busy_backoff_max_s=60)


# --------------------------------------------------------------------------- storage


def test_admission_counts_outstanding_reservations_once() -> None:
    reserve = StorageReserve(absolute_bytes=100, fraction=0.0)
    total = 10_000
    # A running job reserved 600 and has materialized 400: only 200 remain outstanding, the 400
    # already on disk are no longer in `free` (no double counting).
    running = Reservation("j1", "fs", 600, 400)
    assert running.outstanding == 200
    assert admissible(1000, total, reserve, [running], 700)
    assert not admissible(1000, total, reserve, [running], 701)
    assert Reservation("j", "fs", 10, 50).outstanding == 0
    assert StorageReserve(absolute_bytes=10, fraction=0.5).floor(total) == 5000


def test_extraction_estimate_is_an_upper_bound() -> None:
    rows, dim = 1000, 1024
    est = estimate_extraction_bytes(rows, dim)
    assert est >= rows * dim * 4 + rows * 32
    with pytest.raises(JobSpecError):
        estimate_extraction_bytes(0, dim)


# --------------------------------------------------------------------------- slots


def test_gpu_identity_is_the_uuid_in_any_spelling() -> None:
    assert normalize_gpu_uuid(UUID.lower()) == UUID
    assert normalize_gpu_uuid(UUID[4:].upper()) == normalize_gpu_uuid(UUID)
    with pytest.raises(JobSpecError):
        normalize_gpu_uuid("0")
    assert same_physical_device(f"cuda:{UUID[4:]}", f"cuda:{UUID}")
    assert not same_physical_device("cuda:0", f"cuda:{UUID}")


def test_slot_matching_respects_kind_model_and_pin() -> None:
    a = cuda_slot(UUID, "NVIDIA H100")
    b = cuda_slot("GPU-00000000-0000-4000-8000-000000000009", "NVIDIA A100")
    want_h100 = ComputeRequest(DeviceClass.CUDA, "NVIDIA H100")
    assert a.satisfies(want_h100, None) and not b.satisfies(want_h100, None)
    assert a.device == "cuda:0"
    assert not a.satisfies(ComputeRequest(DeviceClass.CUDA), b.physical_device)
    cpu = host_slot(DeviceClass.CPU, 1, "h")
    assert cpu.physical_device == "cpu@h" and cpu.device == "cpu"
    assert cpu.satisfies(ComputeRequest(DeviceClass.CPU), "cpu@h")
    assert not cpu.satisfies(ComputeRequest(DeviceClass.CPU), "cpu@other")
    assert not cpu.satisfies(ComputeRequest(DeviceClass.MPS), None)


# --------------------------------------------------------------------------- O-C1 / O-C2 schema


def test_job_schema_2_refuses_superseded_documents() -> None:
    doc = _job().document()
    assert doc["schema_version"] == "pathology-ai.job/2"
    doc["schema_version"] = "pathology-ai.job/1"
    with pytest.raises(JobSpecError, match="superseded"):
        job_from_document(doc)


def test_mil_work_binds_every_external_input() -> None:
    from domain.orchestration import MILWork

    ok = MILWork("a" * 64, (("labels", "b" * 64), ("split", "c" * 64)), ("/s",), "/o")
    assert ok.inputs[0][0] == "labels"
    with pytest.raises(JobSpecError, match="label table"):
        MILWork("a" * 64, (("split", "c" * 64),), ("/s",), "/o")
    with pytest.raises(JobSpecError, match="unknown input roles"):
        MILWork("a" * 64, (("labels", "b" * 64), ("weights", "c" * 64)), ("/s",), "/o")
    with pytest.raises(JobSpecError, match="sorted"):
        MILWork("a" * 64, (("split", "c" * 64), ("labels", "b" * 64)), ("/s",), "/o")


def test_wall_time_must_be_positive() -> None:
    with pytest.raises(JobSpecError, match="wall time"):
        ResourceRequest(disk_bytes=1, wall_time_s=0)
