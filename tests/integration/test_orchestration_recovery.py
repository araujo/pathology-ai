"""SPEC-009 Unit 004: orchestration of real (fixture-encoder) extraction workers on CPU.

Every worker is a freshly executed interpreter running the production worker entry point under
`strict-fp32@1`; the supervisor is in the test process or, for crash tests, a separate one.
Covers O3–O11 and O15, plus concurrent supervisors on one ledger, supervisor SIGKILL with live
workers, orphan adoption and ambiguous process ownership. Engineering validation only (Q-O8).
"""

from __future__ import annotations

import dataclasses
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch", reason="optional extra pathology-ai[embedding]")

from domain.errors import LedgerBusyError  # noqa: E402
from domain.execution import ProvenanceOutcome  # noqa: E402
from domain.orchestration import (  # noqa: E402
    AttemptState,
    BlockReason,
    DeviceClass,
    JobState,
    StorageReserve,
    host_slot,
)
from infrastructure import provenance_log  # noqa: E402
from infrastructure.filesystems import capacity  # noqa: E402
from infrastructure.locking import lock_path  # noqa: E402
from infrastructure.orchestration_status import report, status  # noqa: E402
from infrastructure.supervisor import deliver  # noqa: E402
from tests.orchestration_support import (  # noqa: E402
    REPO_ROOT,
    WORKER_COMMAND,
    Harness,
    child_env,
    definitions_root,
    drive,
    fixture_checkpoint,
    pipeline_digest_for,
    store_state,
)

HERE = f"cpu@{socket.gethostname()}"


@pytest.fixture(scope="module")
def defs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, str]:
    d = tmp_path_factory.mktemp("orchestration")
    ckpt, sha = fixture_checkpoint(d)
    root = definitions_root(d, sha)
    return ckpt, root, pipeline_digest_for(root)


@pytest.fixture(scope="module")
def baseline(
    defs: tuple[Path, Path, str], tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    """The uninterrupted result for `slide-a` (identity and content are root-independent)."""
    h = Harness(tmp_path_factory.mktemp("baseline"), defs)
    sup = h.supervisor()
    try:
        sup.ledger.submit(h.job("slide-a"))
        sup.run(max_seconds=300)
        (job,) = sup.ledger.jobs()
        assert job.state is JobState.SUCCEEDED, status(sup.ledger)
        return {"store": job.artifact_identity, **(job.artifact_evidence or {})}
    finally:
        sup.ledger.close()


def _only(sup: Any) -> Any:
    (job,) = sup.ledger.jobs()
    return job


def _beats(sup: Any, job_id: str) -> int:
    attempts = sup.ledger.attempts(job_id)
    return int(attempts[-1].progress.get("heartbeats", 0)) if attempts else 0


def _kinds(sup: Any, job_id: str) -> list[str]:
    return [e.kind for e in sup.ledger.events(job_id)]


# --------------------------------------------------------------------------- O3


@pytest.mark.hardkill
def test_o3_sigkill_mid_job_is_retried_pinned_and_resumed_identically(
    tmp_path: Path, defs: Any, baseline: dict[str, Any]
) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-a": ["kill-after-commit:3"]})
    sup = h.supervisor()
    try:
        sup.ledger.submit(h.job("slide-a"))
        sup.run(max_seconds=300)
        job = _only(sup)
        assert job.state is JobState.SUCCEEDED
        first, second = sup.ledger.attempts(job.job_id)
        assert (first.signal, first.counted, first.disposition) == (signal.SIGKILL, True, "retry")
        assert second.outcome == "succeeded" and job.retries == 1
        assert sup.ledger.pin(job.job_id) == HERE  # same-physical-device@1 from provenance
        ev = job.artifact_evidence
        assert ev["source"] == "worker-result" and ev["patches_resumed"] == 24
        assert job.artifact_identity == baseline["store"]
        assert ev["content_digest"] == baseline["content_digest"]  # identical to uninterrupted
    finally:
        sup.ledger.close()


@pytest.mark.hardkill
def test_o3_sigbus_blocks_until_storage_and_integrity_checks_pass(
    tmp_path: Path, defs: Any, baseline: dict[str, Any]
) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-a": ["sigbus-after-commit:2"]})
    sup = h.supervisor()
    try:
        sup.ledger.submit(h.job("slide-a"))
        sup.run(max_seconds=300)
        job = _only(sup)
        assert job.state is JobState.SUCCEEDED, status(sup.ledger)
        first = sup.ledger.attempts(job.job_id)[0]
        assert (first.signal, first.disposition) == (signal.SIGBUS, "storage-check")
        kinds = _kinds(sup, job.job_id)
        assert "storage-check-passed" in kinds and job.retries == 1
        assert job.artifact_evidence["content_digest"] == baseline["content_digest"]
    finally:
        sup.ledger.close()


# --------------------------------------------------------------------------- O4

_HOLD = """
import sys
from pathlib import Path
from domain.errors import EmbeddingStoreBusyError
from infrastructure.locking import ExclusiveFileLock
lock = ExclusiveFileLock(Path(sys.argv[1]), what="store", busy=EmbeddingStoreBusyError)
lock.acquire()
print("LOCKED", flush=True)
sys.stdin.readline()
"""


def test_o4_a_live_artifact_holder_is_never_overridden(
    tmp_path: Path, defs: Any, baseline: dict[str, Any]
) -> None:
    h = Harness(tmp_path, defs)
    holder = subprocess.Popen(
        [sys.executable, "-c", _HOLD, str(lock_path(h.stores, baseline["store"]))],
        cwd=REPO_ROOT,
        env=child_env(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    sup = h.supervisor()
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "LOCKED"
        sup.ledger.submit(h.job("slide-a"))
        job_id = sup.ledger.jobs()[0].job_id
        drive(sup, lambda: sup.ledger.job(job_id).busy_count >= 2)
        job = sup.ledger.job(job_id)
        assert job.state in (JobState.QUEUED, JobState.CLAIMED, JobState.RUNNING)
        assert job.retries == 0  # BUSY never consumes an attempt
        ended = [a for a in sup.ledger.attempts(job_id) if a.state is AttemptState.ENDED]
        assert ended and all(a.error_code == "EMBEDDING_STORE_BUSY" for a in ended)
        assert not any(a.counted for a in ended)
        assert not (h.stores / baseline["store"]).exists()  # never stolen, never written
        holder.communicate("\n", timeout=30)
        drive(sup, lambda: sup.ledger.job(job_id).state is JobState.SUCCEEDED)
        assert sup.ledger.job(job_id).artifact_identity == baseline["store"]
    finally:
        if holder.poll() is None:
            holder.kill()
        sup.ledger.close()


# --------------------------------------------------------------------------- O5


@pytest.mark.hardkill
@pytest.mark.parametrize("fault", ["kill-after-finalize", "no-result"])
def test_o5_finalized_but_unreported_work_is_reconciled_without_rerun(
    tmp_path: Path, defs: Any, baseline: dict[str, Any], fault: str
) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-a": [fault]})
    sup = h.supervisor()
    try:
        sup.ledger.submit(h.job("slide-a"))
        sup.run(max_seconds=300)
        job = _only(sup)
        assert job.state is JobState.SUCCEEDED
        (attempt,) = sup.ledger.attempts(job.job_id)  # no rerun
        assert attempt.disposition == "reconciled-success"
        ev = job.artifact_evidence
        assert ev["source"] == "reconciliation"
        assert ev["content_digest"] == baseline["content_digest"]
        assert any(a.endswith(attempt.attempt_id) for a in ev["association"])
        assert report(sup.ledger)["success_sources"] == {"reconciliation": 1}
    finally:
        sup.ledger.close()


# --------------------------------------------------------------------------- O6


@pytest.mark.hardkill
def test_o6_crash_retries_are_bounded(tmp_path: Path, defs: Any) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-a": ["kill-after-commit:1"] * 3})
    sup = h.supervisor()
    try:
        sup.ledger.submit(h.job("slide-a"))
        sup.run(max_seconds=300)
        job = _only(sup)
        assert job.state is JobState.FAILED and job.retries == 2
        attempts = sup.ledger.attempts(job.job_id)
        assert len(attempts) == 3
        assert all(a.signal == signal.SIGKILL and a.counted for a in attempts)
        assert job.error_detail == "retries exhausted after reconciliation"
        state, committed = store_state(h.stores, job.artifact_identity)
        assert state != "finalized" and committed >= 1  # committed chunks are kept
    finally:
        sup.ledger.close()


@pytest.mark.parametrize(
    "code,state,reason",
    [
        ("NUMERICAL_POLICY_VIOLATION", JobState.FAILED, None),
        ("NONDETERMINISTIC_OPERATION", JobState.FAILED, None),
        ("EXECUTION_PROFILE_INCOMPLETE", JobState.FAILED, None),
        ("EXECUTION_PROFILE_UNQUALIFIED", JobState.BLOCKED, BlockReason.AUTHORIZATION),
        ("EMBEDDING_STORE_CORRUPT", JobState.BLOCKED, BlockReason.CORRUPT_ARTIFACT),
    ],
)
def test_o6_terminal_and_blocking_classes_are_never_retried(
    tmp_path: Path, defs: Any, code: str, state: JobState, reason: BlockReason | None
) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-a": [f"raise:{code}"]})
    sup = h.supervisor()
    try:
        sup.ledger.submit(h.job("slide-a"))
        sup.run(max_seconds=300)
        job = _only(sup)
        assert (job.state, job.block_reason, job.error_code) == (state, reason, code)
        (attempt,) = sup.ledger.attempts(job.job_id)
        assert not attempt.counted and job.retries == 0
    finally:
        sup.ledger.close()


def test_input_integrity_is_bound_at_submission(tmp_path: Path, defs: Any) -> None:
    h = Harness(tmp_path, defs)
    sup = h.supervisor()
    try:
        spec = h.job("slide-a")
        Path(spec.operational.locator).write_bytes(b"PAI-SYNTHETIC-SLIDE/1\n{}")  # changed bytes
        sup.ledger.submit(spec)
        sup.run(max_seconds=300)
        job = _only(sup)
        assert (job.state, job.error_code) == (JobState.FAILED, "JOB_INPUT_INTEGRITY")
        assert not h.stores.exists() or not any(h.stores.iterdir())
    finally:
        sup.ledger.close()


# --------------------------------------------------------------------------- O7


def test_o7_queued_cancellation_is_immediate(tmp_path: Path, defs: Any) -> None:
    h = Harness(tmp_path, defs)
    sup = h.supervisor(slots=())
    try:
        job_id, _ = sup.ledger.submit(h.job("slide-a"))
        deliver(h.run, {"kind": "cancel", "job_id": job_id})
        sup.step()
        assert sup.ledger.job(job_id).state is JobState.CANCELLED
        assert sup.ledger.attempts(job_id) == []
    finally:
        sup.ledger.close()


def test_o7_running_cancellation_stops_at_a_chunk_boundary_and_resumes_later(
    tmp_path: Path, defs: Any, baseline: dict[str, Any]
) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-a": ["slow:0.5"]})
    sup = h.supervisor()
    try:
        job_id, _ = sup.ledger.submit(h.job("slide-a"))
        drive(sup, lambda: _beats(sup, job_id) >= 2)
        deliver(h.run, {"kind": "cancel", "job_id": job_id})
        drive(sup, lambda: sup.ledger.job(job_id).state is JobState.CANCELLED)
        (attempt,) = sup.ledger.attempts(job_id)
        assert (attempt.outcome, attempt.error_code) == ("cancelled", "JOB_CANCELLED")
        assert "sigterm-sent" in _kinds(sup, job_id) and "sigkill-sent" not in _kinds(sup, job_id)
        state, committed = store_state(h.stores, baseline["store"])
        assert state == "interrupted" and committed >= 2  # nothing committed is deleted
        # Running the same work again is a deliberate new generation; it resumes the store.
        again, _ = sup.ledger.submit(h.job("slide-a", generation=1))
        drive(sup, lambda: sup.ledger.job(again).state is JobState.SUCCEEDED)
        ev = sup.ledger.job(again).artifact_evidence
        assert ev["patches_resumed"] == committed * 8
        assert ev["content_digest"] == baseline["content_digest"]
    finally:
        sup.ledger.close()


@pytest.mark.hardkill
def test_o7_forced_termination_after_the_grace_period(tmp_path: Path, defs: Any) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-a": ["hang-after-commit:1"]})
    sup = h.supervisor(grace=1.0)
    try:
        job_id, _ = sup.ledger.submit(h.job("slide-a"))
        drive(sup, lambda: _beats(sup, job_id) >= 1)
        deliver(h.run, {"kind": "cancel", "job_id": job_id})
        drive(sup, lambda: sup.ledger.job(job_id).state is JobState.CANCELLED)
        kinds = _kinds(sup, job_id)
        assert kinds.index("sigterm-sent") < kinds.index("sigkill-sent")
        (attempt,) = sup.ledger.attempts(job_id)
        assert attempt.signal == signal.SIGKILL and attempt.state is AttemptState.ENDED
    finally:
        sup.ledger.close()


# --------------------------------------------------------------------------- O8


def test_o8_admission_waits_when_the_reserve_would_be_crossed(tmp_path: Path, defs: Any) -> None:
    h = Harness(tmp_path, defs)
    h.stores.mkdir(parents=True)
    free = capacity(h.stores).free_bytes
    sup = h.supervisor(reserve=StorageReserve(absolute_bytes=free + 2**30, fraction=0.0))
    try:
        job_id, _ = sup.ledger.submit(h.job("slide-a"))
        sup.run(max_seconds=30)  # stranded: nothing is admitted
        assert sup.ledger.job(job_id).state is JobState.QUEUED
        assert sup.ledger.attempts(job_id) == []
        assert "admission-deferred-storage" in _kinds(sup, job_id)
    finally:
        sup.ledger.close()


def test_o8_concurrent_jobs_are_admitted_within_the_reserve(tmp_path: Path, defs: Any) -> None:
    h = Harness(tmp_path, defs)
    h.stores.mkdir(parents=True)
    estimate = 2 * 2**30
    free = capacity(h.stores).free_bytes
    reserve = StorageReserve(absolute_bytes=max(0, free - int(1.5 * estimate)), fraction=0.0)
    sup = h.supervisor(
        slots=tuple(host_slot(DeviceClass.CPU, i, socket.gethostname()) for i in range(2)),
        reserve=reserve,
    )
    try:
        for image in ("slide-a", "slide-b"):
            sup.ledger.submit(h.job(image, disk_bytes=estimate, seed=len(image)))
        sup.run(max_seconds=300)
        assert {j.state for j in sup.ledger.jobs()} == {JobState.SUCCEEDED}
        spans = sorted((a.started, a.ended) for a in sup.ledger.attempts())
        assert len(spans) == 2 and spans[0][1] <= spans[1][0]  # never both admitted at once
    finally:
        sup.ledger.close()


def test_o8_runtime_monitor_stops_before_a_commit_and_suspends(
    tmp_path: Path, defs: Any, baseline: dict[str, Any]
) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-a": ["capacity-after-commit:2"]})
    sup = h.supervisor(reserve=StorageReserve(absolute_bytes=1, fraction=0.0))
    try:
        sup.ledger.submit(h.job("slide-a"))
        sup.run(max_seconds=300)
        job = _only(sup)
        assert job.state is JobState.SUCCEEDED and job.retries == 0
        first = sup.ledger.attempts(job.job_id)[0]
        assert (first.error_code, first.counted) == ("STORAGE_CAPACITY", False)
        assert "admissions-suspended-storage" in _kinds(sup, job.job_id)
        assert job.artifact_evidence["patches_resumed"] == 16
        assert job.artifact_evidence["content_digest"] == baseline["content_digest"]
    finally:
        sup.ledger.close()


# --------------------------------------------------------------------------- O9


def test_o9_a_contaminated_worker_is_never_reused_and_its_valid_artifact_succeeds(
    tmp_path: Path, defs: Any, baseline: dict[str, Any]
) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-a": ["contaminate-after-publish"]})
    sup = h.supervisor()
    try:
        a, _ = sup.ledger.submit(h.job("slide-a"))
        b, _ = sup.ledger.submit(h.job("slide-b", seed=11))
        sup.run(max_seconds=300)
        job = sup.ledger.job(a)
        assert job.state is JobState.SUCCEEDED
        (attempt,) = sup.ledger.attempts(a)
        assert attempt.contaminated and attempt.disposition == "succeeded-with-incident"
        assert job.artifact_evidence["content_digest"] == baseline["content_digest"]
        workers = {w["worker_id"]: w for w in sup.ledger.workers()}
        assert workers[attempt.attempt_id]["state"] == "contaminated"
        incidents = [e for e in sup.ledger.events(a) if e.kind == "incident"]
        assert incidents and incidents[0].payload["incident"] == "contaminated-worker"
        (other,) = sup.ledger.attempts(b)
        assert sup.ledger.job(b).state is JobState.SUCCEEDED and other.pid != attempt.pid
        assert report(sup.ledger)["contaminated_workers"] == 1
    finally:
        sup.ledger.close()


# --------------------------------------------------------------------------- O10 / O11


@pytest.mark.hardkill
def test_o10_a_pinned_job_never_runs_elsewhere(tmp_path: Path, defs: Any) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-a": ["kill-after-commit:2"]})
    sup = h.supervisor()
    try:
        job_id, _ = sup.ledger.submit(h.job("slide-a"))
        drive(sup, lambda: sup.ledger.job(job_id).state is JobState.RETRY_WAIT)
        assert sup.ledger.pin(job_id) == HERE
    finally:
        sup.ledger.close()
    elsewhere = h.supervisor(slots=(host_slot(DeviceClass.CPU, 0, "another-host"),))
    try:
        elsewhere.run(max_seconds=60)
        job = elsewhere.ledger.job(job_id)
        assert (job.state, job.block_reason) == (
            JobState.BLOCKED,
            BlockReason.PINNED_DEVICE_UNAVAILABLE,
        )
        assert len(elsewhere.ledger.attempts(job_id)) == 1  # never dispatched elsewhere
    finally:
        elsewhere.ledger.close()


def _foreign_writer(root: Path, store_id: str, host: str) -> None:
    """Append a provenance record claiming another device wrote part of the store."""
    started = [
        r for r in provenance_log.read_all(root, store_id) if r.outcome is ProvenanceOutcome.STARTED
    ][0]
    provenance_log.record(
        root,
        dataclasses.replace(
            started, placement=dataclasses.replace(started.placement, hostname=host)
        ),
    )


@pytest.mark.hardkill
def test_o11_cross_device_refusal_is_never_bypassed_by_retries(
    tmp_path: Path, defs: Any, baseline: dict[str, Any]
) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-a": ["kill-after-commit:2"]})
    sup = h.supervisor()
    try:
        job_id, _ = sup.ledger.submit(h.job("slide-a"))
        drive(sup, lambda: sup.ledger.job(job_id).state is JobState.RETRY_WAIT)
        _foreign_writer(h.stores, baseline["store"], "another-host")  # mixed writers
        drive(sup, lambda: sup.ledger.job(job_id).state is JobState.BLOCKED)
        job = sup.ledger.job(job_id)
        assert (job.block_reason, job.error_code) == (
            BlockReason.CROSS_DEVICE,
            "CROSS_DEVICE_CONTINUATION",
        )
        assert store_state(h.stores, baseline["store"]) == ("interrupted", 2)
        # An operator release re-checks everything: the refusal stands.
        deliver(h.run, {"kind": "release", "job_id": job_id})
        drive(
            sup,
            lambda: (
                len(sup.ledger.attempts(job_id)) == 3
                and sup.ledger.job(job_id).state is JobState.BLOCKED
            ),
        )
        assert store_state(h.stores, baseline["store"]) == ("interrupted", 2)
        assert sup.ledger.job(job_id).retries == 1  # refusals are not counted as crashes
    finally:
        sup.ledger.close()


@pytest.mark.hardkill
def test_o11_a_refusal_pins_to_the_writer_and_blocks_if_it_is_not_managed(
    tmp_path: Path, defs: Any, baseline: dict[str, Any]
) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-a": ["kill-after-commit:2"]})
    sup = h.supervisor()
    try:
        job_id, _ = sup.ledger.submit(h.job("slide-a"))
        drive(sup, lambda: sup.ledger.job(job_id).state is JobState.RETRY_WAIT)
    finally:
        sup.ledger.close()
    # The partial store's only writer is now another host's CPU (records rewritten in the test).
    base = h.stores / provenance_log.PROVENANCE / baseline["store"]
    records = provenance_log.read_all(h.stores, baseline["store"])
    for p in base.iterdir():
        p.unlink()
    for r in records:
        provenance_log.record(
            h.stores,
            dataclasses.replace(
                r, placement=dataclasses.replace(r.placement, hostname="writer-host")
            ),
        )
    second = Harness(tmp_path, defs, name="run2")
    sup2 = second.supervisor()
    try:
        job2, _ = sup2.ledger.submit(h.job("slide-a"))
        sup2.run(max_seconds=300)
        job = sup2.ledger.job(job2)
        assert sup2.ledger.pin(job2) == "cpu@writer-host"
        assert (job.state, job.block_reason) == (
            JobState.BLOCKED,
            BlockReason.PINNED_DEVICE_UNAVAILABLE,
        )
        (attempt,) = sup2.ledger.attempts(job2)
        assert attempt.error_code == "CROSS_DEVICE_CONTINUATION" and not attempt.counted
        assert store_state(h.stores, baseline["store"]) == ("interrupted", 2)
    finally:
        sup2.ledger.close()


# --------------------------------------------------------------------------- supervisors

_SUPERVISE = """
import json, sys
from pathlib import Path
from bootstrap import build_supervisor
from domain.orchestration import DeviceClass, StorageReserve, host_slot
cfg = json.loads(sys.argv[1])
slots = tuple(host_slot(DeviceClass.CPU, i, cfg["host"]) for i in range(cfg["cpus"]))
sup = build_supervisor(Path(cfg["run"]), slots=slots, root=Path(cfg["root"]),
                       launcher=tuple(cfg["launcher"]), reserve=StorageReserve(0, 0.0),
                       poll_s=0.1, lease_s=cfg["lease"], cancel_grace_s=5.0,
                       device_lock_directory=Path(cfg["locks"]), extra_env=cfg["env"])
print("SUPERVISING", flush=True)
sup.run(max_seconds=600)
print(json.dumps({"torch": "torch" in sys.modules}), flush=True)
"""


def _external_supervisor(h: Harness, lease: float = 300.0) -> subprocess.Popen[str]:
    cfg = {
        "run": str(h.run),
        "root": str(h.root),
        "locks": str(h.locks),
        "env": h.env,
        "launcher": list(WORKER_COMMAND),
        "cpus": 1,
        "host": socket.gethostname(),
        "lease": lease,
    }
    proc = subprocess.Popen(
        [sys.executable, "-c", _SUPERVISE, json.dumps(cfg)],
        cwd=REPO_ROOT,
        env=child_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None and proc.stdout.readline().strip() == "SUPERVISING"
    return proc


def _wait_running(h: Harness, beats: int = 1, timeout: float = 120) -> Any:
    from infrastructure.ledger import open_reader

    deadline = time.time() + timeout
    while time.time() < deadline:
        reader = open_reader(h.run)
        try:
            running = reader.attempts(states=(AttemptState.RUNNING,))
            if running and running[0].progress.get("heartbeats", 0) >= beats:
                return running[0]
        finally:
            reader.close()
        time.sleep(0.2)
    raise AssertionError("no running attempt")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_second_supervisor_on_the_same_ledger_is_refused(tmp_path: Path, defs: Any) -> None:
    h = Harness(tmp_path, defs)
    sup = h.supervisor()
    try:
        with pytest.raises(LedgerBusyError):
            h.supervisor()
    finally:
        sup.ledger.close()


def _submit(h: Harness, *specs: Any) -> list[str]:
    from infrastructure.ledger import JobLedger

    with JobLedger.open_owner(h.run) as ledger:
        return [ledger.submit(spec)[0] for spec in specs]


@pytest.mark.hardkill
def test_o15_supervisor_sigkill_with_a_live_worker_adopts_it_on_restart(
    tmp_path: Path, defs: Any, baseline: dict[str, Any]
) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-a": ["slow:0.4"]})
    (job_id,) = _submit(h, h.job("slide-a"))
    external = _external_supervisor(h, lease=1.0)
    attempt = _wait_running(h, beats=1)
    os.kill(external.pid, signal.SIGKILL)  # the supervisor dies; its worker does not
    external.communicate(timeout=30)
    time.sleep(1.5)  # the lease expires while the worker is alive
    assert attempt.pid is not None and _alive(attempt.pid)
    sup = h.supervisor()
    try:
        sup.reconcile()
        adopted = [e for e in sup.ledger.events(job_id) if e.kind == "adopted-live-attempt"]
        assert adopted and adopted[0].payload["lease_expired"] is True
        for _ in range(5):  # an expired lease proves nothing: no replacement, no new attempt
            sup.step()
            assert len(sup.ledger.attempts(job_id)) == 1
            assert sup.ledger.job(job_id).state is JobState.RUNNING
        drive(sup, lambda: sup.ledger.job(job_id).state is JobState.SUCCEEDED)
        (only,) = sup.ledger.attempts(job_id)
        assert only.attempt_id == attempt.attempt_id and only.outcome == "succeeded"
        assert (
            sup.ledger.job(job_id).artifact_evidence["content_digest"]
            == (baseline["content_digest"])
        )
        stores = [p.name for p in h.stores.iterdir() if not p.name.startswith(".")]
        assert stores == [baseline["store"]]  # no lost or duplicated artifact
    finally:
        sup.ledger.close()


@pytest.mark.hardkill
def test_o15_supervisor_and_worker_killed_then_full_reconciliation(
    tmp_path: Path, defs: Any, baseline: dict[str, Any]
) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-a": ["slow:0.4"]})
    (job_id,) = _submit(h, h.job("slide-a"))
    external = _external_supervisor(h)
    attempt = _wait_running(h, beats=2)
    os.kill(external.pid, signal.SIGKILL)
    external.communicate(timeout=30)
    assert attempt.pid is not None
    os.killpg(attempt.pid, signal.SIGKILL)  # the orphaned worker dies too
    deadline = time.time() + 30
    while _alive(attempt.pid) and time.time() < deadline:
        time.sleep(0.1)
    sup = h.supervisor()
    try:
        sup.run(max_seconds=300)  # reconciles at start, then retries on the pinned device
        job = sup.ledger.job(job_id)
        assert job.state is JobState.SUCCEEDED and job.retries == 1
        first, second = sup.ledger.attempts(job_id)
        assert first.error_code == "WORKER_CRASH" and first.exit_status is None
        assert sup.ledger.pin(job_id) == HERE
        assert job.artifact_evidence["patches_resumed"] >= 16
        assert job.artifact_evidence["content_digest"] == baseline["content_digest"]
    finally:
        sup.ledger.close()


@pytest.mark.hardkill
def test_ambiguous_process_ownership_is_never_signalled(tmp_path: Path, defs: Any) -> None:
    """After a supervisor crash, a worker whose recorded process identity does not match (pid
    reuse, or a record that cannot be verified) is never signalled; the job waits."""
    h = Harness(tmp_path, defs)
    h.faults({"slide-a": ["slow:0.5"]})
    (job_id,) = _submit(h, h.job("slide-a"))
    external = _external_supervisor(h)
    attempt = _wait_running(h, beats=1)
    os.kill(external.pid, signal.SIGKILL)
    external.communicate(timeout=30)
    sup = h.supervisor()
    try:
        with sup.ledger._write() as c:  # the recorded identity no longer matches the process
            c.execute(
                "UPDATE attempts SET start_token = 'stale' WHERE attempt_id = ?",
                (attempt.attempt_id,),
            )
        deliver(h.run, {"kind": "cancel", "job_id": job_id})
        sup.reconcile()
        for _ in range(5):
            sup.step()
        assert sup.ledger.job(job_id).state is JobState.CANCELLING
        assert "ownership-unknown" in _kinds(sup, job_id)
        assert "sigterm-sent" not in _kinds(sup, job_id)
        assert attempt.pid is not None and _alive(attempt.pid)  # nothing was signalled
        # The worker finishes by itself; its result is ingested and the cancellation honoured
        # only as far as the artifacts allow (finalized: the job succeeded after all).
        drive(sup, lambda: sup.ledger.job(job_id).state in (JobState.SUCCEEDED, JobState.CANCELLED))
        assert len(sup.ledger.attempts(job_id)) == 1
    finally:
        sup.ledger.close()


def test_a_supervisor_process_never_imports_torch(tmp_path: Path, defs: Any) -> None:
    h = Harness(tmp_path, defs)
    (job_id,) = _submit(h, h.job("slide-a"))
    external = _external_supervisor(h)
    out, err = external.communicate(timeout=600)
    assert external.returncode == 0, err[-3000:]
    assert json.loads(out.strip().splitlines()[-1]) == {"torch": False}
    from infrastructure.ledger import open_reader

    reader = open_reader(h.run)
    try:
        assert reader.job(job_id).state is JobState.SUCCEEDED
    finally:
        reader.close()
