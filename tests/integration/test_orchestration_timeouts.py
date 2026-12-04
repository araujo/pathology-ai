"""SPEC-009 Unit 005-A, work package B: deterministic wall-time tests (B-T01–B-T10; O-G3, Q-V11).

The five O-C2 tests of `test_orchestration_completion.py` depended on wall-clock margins measured
from worker launch (one failed under load in the Unit 005-A stress run 1). They were retired after
review condition C-A3, once these tests demonstrated equivalent or stronger coverage (traceability:
Unit 005-A report §16); their round A failure evidence is preserved unchanged. These versions remove
every timing assumption:
- **Injected clock** (`SteppedClock`): the supervisor's and the ledger's clock is real time plus an
  offset only the test advances. A deadline or a grace period is crossed by `advance`, never by
  sleeping; without an `advance` it is never crossed, however slow the host is.
- **Readiness barriers** (`tests.orchestration_worker` hold faults): the worker announces `held` at
  a known point (still starting up; after its first chunk commit; after finalization) and waits
  there until the test releases it (or SIGTERM, where production would honour it).
- **State-transition assertions**: each test asserts the ledger states and the ordered events.

Production semantics are unchanged: the deadline is `launch + wall_time_s` (it includes worker
start-up), persisted per attempt, enforced through the ordinary cancellation lifecycle, and a
timeout (`JOB_WALL_TIME_EXCEEDED`) is never retried.
"""

from __future__ import annotations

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

from domain.orchestration import AttemptState, JobState  # noqa: E402
from infrastructure.attempts import read_progress  # noqa: E402
from infrastructure.gpu_inventory import DeviceLocks  # noqa: E402
from infrastructure.ledger import JobLedger, open_reader  # noqa: E402
from infrastructure.supervisor import deliver  # noqa: E402
from tests.orchestration_support import (  # noqa: E402
    REPO_ROOT,
    WORKER_COMMAND,
    Harness,
    SteppedClock,
    child_env,
    cpu_slots,
    definitions_root,
    drive,
    fixture_checkpoint,
    pipeline_digest_for,
    store_state,
    wait_for,
)

WALL = "JOB_WALL_TIME_EXCEEDED"
LONG = 3600.0  # never reached in real time: only `advance` crosses it
GRACE = 600.0  # likewise for SIGTERM -> SIGKILL


@pytest.fixture(scope="module")
def defs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, str]:
    d = tmp_path_factory.mktemp("orchestration-timeouts")
    ckpt, sha = fixture_checkpoint(d)
    root = definitions_root(d, sha)
    return ckpt, root, pipeline_digest_for(root)


def _kinds(sup: Any, job_id: str) -> list[str]:
    return [e.kind for e in sup.ledger.events(job_id)]


def _attempt_dir(sup: Any, job_id: str) -> Path:
    drive(sup, lambda: bool(sup.ledger.attempts(job_id)))
    return Path(sup.ledger.attempts(job_id)[-1].attempt_dir)


def _terminal(sup: Any, job_id: str) -> bool:
    return sup.ledger.job(job_id).state in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED)


def _steps(sup: Any, n: int = 10) -> None:
    for _ in range(n):
        sup.step()
        time.sleep(0.05)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _before(kinds: list[str], first: str, then: str) -> bool:
    return first in kinds and then in kinds and kinds.index(first) < kinds.index(then)


# --------------------------------------------------------------------------- in-process supervisor


def test_bt01_normal_completion_before_the_deadline(tmp_path: Path, defs: Any) -> None:
    h, clock = Harness(tmp_path, defs), SteppedClock()
    sup = h.supervisor(clock=clock)
    try:
        job_id, _ = sup.ledger.submit(h.job("slide-n", wall_time_s=LONG))
        drive(sup, lambda: _terminal(sup, job_id))
        job = sup.ledger.job(job_id)
        assert job.state is JobState.SUCCEEDED and job.cancel_reason is None
        (attempt,) = sup.ledger.attempts(job_id)
        assert attempt.started is not None and attempt.deadline is not None
        # Measured from launch (worker start-up included), on the injected clock.
        assert attempt.deadline == pytest.approx(attempt.started + LONG, abs=1.0)
        assert "wall-time-exceeded" not in _kinds(sup, job_id)
        assert sup.ledger.reservations() == []
    finally:
        sup.ledger.close()


def test_bt02_deadline_exceeded_during_worker_start_up(tmp_path: Path, defs: Any) -> None:
    h, clock = Harness(tmp_path, defs), SteppedClock()
    h.faults({"slide-b": ["hold-before-start"]})
    sup = h.supervisor(clock=clock, grace=GRACE)
    locks = DeviceLocks(h.locks, h.run)
    try:
        job_id, _ = sup.ledger.submit(h.job("slide-b", wall_time_s=LONG))
        directory = _attempt_dir(sup, job_id)
        wait_for(directory / "held")  # the process runs, but has not started its work
        (attempt,) = sup.ledger.attempts(job_id)
        assert not read_progress(directory, attempt.attempt_id).records
        _steps(sup, 5)
        assert sup.ledger.job(job_id).state is JobState.RUNNING  # no advance: no deadline
        clock.advance(LONG + 1)
        drive(sup, lambda: _terminal(sup, job_id))
        job = sup.ledger.job(job_id)
        assert (job.state, job.error_code, job.cancel_reason) == (JobState.FAILED, WALL, "timeout")
        (attempt,) = sup.ledger.attempts(job_id)
        assert attempt.signal == signal.SIGTERM  # default action during start-up
        kinds = _kinds(sup, job_id)
        assert _before(kinds, "wall-time-exceeded", "sigterm-sent")
        assert "sigkill-sent" not in kinds  # the grace period was never crossed
        assert sup.ledger.reservations() == [] and locks.free(cpu_slots(1)[0])
    finally:
        sup.ledger.close()


def test_bt03_deadline_exceeded_during_computation(tmp_path: Path, defs: Any) -> None:
    h, clock = Harness(tmp_path, defs), SteppedClock()
    h.faults({"slide-t": ["hold-after-commit:1"]})
    sup = h.supervisor(clock=clock, grace=GRACE)
    try:
        job_id, _ = sup.ledger.submit(h.job("slide-t", wall_time_s=LONG))
        wait_for(_attempt_dir(sup, job_id) / "held")  # one chunk committed, mid-run
        clock.advance(LONG + 1)
        drive(sup, lambda: _terminal(sup, job_id))
        job = sup.ledger.job(job_id)
        assert (job.state, job.error_code, job.cancel_reason) == (JobState.FAILED, WALL, "timeout")
        (attempt,) = sup.ledger.attempts(job_id)
        assert (attempt.outcome, attempt.error_code) == ("cancelled", "JOB_CANCELLED")
        assert attempt.deadline is not None and attempt.started is not None
        assert attempt.deadline == pytest.approx(attempt.started + LONG, abs=1.0)
        assert attempt.ended is not None and attempt.ended >= attempt.deadline
        kinds = _kinds(sup, job_id)
        assert _before(kinds, "wall-time-exceeded", "sigterm-sent")
        assert "sigkill-sent" not in kinds  # cooperative stop at the next chunk boundary
        state, committed = store_state(h.stores, str(job.artifact_identity))
        assert state == "interrupted" and committed >= 1  # committed chunks are kept
        assert sup.ledger.reservations() == []
    finally:
        sup.ledger.close()


def test_bt06_timeout_during_artifact_publication(tmp_path: Path, defs: Any) -> None:
    """The publication race: finalized, then the deadline acts while the worker still lives."""
    h, clock = Harness(tmp_path, defs), SteppedClock()
    h.faults({"slide-p": ["hold-after-finalize"]})
    sup = h.supervisor(clock=clock, grace=GRACE)
    try:
        job_id, _ = sup.ledger.submit(h.job("slide-p", wall_time_s=LONG))
        wait_for(_attempt_dir(sup, job_id) / "held")  # the manifest is written
        clock.advance(LONG + 1)
        drive(sup, lambda: "sigterm-sent" in _kinds(sup, job_id))
        _steps(sup)
        assert sup.ledger.job(job_id).state is JobState.CANCELLING  # SIGTERM ignored; in grace
        clock.advance(GRACE)
        drive(sup, lambda: _terminal(sup, job_id))
        job = sup.ledger.job(job_id)
        assert job.state is JobState.SUCCEEDED, job.error_detail
        assert job.cancel_reason == "timeout"
        assert job.artifact_evidence["source"] == "reconciliation"
        ended = [e for e in sup.ledger.events(job_id) if e.kind == "attempt-ended"][-1]
        assert ended.payload["reason"] == "timeout"
        assert _before(_kinds(sup, job_id), "sigterm-sent", "sigkill-sent")
        assert store_state(h.stores, str(job.artifact_identity))[0] == "finalized"
    finally:
        sup.ledger.close()


def test_bt07_worker_termination_and_resource_release(tmp_path: Path, defs: Any) -> None:
    h, clock = Harness(tmp_path, defs), SteppedClock()
    h.faults({"slide-h": ["hold-ignore-term-after-commit:1"]})
    sup = h.supervisor(clock=clock, grace=GRACE)
    locks = DeviceLocks(h.locks, h.run)
    try:
        job_id, _ = sup.ledger.submit(h.job("slide-h", wall_time_s=LONG))
        wait_for(_attempt_dir(sup, job_id) / "held")
        clock.advance(LONG + 1)
        drive(sup, lambda: "sigterm-sent" in _kinds(sup, job_id))
        _steps(sup, 20)  # however long this takes in real time, the grace has not elapsed
        (attempt,) = sup.ledger.attempts(job_id)
        assert attempt.pid is not None and _alive(attempt.pid)
        assert "sigkill-sent" not in _kinds(sup, job_id)
        assert sup.ledger.job(job_id).state is JobState.CANCELLING
        assert not locks.free(cpu_slots(1)[0]) and len(sup.ledger.reservations()) == 1
        clock.advance(GRACE)
        drive(sup, lambda: _terminal(sup, job_id))
        (attempt,) = sup.ledger.attempts(job_id)
        job = sup.ledger.job(job_id)
        assert (job.state, job.error_code) == (JobState.FAILED, WALL)
        assert attempt.signal == signal.SIGKILL
        assert _before(_kinds(sup, job_id), "sigterm-sent", "sigkill-sent")
        assert sup.ledger.reservations() == [] and locks.free(cpu_slots(1)[0])
    finally:
        sup.ledger.close()


def test_bt09_timeout_is_distinct_from_user_cancellation(tmp_path: Path, defs: Any) -> None:
    h, clock = Harness(tmp_path, defs), SteppedClock()
    h.faults({"slide-t": ["hold-after-commit:1"], "slide-u": ["hold-after-commit:1"]})
    sup = h.supervisor(slots=cpu_slots(2), clock=clock, grace=GRACE)
    try:
        timed, _ = sup.ledger.submit(h.job("slide-t", wall_time_s=LONG))
        user, _ = sup.ledger.submit(h.job("slide-u", seed=3))
        for job_id in (timed, user):
            wait_for(_attempt_dir(sup, job_id) / "held")
        deliver(h.run, {"kind": "cancel", "job_id": user})
        drive(sup, lambda: _terminal(sup, user))
        u = sup.ledger.job(user)
        assert (u.state, u.cancel_reason, u.error_code) == (JobState.CANCELLED, "user", None)
        assert sup.ledger.job(timed).state is JobState.RUNNING  # its deadline is not crossed
        clock.advance(LONG + 1)
        drive(sup, lambda: _terminal(sup, timed))
        t = sup.ledger.job(timed)
        assert (t.state, t.error_code, t.cancel_reason) == (JobState.FAILED, WALL, "timeout")
        assert "wall-time-exceeded" not in _kinds(sup, user)
        assert "wall-time-exceeded" in _kinds(sup, timed)
    finally:
        sup.ledger.close()


@pytest.mark.hardkill
def test_bt10_retry_gets_a_fresh_persisted_deadline_and_a_timeout_is_never_retried(
    tmp_path: Path, defs: Any
) -> None:
    h, clock = Harness(tmp_path, defs), SteppedClock()
    h.faults({"slide-x": ["kill-after-commit:1", "hold-after-commit:1"]})
    sup = h.supervisor(clock=clock, grace=GRACE)
    try:
        job_id, _ = sup.ledger.submit(h.job("slide-x", wall_time_s=LONG))
        drive(sup, lambda: len(sup.ledger.attempts(job_id)) == 2)
        wait_for(Path(sup.ledger.attempts(job_id)[-1].attempt_dir) / "held")
        first, second = sup.ledger.attempts(job_id)
        assert first.signal == signal.SIGKILL and sup.ledger.job(job_id).retries == 1
        assert first.deadline is not None and second.deadline is not None
        assert second.started is not None and second.deadline > first.deadline
        assert second.deadline == pytest.approx(second.started + LONG, abs=1.0)
        reader = open_reader(h.run)
        try:  # persisted: another reader of the ledger sees the same deadline
            assert reader.attempt(second.attempt_id).deadline == second.deadline
        finally:
            reader.close()
        clock.advance(LONG + 1)
        drive(sup, lambda: _terminal(sup, job_id))
        job = sup.ledger.job(job_id)
        assert (job.state, job.error_code) == (JobState.FAILED, WALL)
        _steps(sup)
        assert len(sup.ledger.attempts(job_id)) == 2 and sup.ledger.job(job_id).retries == 1
    finally:
        sup.ledger.close()


def test_bt11_the_real_clock_path_enforces_the_deadline(tmp_path: Path, defs: Any) -> None:
    """No injected clock: the production `time.time` path. The worker is held after its first
    commit until signalled, so the outcome cannot depend on host speed: wherever the 3 s deadline
    falls (start-up or computation), the job ends as a wall-time failure. Ordering only."""
    h = Harness(tmp_path, defs)
    h.faults({"slide-w": ["hold-after-commit:1"]})
    sup = h.supervisor(grace=GRACE)
    try:
        job_id, _ = sup.ledger.submit(h.job("slide-w", wall_time_s=3.0))
        drive(sup, lambda: _terminal(sup, job_id))
        job = sup.ledger.job(job_id)
        assert (job.state, job.error_code, job.cancel_reason) == (JobState.FAILED, WALL, "timeout")
        (attempt,) = sup.ledger.attempts(job_id)
        assert attempt.ended is not None and attempt.deadline is not None
        assert attempt.ended >= attempt.deadline
        assert _before(_kinds(sup, job_id), "wall-time-exceeded", "sigterm-sent")
        assert sup.ledger.reservations() == []
    finally:
        sup.ledger.close()


# --------------------------------------------------------------------------- supervisor restarts

_SUPERVISE = """
import json, sys
from pathlib import Path
from bootstrap import build_supervisor
from domain.orchestration import DeviceClass, StorageReserve, host_slot
cfg = json.loads(sys.argv[1])
sup = build_supervisor(Path(cfg["run"]), slots=(host_slot(DeviceClass.CPU, 0, cfg["host"]),),
                       root=Path(cfg["root"]), launcher=tuple(cfg["launcher"]),
                       reserve=StorageReserve(0, 0.0), poll_s=0.1, cancel_grace_s=600.0,
                       device_lock_directory=Path(cfg["locks"]), extra_env=cfg["env"])
print("SUPERVISING", flush=True)
sup.run(max_seconds=600)
"""


def _orphan_held(h: Harness, spec: Any) -> tuple[str, Any]:
    """Run `spec` under an external supervisor until its worker is held at the barrier, then
    SIGKILL that supervisor: the held worker is an orphan of the ledger."""
    with JobLedger.open_owner(h.run) as ledger:
        job_id, _ = ledger.submit(spec)
    cfg = {
        "run": str(h.run),
        "root": str(h.root),
        "locks": str(h.locks),
        "env": h.env,
        "launcher": list(WORKER_COMMAND),
        "host": socket.gethostname(),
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
    try:
        deadline = time.time() + 240
        while True:
            assert time.time() < deadline, "the worker never reached the barrier"
            reader = open_reader(h.run)
            try:
                running = reader.attempts(job_id, (AttemptState.RUNNING,))
            finally:
                reader.close()
            if running and (Path(running[0].attempt_dir) / "held").exists():
                break
            time.sleep(0.05)
    finally:
        os.kill(proc.pid, signal.SIGKILL)
        proc.communicate(timeout=30)
    return job_id, running[0]


@pytest.mark.hardkill
def test_bt04_supervisor_restart_before_the_deadline(tmp_path: Path, defs: Any) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-r": ["hold-after-commit:1"]})
    job_id, attempt = _orphan_held(h, h.job("slide-r", wall_time_s=LONG))
    sup = h.supervisor(clock=SteppedClock(), grace=GRACE)  # real time: before the deadline
    try:
        sup.reconcile()
        _steps(sup)
        assert sup.ledger.attempt(attempt.attempt_id).deadline == attempt.deadline
        kinds = _kinds(sup, job_id)
        assert "adopted-live-attempt" in kinds and "wall-time-exceeded" not in kinds
        assert sup.ledger.job(job_id).state is JobState.RUNNING
        (Path(attempt.attempt_dir) / "release").write_text("")
        drive(sup, lambda: _terminal(sup, job_id))
        job = sup.ledger.job(job_id)
        assert job.state is JobState.SUCCEEDED and job.cancel_reason is None, job.error_detail
        assert len(sup.ledger.attempts(job_id)) == 1  # adopted, never rescheduled
    finally:
        sup.ledger.close()


@pytest.mark.hardkill
def test_bt05_supervisor_restart_after_the_deadline(tmp_path: Path, defs: Any) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-r": ["hold-after-commit:1"]})
    job_id, attempt = _orphan_held(h, h.job("slide-r", wall_time_s=LONG))
    clock = SteppedClock()
    clock.advance(LONG + 1)  # the deadline passed while no supervisor ran
    sup = h.supervisor(clock=clock, grace=GRACE)
    try:
        assert sup.ledger.attempt(attempt.attempt_id).deadline == attempt.deadline  # persisted
        sup.reconcile()  # start-up: adopt the live worker
        drive(sup, lambda: _terminal(sup, job_id))
        job = sup.ledger.job(job_id)
        assert (job.state, job.error_code, job.cancel_reason) == (JobState.FAILED, WALL, "timeout")
        kinds = _kinds(sup, job_id)
        assert _before(kinds, "adopted-live-attempt", "wall-time-exceeded")
        assert _before(kinds, "wall-time-exceeded", "sigterm-sent")
        assert len(sup.ledger.attempts(job_id)) == 1  # never rescheduled
    finally:
        sup.ledger.close()


@pytest.mark.hardkill
def test_bt08_a_timeout_never_signals_a_process_of_unverifiable_ownership(
    tmp_path: Path, defs: Any
) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-o": ["hold-after-commit:1"]})
    job_id, attempt = _orphan_held(h, h.job("slide-o", wall_time_s=LONG))
    clock = SteppedClock()
    clock.advance(LONG + 1)
    sup = h.supervisor(clock=clock, grace=GRACE)
    try:
        with sup.ledger._write() as c:
            c.execute(
                "UPDATE attempts SET start_token = 'stale' WHERE attempt_id = ?",
                (attempt.attempt_id,),
            )
        sup.reconcile()
        _steps(sup)
        clock.advance(GRACE)  # even past the grace period: nothing may be signalled
        _steps(sup)
        kinds = _kinds(sup, job_id)
        assert "wall-time-exceeded" in kinds and "ownership-unknown" in kinds
        assert "sigterm-sent" not in kinds and "sigkill-sent" not in kinds
        assert attempt.pid is not None and _alive(attempt.pid)
        assert sup.ledger.job(job_id).state is JobState.CANCELLING  # resources stay held
        assert len(sup.ledger.reservations()) == 1
        (Path(attempt.attempt_dir) / "release").write_text("")  # the worker ends on its own
        drive(sup, lambda: _terminal(sup, job_id))
        job = sup.ledger.job(job_id)
        # Never signalled, the worker completed: its verified, finalized artifact is kept.
        assert job.state is JobState.SUCCEEDED, job.error_detail
        assert len(sup.ledger.attempts(job_id)) == 1 and sup.ledger.reservations() == []
    finally:
        sup.ledger.close()
