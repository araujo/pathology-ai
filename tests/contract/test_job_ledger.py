"""SPEC-009 Unit 004: the SQLite job ledger (O1, O2 and the ledger's own contract).

- Ownership: one writer process (`LedgerBusyError` for the second); readers are read-only.
- Compare-and-set transitions: a lost race writes nothing.
- Idempotent submission (O1): concurrent identical submissions through the inbox give one job.
- Atomic claims (O2): eight processes claiming over one database never double-claim.
- Persistence: retry counters, BUSY waits and backoff deadlines survive reopening.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from domain.errors import LedgerBusyError, LedgerConflictError, LedgerError, NotFoundError
from domain.orchestration import (
    AttemptState,
    BlockReason,
    ComputeRequest,
    DeviceClass,
    ExtractionWork,
    JobKind,
    JobSpec,
    JobState,
    Operational,
    ResourceRequest,
)
from infrastructure.ledger import LEDGER_SCHEMA, JobLedger, open_reader
from infrastructure.supervisor import deliver, ingest_inbox
from tests.orchestration_support import REPO_ROOT, child_env

TRIALS = int(os.environ.get("PATHOLOGY_AI_STRESS_TRIALS", "3"))


def job(image: str = "slide-1", disk: int = 100) -> JobSpec:
    return JobSpec(
        kind=JobKind.EXTRACTION,
        work=ExtractionWork(
            pipeline="p@2.0.0",
            pipeline_digest="b" * 64,
            overrides=(),
            image_id=image,
            source_sha256="a" * 64,
            scene=None,
            output_root="/stores",
        ),
        compute=ComputeRequest(DeviceClass.CPU),
        resources=ResourceRequest(disk_bytes=disk),
        authorization=None,
        requires=(),
        operational=Operational(locator=f"/data/{image}"),
    )


def _claim(ledger: JobLedger, job_id: str, attempt: str, slot: str = "cpu-0") -> None:
    ledger.claim(
        job_id,
        attempt_id=attempt,
        slot=slot,
        physical_device="cpu@h",
        device="cpu",
        host="h",
        attempt_dir=f"/attempts/{attempt}",
        lease_expiry=1e12,
        filesystem="fs",
        reserve_bytes=100,
    )


def test_one_owner_and_read_only_readers(tmp_path: Path) -> None:
    with JobLedger.open_owner(tmp_path) as ledger:
        with pytest.raises(LedgerBusyError):
            JobLedger.open_owner(tmp_path)
        code = (
            "import sys; from pathlib import Path\n"
            "from infrastructure.ledger import JobLedger\n"
            "from domain.errors import LedgerBusyError\n"
            "try:\n    JobLedger.open_owner(Path(sys.argv[1]))\n"
            "except LedgerBusyError:\n    print('BUSY')\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", code, str(tmp_path)],
            cwd=REPO_ROOT,
            env=child_env(),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert out.stdout.strip() == "BUSY", out.stderr
        ledger.submit(job())
        reader = open_reader(tmp_path)
        try:
            assert [j.state for j in reader.jobs()] == [JobState.QUEUED]
            with pytest.raises(sqlite3.OperationalError):
                reader._conn.execute("DELETE FROM jobs")
        finally:
            reader.close()
    assert (tmp_path / ".locks" / "ledger.lock").exists()  # never removed
    with JobLedger.open_owner(tmp_path) as again:  # released on close
        assert again.meta("schema") == LEDGER_SCHEMA == "pathology-ai.ledger/2"
        mode = again._conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode == "wal"


def test_a_superseded_ledger_schema_is_refused(tmp_path: Path) -> None:
    """Ledger /2 (wall-time deadlines, cancellation reasons) never reinterprets a /1 ledger."""
    with JobLedger.open_owner(tmp_path) as ledger:
        ledger.set_meta("schema", "pathology-ai.ledger/1")
    with pytest.raises(LedgerError, match="unknown ledger schema"):
        JobLedger.open_owner(tmp_path)


def test_unknown_schema_is_refused(tmp_path: Path) -> None:
    with JobLedger.open_owner(tmp_path) as ledger:
        ledger.set_meta("schema", "pathology-ai.ledger/99")
    with pytest.raises(LedgerError, match="unknown ledger schema"):
        JobLedger.open_owner(tmp_path)


def test_submission_is_idempotent_and_prerequisites_must_exist(tmp_path: Path) -> None:
    with JobLedger.open_owner(tmp_path) as ledger:
        j = job()
        assert ledger.submit(j) == (j.job_id, True)
        assert ledger.submit(j) == (j.job_id, False)
        kinds = [e.kind for e in ledger.events(j.job_id)]
        assert kinds == ["submitted", "duplicate-submission"]
        assert len(ledger.jobs()) == 1


def test_compare_and_set_transitions(tmp_path: Path) -> None:
    with JobLedger.open_owner(tmp_path) as ledger:
        j = job()
        ledger.submit(j)
        _claim(ledger, j.job_id, "a1")
        with pytest.raises(LedgerConflictError):
            _claim(ledger, j.job_id, "a2")  # not QUEUED any more: nothing written
        assert [a.attempt_id for a in ledger.attempts(j.job_id)] == ["a1"]
        assert len(ledger.reservations()) == 1
        with pytest.raises(LedgerConflictError):
            ledger.transition(j.job_id, JobState.QUEUED, JobState.CANCELLED)
        ledger.started("a1", pid=123, start_token="t", lease_expiry=1e12)
        assert ledger.job(j.job_id).state is JobState.RUNNING
        row = ledger.end_attempt(
            "a1",
            exit_status=None,
            signal=9,
            outcome=None,
            error_code="WORKER_CRASH",
            error_detail=None,
            disposition="retry",
            counted=True,
            contaminated=False,
            job_state=JobState.RETRY_WAIT,
            job_fields={"retries": 1, "not_before": 5.0},
        )
        assert (row.state, row.retries, row.not_before) == (JobState.RETRY_WAIT, 1, 5.0)
        assert ledger.reservations() == []  # released with the attempt
        with pytest.raises(LedgerConflictError):
            ledger.end_attempt(
                "a1",
                exit_status=0,
                signal=None,
                outcome=None,
                error_code=None,
                error_detail=None,
                disposition="x",
                counted=False,
                contaminated=False,
                job_state=JobState.QUEUED,
            )
        with pytest.raises(NotFoundError):
            ledger.job("pai-job-" + "0" * 32)


def test_counters_and_deadlines_survive_reopening(tmp_path: Path) -> None:
    with JobLedger.open_owner(tmp_path) as ledger:
        j = job()
        ledger.submit(j)
        ledger.update_job(j.job_id, retries=2, busy_count=3, busy_waited=14.0, not_before=99.5)
        ledger.set_pin(j.job_id, "cpu@h", "provenance")
        with pytest.raises(LedgerConflictError):
            ledger.set_pin(j.job_id, "cpu@other", "provenance")
        ledger.transition(
            j.job_id,
            JobState.QUEUED,
            JobState.BLOCKED,
            block_reason=BlockReason.AUTHORIZATION.value,
        )
    with JobLedger.open_owner(tmp_path) as ledger:
        row = ledger.job(j.job_id)
        assert (row.retries, row.busy_count, row.busy_waited, row.not_before) == (2, 3, 14.0, 99.5)
        assert row.block_reason is BlockReason.AUTHORIZATION
        assert ledger.pin(j.job_id) == "cpu@h"


def test_cancellation_of_queued_and_active_jobs(tmp_path: Path) -> None:
    with JobLedger.open_owner(tmp_path) as ledger:
        queued, active = job("q"), job("r")
        ledger.submit(queued)
        ledger.submit(active)
        _claim(ledger, active.job_id, "a1")
        assert ledger.request_cancel(queued.job_id).state is JobState.CANCELLED
        assert ledger.request_cancel(active.job_id).state is JobState.CANCELLING
        assert ledger.request_cancel(queued.job_id).state is JobState.CANCELLED  # no-op
        assert ledger.attempts(queued.job_id) == []


# --------------------------------------------------------------------------- O1


_SUBMIT = """
import json, sys
from pathlib import Path
from domain.errors import LedgerBusyError
from infrastructure.ledger import JobLedger
from infrastructure.supervisor import deliver, ingest_inbox
run, doc = Path(sys.argv[1]), json.loads(sys.argv[2])
print("READY", flush=True)
sys.stdin.readline()
deliver(run, {"kind": "submit", "jobs": [doc]})
try:
    ledger = JobLedger.open_owner(run)
except LedgerBusyError:
    print("DELIVERED", flush=True)
else:
    ingest_inbox(ledger, run)
    ledger.close()
    print("APPLIED", flush=True)
"""


def _concurrent_submissions(run: Path, processes: int) -> None:
    doc = json.dumps(job().document())
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _SUBMIT, str(run), doc],
            cwd=REPO_ROOT,
            env=child_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(processes)
    ]
    for p in procs:
        assert p.stdout is not None and p.stdout.readline().strip() == "READY"
    for p in procs:  # release them together
        assert p.stdin is not None
        p.stdin.write("go\n")
        p.stdin.flush()
    for p in procs:
        out, err = p.communicate(timeout=120)
        assert p.returncode == 0, err[-2000:]
        assert out.strip() in ("APPLIED", "DELIVERED")


def _assert_one_job(run: Path, processes: int) -> None:
    with JobLedger.open_owner(run) as ledger:
        ingest_inbox(ledger, run)  # anything delivered while another process applied
        jobs = ledger.jobs()
        assert [j.job_id for j in jobs] == [job().job_id]
        kinds = [e.kind for e in ledger.events(job().job_id)]
        assert kinds.count("submitted") == 1
        assert kinds.count("duplicate-submission") == processes - 1
        assert not list((run / "inbox").glob("*.json"))  # every request processed once


def test_o1_concurrent_identical_submissions_give_one_job(tmp_path: Path) -> None:
    _concurrent_submissions(tmp_path, 8)
    _assert_one_job(tmp_path, 8)


@pytest.mark.stress
@pytest.mark.parametrize("trial", range(TRIALS))
def test_o1_stress_concurrent_submissions(tmp_path: Path, trial: int) -> None:
    for _ in range(100 // max(1, TRIALS) or 1):
        run = tmp_path / f"r{_}"
        _concurrent_submissions(run, 8)
        _assert_one_job(run, 8)


def test_inbox_requests_are_delivered_when_a_supervisor_owns_the_ledger(tmp_path: Path) -> None:
    with JobLedger.open_owner(tmp_path) as owner:
        deliver(tmp_path, {"kind": "submit", "jobs": [job().document()]})
        assert owner.jobs() == []  # nothing applied behind the owner's back
        applied = ingest_inbox(owner, tmp_path)
        assert applied[0]["jobs"][0]["created"] is True
        assert [j.job_id for j in owner.jobs()] == [job().job_id]


# --------------------------------------------------------------------------- O2


_CLAIMER = """
import json, sys
from pathlib import Path
from domain.errors import LedgerConflictError
from infrastructure.ledger import JobLedger
path, me, ids = Path(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3])
# Defence in depth: bypass ledger ownership and race on the database itself.
ledger = JobLedger._open(path, owner=None)
print("READY", flush=True)
sys.stdin.readline()
won = []
for i, job_id in enumerate(ids):
    try:
        ledger.claim(job_id, attempt_id=f"{me}-{i}", slot=me, physical_device="cpu@h",
                     device="cpu", host="h", attempt_dir="/x", lease_expiry=1e12,
                     filesystem="fs", reserve_bytes=1)
        won.append(job_id)
    except LedgerConflictError:
        pass
print(json.dumps(won), flush=True)
"""


def _claim_race(run: Path, jobs: int) -> None:
    with JobLedger.open_owner(run) as ledger:
        ids = [ledger.submit(job(f"s{i}"))[0] for i in range(jobs)]
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _CLAIMER, str(run / "ledger.sqlite"), f"w{n}", json.dumps(ids)],
            cwd=REPO_ROOT,
            env=child_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for n in range(8)
    ]
    for p in procs:
        assert p.stdout is not None and p.stdout.readline().strip() == "READY"
    for p in procs:
        assert p.stdin is not None
        p.stdin.write("go\n")
        p.stdin.flush()
    won: list[str] = []
    for p in procs:
        out, err = p.communicate(timeout=120)
        assert p.returncode == 0, err[-2000:]
        won += json.loads(out.strip().splitlines()[-1])
    assert sorted(won) == sorted(ids)  # every job claimed exactly once
    reader = open_reader(run)
    try:
        attempts = reader.attempts()
        assert len(attempts) == jobs and {a.state for a in attempts} == {AttemptState.CLAIMED}
        assert {a.job_id for a in attempts} == set(ids)
        assert all(j.state is JobState.CLAIMED for j in reader.jobs())
        assert len(reader.reservations()) == jobs
    finally:
        reader.close()


def test_o2_eight_claimers_never_double_claim(tmp_path: Path) -> None:
    _claim_race(tmp_path, 40)


@pytest.mark.stress
@pytest.mark.parametrize("trial", range(TRIALS))
def test_o2_stress_claim_races(tmp_path: Path, trial: int) -> None:
    _claim_race(tmp_path, 100)
