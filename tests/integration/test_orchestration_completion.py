"""SPEC-009 Unit 004 review completion conditions O-C1, O-C2 and O-C3 (CPU, synthetic data).

- O-C1: every external scientific input of a MIL job is bound by digest; a change after
  submission is refused (`JOB_INPUT_INTEGRITY`); a change between verification and consumption
  cannot reach training (verified private copies); the WSI of an extraction job is re-checked at
  every chunk commit.
- O-C2: `resources.wall_time_s` is enforced through the ordinary cancellation lifecycle, with a
  persisted deadline, as a failure distinct from a user's cancellation.
- O-C3: reconciliation accepts a finalized artifact only if it is bound to the job's complete
  scientific configuration; valid but scientifically mismatched artifacts are refused.
"""

from __future__ import annotations

import csv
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

from domain.orchestration import AttemptState, BlockReason, JobState  # noqa: E402
from infrastructure.gpu_inventory import DeviceLocks  # noqa: E402
from infrastructure.job_inputs import SNAPSHOT  # noqa: E402
from infrastructure.ledger import JobLedger, open_reader  # noqa: E402
from infrastructure.reconciliation import (  # noqa: E402
    FINALIZED,
    UNASSOCIATED,
    inspect_job_artifact,
)
from infrastructure.supervisor import deliver  # noqa: E402
from tests.orchestration_support import (  # noqa: E402
    REPO_ROOT,
    WORKER_COMMAND,
    Harness,
    child_env,
    cpu_slots,
    definitions_root,
    drive,
    fixture_checkpoint,
    mil_job,
    pipeline_digest_for,
    store_state,
    write_slide,
)

WALL = "JOB_WALL_TIME_EXCEEDED"


@pytest.fixture(scope="module")
def defs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, str]:
    d = tmp_path_factory.mktemp("orchestration-completion")
    ckpt, sha = fixture_checkpoint(d)
    root = definitions_root(d, sha)
    return ckpt, root, pipeline_digest_for(root)


def _kinds(sup: Any, job_id: str) -> list[str]:
    return [e.kind for e in sup.ledger.events(job_id)]


def _beats(sup: Any, job_id: str) -> int:
    attempts = sup.ledger.attempts(job_id)
    return int(attempts[-1].progress.get("heartbeats", 0)) if attempts else 0


# --------------------------------------------------------------------------- MIL fixtures


@pytest.fixture(scope="module")
def stores(defs: Any, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, str]]:
    """Four finalized v2 stores (two per class later), produced once through orchestration."""
    h = Harness(tmp_path_factory.mktemp("mil-stores"), defs)
    sup = h.supervisor(slots=cpu_slots(2))
    try:
        ids = {
            f"slide-{i}": sup.ledger.submit(h.job(f"slide-{i}", seed=i + 40))[0] for i in range(4)
        }
        sup.run(max_seconds=600)
        out = {}
        for slide, job_id in ids.items():
            job = sup.ledger.job(job_id)
            assert job.state is JobState.SUCCEEDED
            out[slide] = str(job.artifact_identity)
        return h.stores, out
    finally:
        sup.ledger.close()


def _mil_inputs(directory: Path, stores: dict[str, str], *, flip: bool = False) -> Path:
    """A `mil-experiment-config/2` with an external split; `flip` swaps the labels."""
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "slide_id",
                "store_id",
                "label",
                "group_id",
                "cohort",
                "site",
                "status",
                "status_reason",
            ]
        )
        for i, (slide, store) in enumerate(sorted(stores.items())):
            label = ("negative", "positive")[(i + int(flip)) % 2]
            w.writerow([slide, store, label, slide, "synthetic", "site-1", "eligible", ""])
    with open(directory / "split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slide_id", "partition"])
        for i, slide in enumerate(sorted(stores)):
            w.writerow([slide, "train" if i < 2 else "validation"])
    text = (
        (REPO_ROOT / "projects/examples/spec009/mil-v2-cpu.yaml")
        .read_text()
        .replace(
            "  strategy: group-stratified@1\n  seed: 7\n"
            "  fractions: {train: 0.6, validation: 0.2, test: 0.2}\n",
            "  strategy: external@1\n  file: split.csv\n",
        )
    )
    config = directory / "mil.yaml"
    config.write_text(text)
    return config


@pytest.fixture(scope="module")
def mil_control(defs: Any, stores: Any, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """An unperturbed MIL training through orchestration: the reference identity."""
    root, ids = stores
    tmp = tmp_path_factory.mktemp("mil-control")
    h = Harness(tmp, defs)
    config = _mil_inputs(tmp / "cfg", ids)
    spec = mil_job(config=config, store_roots=[root], output=tmp / "out", requires=[])
    sup = h.supervisor()
    try:
        job_id, _ = sup.ledger.submit(spec)
        sup.run(max_seconds=600)
        job = sup.ledger.job(job_id)
        assert job.state is JobState.SUCCEEDED, job.error_detail
        (attempt,) = sup.ledger.attempts(job_id)
        return {
            "identity": job.artifact_identity,
            "spec": spec,
            "attempt": attempt,
            "evidence": job.artifact_evidence,
            "config": config,
        }
    finally:
        sup.ledger.close()


# --------------------------------------------------------------------------- O-C1


@pytest.mark.parametrize("role", ["config", "labels", "split"])
def test_oc1_a_mil_input_changed_after_submission_is_refused(
    tmp_path: Path, defs: Any, stores: Any, role: str
) -> None:
    root, ids = stores
    h = Harness(tmp_path, defs)
    config = _mil_inputs(tmp_path / "cfg", ids)
    spec = mil_job(config=config, store_roots=[root], output=tmp_path / "out", requires=[])
    if role == "config":
        with open(config, "a") as f:
            f.write("\n# changed after submission\n")
    elif role == "labels":
        _mil_inputs(tmp_path / "cfg", ids, flip=True)  # same columns, other labels
    else:
        swapped = [f"{s},{'validation' if i < 2 else 'train'}\n" for i, s in enumerate(sorted(ids))]
        (tmp_path / "cfg/split.csv").write_text("slide_id,partition\n" + "".join(swapped))
    sup = h.supervisor()
    try:
        job_id, _ = sup.ledger.submit(spec)
        sup.run(max_seconds=300)
        job = sup.ledger.job(job_id)
        assert (job.state, job.error_code) == (JobState.FAILED, "JOB_INPUT_INTEGRITY")
        assert not (tmp_path / "out" / "checkpoints").exists() or not any(
            p for p in (tmp_path / "out" / "checkpoints").iterdir() if p.name.startswith("pai-")
        )
    finally:
        sup.ledger.close()


def test_oc1_a_change_after_verification_cannot_reach_training(
    tmp_path: Path, defs: Any, stores: Any, mil_control: dict[str, Any]
) -> None:
    root, ids = stores
    h = Harness(tmp_path, defs)
    h.faults({"mil": ["mutate-inputs-after-snapshot"]})
    config = _mil_inputs(tmp_path / "cfg", ids)
    labels_before = (tmp_path / "cfg/labels.csv").read_bytes()
    spec = mil_job(config=config, store_roots=[root], output=tmp_path / "out", requires=[])
    sup = h.supervisor()
    try:
        job_id, _ = sup.ledger.submit(spec)
        sup.run(max_seconds=600)
        job = sup.ledger.job(job_id)
        assert job.state is JobState.SUCCEEDED, job.error_detail
        # The originals were changed after verification ...
        assert (tmp_path / "cfg/labels.csv").read_bytes() != labels_before
        # ... yet training consumed the verified bytes: the very experiment of the control run.
        assert job.artifact_identity == mil_control["identity"]
        assert job.artifact_evidence["dataset_digest"] == mil_control["evidence"]["dataset_digest"]
        (attempt,) = sup.ledger.attempts(job_id)
        copies = Path(attempt.attempt_dir) / SNAPSHOT
        assert (copies / "labels.csv").read_bytes() == labels_before
        assert {p.name for p in copies.iterdir()} == {"config.yaml", "labels.csv", "split.csv"}
        assert all(not os.access(p, os.W_OK) for p in copies.iterdir())  # read-only copies
    finally:
        sup.ledger.close()


def test_oc1_an_extraction_source_modified_during_the_run_fails(tmp_path: Path, defs: Any) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-m": ["mutate-source-after-commit:2"]})
    sup = h.supervisor()
    try:
        job_id, _ = sup.ledger.submit(h.job("slide-m"))
        sup.run(max_seconds=300)
        job = sup.ledger.job(job_id)
        assert (job.state, job.error_code) == (JobState.FAILED, "JOB_INPUT_INTEGRITY")
        assert "modified during the run" in str(job.error_detail)
        (attempt,) = sup.ledger.attempts(job_id)
        assert not attempt.counted
    finally:
        sup.ledger.close()


# --------------------------------------------------------------------------- O-C2


def test_oc2_wall_time_is_a_failure_distinct_from_cancellation(tmp_path: Path, defs: Any) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-t": ["slow:1.5"], "slide-u": ["slow:0.6"]})
    sup = h.supervisor(grace=5.0)
    try:
        # Margins: worker start-up (torch import) takes seconds under load; the deadline must
        # fall after the first chunk commit and long before the run would finish.
        timed, _ = sup.ledger.submit(h.job("slide-t", wall_time_s=8.0))
        drive(sup, lambda: sup.ledger.job(timed).state in (JobState.FAILED, JobState.SUCCEEDED))
        job = sup.ledger.job(timed)
        assert (job.state, job.error_code, job.cancel_reason) == (JobState.FAILED, WALL, "timeout")
        (attempt,) = sup.ledger.attempts(timed)
        assert attempt.deadline is not None and attempt.started is not None
        assert attempt.deadline == pytest.approx(attempt.started + 8.0, abs=0.5)
        assert attempt.ended is not None and attempt.ended >= attempt.deadline
        kinds = _kinds(sup, timed)
        assert kinds.index("wall-time-exceeded") < kinds.index("sigterm-sent")
        assert (attempt.outcome, attempt.error_code) == ("cancelled", "JOB_CANCELLED")
        state, committed = store_state(h.stores, str(job.artifact_identity))
        assert state == "interrupted" and committed >= 1  # committed chunks are kept
        assert sup.ledger.reservations() == []
        # A user's cancellation of the same kind of run stays a cancellation.
        user, _ = sup.ledger.submit(h.job("slide-u", seed=3))
        drive(sup, lambda: _beats(sup, user) >= 1)
        deliver(h.run, {"kind": "cancel", "job_id": user})
        drive(sup, lambda: sup.ledger.job(user).state is JobState.CANCELLED)
        assert sup.ledger.job(user).cancel_reason == "user"
        assert sup.ledger.job(user).error_code is None
    finally:
        sup.ledger.close()


@pytest.mark.hardkill
def test_oc2_a_worker_ignoring_sigterm_is_killed_and_resources_follow_termination(
    tmp_path: Path, defs: Any
) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-h": ["hang-after-commit:1"]})
    sup = h.supervisor(grace=2.0)
    locks = DeviceLocks(h.locks, h.run)
    try:
        job_id, _ = sup.ledger.submit(h.job("slide-h", wall_time_s=8.0))  # after the 1st commit
        drive(sup, lambda: "sigterm-sent" in _kinds(sup, job_id))
        (attempt,) = sup.ledger.attempts(job_id)
        assert attempt.pid is not None
        # Between SIGTERM and SIGKILL the worker lives: its device and reservation stay held.
        assert not locks.free(cpu_slots(1)[0])
        assert len(sup.ledger.reservations()) == 1
        assert sup.ledger.job(job_id).state is JobState.CANCELLING
        drive(sup, lambda: sup.ledger.job(job_id).state is JobState.FAILED)
        (attempt,) = sup.ledger.attempts(job_id)
        assert attempt.signal == signal.SIGKILL and sup.ledger.job(job_id).error_code == WALL
        kinds = _kinds(sup, job_id)
        assert kinds.index("sigterm-sent") < kinds.index("sigkill-sent")
        assert sup.ledger.reservations() == [] and locks.free(cpu_slots(1)[0])
    finally:
        sup.ledger.close()


@pytest.mark.hardkill
def test_oc2_a_timeout_after_publication_keeps_the_valid_artifact(
    tmp_path: Path, defs: Any
) -> None:
    """The publication race: the artifact is finalized just before the deadline acts."""
    h = Harness(tmp_path, defs)
    h.faults({"slide-p": ["hang-after-finalize"]})
    sup = h.supervisor(grace=1.0)
    try:
        job_id, _ = sup.ledger.submit(h.job("slide-p", wall_time_s=14.0))  # after finalize
        drive(sup, lambda: sup.ledger.job(job_id).state in (JobState.SUCCEEDED, JobState.FAILED))
        job = sup.ledger.job(job_id)
        assert job.state is JobState.SUCCEEDED, job.error_detail
        assert job.cancel_reason == "timeout" and job.artifact_evidence["source"] == (
            "reconciliation"
        )
        ended = [e for e in sup.ledger.events(job_id) if e.kind == "attempt-ended"][-1]
        assert ended.payload["reason"] == "timeout"
        assert store_state(h.stores, str(job.artifact_identity))[0] == "finalized"
    finally:
        sup.ledger.close()


_SUPERVISE = """
import json, sys
from pathlib import Path
from bootstrap import build_supervisor
from domain.orchestration import DeviceClass, StorageReserve, host_slot
cfg = json.loads(sys.argv[1])
sup = build_supervisor(Path(cfg["run"]), slots=(host_slot(DeviceClass.CPU, 0, cfg["host"]),),
                       root=Path(cfg["root"]), launcher=tuple(cfg["launcher"]),
                       reserve=StorageReserve(0, 0.0), poll_s=0.1, cancel_grace_s=1.0,
                       device_lock_directory=Path(cfg["locks"]), extra_env=cfg["env"])
print("SUPERVISING", flush=True)
sup.run(max_seconds=600)
"""


def _orphan(h: Harness, spec: Any) -> Any:
    """Submit `spec`, run it under an external supervisor, SIGKILL the supervisor once the
    worker runs: the worker becomes an orphan of this ledger."""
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
    deadline = time.time() + 120
    while time.time() < deadline:
        reader = open_reader(h.run)
        try:
            running = reader.attempts(job_id, (AttemptState.RUNNING,))
            if running and running[0].progress.get("heartbeats", 0) >= 1:
                os.kill(proc.pid, signal.SIGKILL)
                proc.communicate(timeout=30)
                return job_id, running[0]
        finally:
            reader.close()
        time.sleep(0.1)
    raise AssertionError("the worker never ran")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.hardkill
def test_oc2_the_persisted_deadline_survives_a_supervisor_restart(
    tmp_path: Path, defs: Any
) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-r": ["slow:1.5"]})
    job_id, attempt = _orphan(h, h.job("slide-r", wall_time_s=8.0))
    while time.time() < attempt.deadline + 0.5:  # the deadline passes with no supervisor
        time.sleep(0.1)
    sup = h.supervisor(grace=1.0)
    try:
        assert sup.ledger.attempt(attempt.attempt_id).deadline == attempt.deadline  # persisted
        sup.run(max_seconds=120)
        job = sup.ledger.job(job_id)
        assert (job.state, job.error_code) == (JobState.FAILED, WALL)
        kinds = _kinds(sup, job_id)
        assert {"adopted-live-attempt", "wall-time-exceeded", "sigterm-sent"} <= set(kinds)
        assert len(sup.ledger.attempts(job_id)) == 1  # never rescheduled
    finally:
        sup.ledger.close()


@pytest.mark.hardkill
def test_oc2_a_timeout_never_signals_a_process_of_unverifiable_ownership(
    tmp_path: Path, defs: Any
) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-o": ["slow:1.5"]})
    job_id, attempt = _orphan(h, h.job("slide-o", wall_time_s=8.0))
    while time.time() < attempt.deadline + 0.2:  # the deadline passes with no supervisor
        time.sleep(0.1)
    sup = h.supervisor(grace=0.5)
    try:
        with sup.ledger._write() as c:
            c.execute(
                "UPDATE attempts SET start_token = 'stale' WHERE attempt_id = ?",
                (attempt.attempt_id,),
            )
        sup.reconcile()
        for _ in range(10):
            sup.step()
            time.sleep(0.1)
        kinds = _kinds(sup, job_id)
        assert "wall-time-exceeded" in kinds and "ownership-unknown" in kinds
        assert "sigterm-sent" not in kinds and "sigkill-sent" not in kinds
        assert attempt.pid is not None and _alive(attempt.pid)
        assert sup.ledger.job(job_id).state is JobState.CANCELLING  # resources stay held
        assert len(sup.ledger.reservations()) == 1
        drive(sup, lambda: sup.ledger.job(job_id).state in (JobState.SUCCEEDED, JobState.FAILED))
        assert len(sup.ledger.attempts(job_id)) == 1
    finally:
        sup.ledger.close()


# --------------------------------------------------------------------------- O-C3


@pytest.fixture(scope="module")
def produced(defs: Any, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """A valid finalized store (slide-a) and the attempt that wrote it."""
    tmp = tmp_path_factory.mktemp("produced")
    h = Harness(tmp, defs)
    sup = h.supervisor()
    try:
        spec = h.job("slide-a")
        job_id, _ = sup.ledger.submit(spec)
        sup.run(max_seconds=300)
        job = sup.ledger.job(job_id)
        assert job.state is JobState.SUCCEEDED
        (attempt,) = sup.ledger.attempts(job_id)
        return {"h": h, "spec": spec, "store": job.artifact_identity, "attempt": attempt}
    finally:
        sup.ledger.close()


def _reconcile(produced: dict[str, Any], spec: Any) -> Any:
    from bootstrap import plan_recomputer
    from tests.orchestration_support import synthetic_backends

    h = produced["h"]
    return inspect_job_artifact(
        spec,
        reported_identity=produced["store"],
        attempt_ids=[produced["attempt"].attempt_id],
        authorized=lambda _: True,
        definitions_root=h.root,
        recompute_plan=plan_recomputer(h.root, synthetic_backends),
    )


def test_oc3_the_bound_artifact_is_accepted(produced: dict[str, Any]) -> None:
    finding = _reconcile(produced, produced["spec"])
    assert finding.status == FINALIZED, finding.detail
    assert finding.evidence["scientific_binding"] == "verified"


@pytest.mark.parametrize(
    "variant,expected",
    [
        ("other-image", "another image"),
        ("other-stride", "patch plan"),
        ("other-batch-size", "encoder parameter batch_size"),
        ("other-source", "another source"),
        ("pipeline-changed", "pipeline definition changed"),
    ],
)
def test_oc3_a_valid_but_scientifically_mismatched_artifact_is_refused(
    produced: dict[str, Any], tmp_path: Path, variant: str, expected: str
) -> None:
    """Every checksum of the store is valid and the attempt really wrote it; only the job's
    scientific configuration differs. Reconciliation must refuse it."""
    h: Harness = produced["h"]
    spec = produced["spec"]
    work = spec.work
    if variant == "other-image":
        spec = h.job("slide-b", seed=99)
    elif variant == "other-stride":
        spec = dataclasses.replace(
            spec,
            work=dataclasses.replace(
                work, overrides=(("plan", "stride_x", 256), ("plan", "stride_y", 256))
            ),
        )
    elif variant == "other-batch-size":
        spec = dataclasses.replace(
            spec, work=dataclasses.replace(work, overrides=(("embed", "batch_size", 4),))
        )
    elif variant == "other-source":
        other = tmp_path / "slide-a.slide"
        sha = write_slide(other, "slide-a", seed=12345)
        spec = dataclasses.replace(
            spec,
            work=dataclasses.replace(work, source_sha256=sha),
            operational=dataclasses.replace(spec.operational, locator=str(other)),
        )
    else:
        spec = dataclasses.replace(spec, work=dataclasses.replace(work, pipeline_digest="f" * 64))
    finding = _reconcile(produced, spec)
    assert finding.status == UNASSOCIATED
    assert expected in finding.detail, finding.detail


def test_oc3_a_checkpoint_of_another_dataset_is_refused(
    mil_control: dict[str, Any], tmp_path: Path, stores: Any
) -> None:
    """The control checkpoint is valid; a job binding swapped labels must not accept it."""
    from tests.orchestration_support import mil_job as make

    _, ids = stores
    attempt = mil_control["attempt"]
    spec = mil_control["spec"]
    ok = inspect_job_artifact(
        spec,
        reported_identity=mil_control["identity"],
        attempt_ids=[attempt.attempt_id],
        authorized=lambda _: True,
        definitions_root=None,
        attempt_dirs=[Path(attempt.attempt_dir)],
    )
    assert ok.status == FINALIZED, ok.detail
    config = _mil_inputs(tmp_path / "flipped", ids, flip=True)
    flipped = dataclasses.replace(
        make(
            config=config,
            store_roots=list(spec.work.store_roots),
            output=Path(spec.work.output_root),
            requires=[],
        ),
    )
    bad = inspect_job_artifact(
        flipped,
        reported_identity=mil_control["identity"],
        attempt_ids=[attempt.attempt_id],
        authorized=lambda _: True,
        definitions_root=None,
    )
    assert bad.status == UNASSOCIATED and "dataset digest" in bad.detail, bad.detail


def test_oc3_reconciliation_refuses_a_mismatched_artifact_end_to_end(
    tmp_path: Path, defs: Any
) -> None:
    """A worker killed after finalizing: the artifact is accepted only while the job's bound
    source is intact. Here the source is replaced after the run, so the binding can no longer
    be verified: the job blocks instead of succeeding on trust."""
    h = Harness(tmp_path, defs)
    h.faults({"slide-e": ["kill-after-finalize"]})
    spec = h.job("slide-e")
    sup = h.supervisor()
    try:
        job_id, _ = sup.ledger.submit(spec)
        drive(sup, lambda: _beats(sup, job_id) >= 3)
        write_slide(Path(spec.operational.locator), "slide-e", seed=77)  # replaced
        sup.run(max_seconds=300)
        job = sup.ledger.job(job_id)
        assert (job.state, job.block_reason) == (JobState.BLOCKED, BlockReason.OPERATOR)
        assert "source" in str(job.error_detail)
    finally:
        sup.ledger.close()
