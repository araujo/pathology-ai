"""SPEC-009 Unit 004 §11.2 = Unit 005 B13–B17: orchestration on 1, 2, 4, 8 and 16 real GPUs.

Executable since Unit 005-A. Each runs only on an NVIDIA host with at least that many (free,
permitted) GPUs, under a reviewed authorization with a campaign binding
(`tests/hardware_support.py`); otherwise BLOCKED BY HARDWARE, never passed. The progressive matrix
is conditional on the hardware actually present: nothing about AGDX is assumed (Q-V1).

Workload per stage N (spec 009-005 §8): k x N independent synthetic-slide extraction jobs (k = 4)
under the strict fixture v2 pipeline, and N independent synthetic MIL experiments (one GPU each),
through the production supervisor composition (`bootstrap.build_supervisor`, as
`pathology-ai-orchestrate run` uses) and test workers running the production CUDA runtime. No DDP,
no distributed MIL training; no global exactly-once claim. Metrics are measured, never thresholds.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from tests.hardware_support import (
    FINDING_BITWISE,
    FINDING_COORDINATION,
    PhaseClock,
    ResourceSampler,
    Session,
    authorized,
    cuda_job,
    drive_measured,
    hardware_harness,
    stage_metrics,
)

pytestmark = pytest.mark.cuda
K = 4  # extraction jobs per GPU per stage


def _terminal(sup: Any, job_ids: list[str]) -> bool:
    from domain.orchestration import JobState

    done = (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED)
    return all(sup.ledger.job(j).state in done for j in job_ids)


def _concurrency_guard(sup: Any, peak: dict[str, Any]) -> None:
    """Coordination invariants at every step: at most one live attempt per GPU slot."""
    from domain.orchestration import AttemptState

    live = sup.ledger.attempts(states=(AttemptState.CLAIMED, AttemptState.RUNNING))
    slots = [a.slot for a in live]
    assert len(slots) == len(set(slots)), f"[{FINDING_COORDINATION}] a GPU slot was shared"
    peak["running"] = max(peak.get("running", 0), len(live))
    peak["reserved"] = max(peak.get("reserved", 0), len(sup.ledger.reservations()))


class _Guarded:
    def __init__(self, sup: Any, peak: dict[str, Any]) -> None:
        self.sup, self.peak = sup, peak

    def step(self) -> None:
        self.sup.step()
        _concurrency_guard(self.sup, self.peak)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.sup, name)


def _mil_after(h: Any, sup: Any, s: Session, extraction: list[str], tag: str) -> str:
    """A strict MIL experiment on CUDA over four finished extraction jobs (it waits for them)."""
    from domain.orchestration import DeviceClass
    from tests.orchestration_support import mil_config, mil_job

    stores = {
        f"{tag}-{i}": str(sup.ledger.job(j).artifact_identity) for i, j in enumerate(extraction)
    }
    config = mil_config(h.tmp / f"cfg-{tag}", stores, device="cuda")
    job_id, _ = sup.ledger.submit(
        mil_job(
            config=config,
            store_roots=[h.stores],
            output=h.tmp / f"mil-{tag}",
            requires=extraction,
            device=DeviceClass.CUDA,
            authorization=s.authorization,
        )
    )
    return str(job_id)


def _stage(
    tmp: Path,
    s: Session,
    *,
    faults: dict[str, list[str]] | None = None,
    reserve: Any = None,
    disk_bytes: int = 4 * 2**20,
) -> dict[str, Any]:
    """Run one progressive stage on `s.gpus`; returns the supervisor's view and the metrics."""
    from domain.orchestration import JobState

    h, slots = hardware_harness(tmp, s)
    if faults:
        h.faults(faults)
    kw = {} if reserve is None else {"reserve": reserve}
    sup = h.supervisor(slots=slots, **kw)
    peak: dict[str, Any] = {}
    guarded = _Guarded(sup, peak)
    phases = PhaseClock()
    try:
        n = len(slots)
        slides = [f"s{n}-{i}" for i in range(K * n)]
        ext = [
            str(sup.ledger.submit(cuda_job(h, s, sid, seed=i + 1, disk_bytes=disk_bytes))[0])
            for i, sid in enumerate(slides)
        ]
        with ResourceSampler(h.stores.parent) as sampler:
            drive_measured(guarded, lambda: _terminal(sup, ext), phases)
            groups = [ext[K * g : K * (g + 1)] for g in range(n)]
            ready = [
                g for g in groups if all(sup.ledger.job(j).state is JobState.SUCCEEDED for j in g)
            ]
            mil = [_mil_after(h, sup, s, g, f"m{n}-{i}") for i, g in enumerate(ready)]
            drive_measured(guarded, lambda: _terminal(sup, mil), phases)
        metrics = stage_metrics(sup, ext + mil, sampler, phases)
        metrics["peak_running"], metrics["peak_reservations"] = (
            peak.get("running"),
            peak.get("reserved"),
        )
        return {"h": h, "sup": sup, "ext": ext, "mil": mil, "slides": slides, "metrics": metrics}
    except BaseException:
        sup.ledger.close()
        raise


def _close(stage: dict[str, Any]) -> None:
    stage["sup"].ledger.close()


def _control_digest(tmp: Path, s: Session, slide: str, seed: int) -> tuple[str, str]:
    """An uninterrupted extraction of `slide` on the session's first GPU."""
    from domain.orchestration import JobState

    h, slots = hardware_harness(tmp, s)
    sup = h.supervisor(slots=slots[:1])
    try:
        job_id, _ = sup.ledger.submit(cuda_job(h, s, slide, seed=seed))
        sup.run(max_seconds=3600)
        job = sup.ledger.job(job_id)
        assert job.state is JobState.SUCCEEDED, job.error_detail
        return str(job.artifact_identity), str(job.artifact_evidence["content_digest"])
    finally:
        sup.ledger.close()


def _states(sup: Any, ids: list[str]) -> dict[str, str]:
    return {j: sup.ledger.job(j).state.value for j in ids}


def test_g1_end_to_end_strict_extraction_and_mil_with_same_gpu_sigkill_resume(
    tmp_path: Path,
) -> None:
    from domain.orchestration import JobState

    with authorized("B13", tmp_path) as s:
        stage = _stage(tmp_path / "stage", s, faults={"s1-0": ["kill-after-commit:2"]})
        try:
            sup = stage["sup"]
            assert set(_states(sup, stage["ext"] + stage["mil"]).values()) == {"SUCCEEDED"}
            killed = sup.ledger.job(stage["ext"][0])
            first, resumed = sup.ledger.attempts(killed.job_id)
            assert first.signal == signal.SIGKILL and resumed.outcome == "succeeded"
            assert first.physical_device == resumed.physical_device  # same GPU UUID (pinned)
            control = _control_digest(tmp_path / "control", s, "s1-0", seed=1)
            got = (str(killed.artifact_identity), str(killed.artifact_evidence["content_digest"]))
            assert got == control, f"[{FINDING_BITWISE}] the resumed store differs"
            (mil,) = stage["mil"]
            assert "dependencies-satisfied" in [e.kind for e in sup.ledger.events(mil)]
            assert sup.ledger.job(mil).state is JobState.SUCCEEDED
            s.record(stage=1, metrics=stage["metrics"], resumed_equal=True)
        finally:
            _close(stage)


@pytest.mark.multi_gpu
def test_g2_parallel_slides_are_assigned_by_uuid_and_cross_gpu_equality_is_measured(
    tmp_path: Path,
) -> None:
    with authorized("B14", tmp_path) as s:
        stage = _stage(tmp_path / "stage", s)
        try:
            sup = stage["sup"]
            assert set(_states(sup, stage["ext"] + stage["mil"]).values()) == {"SUCCEEDED"}
            used = set()
            for j in stage["ext"]:
                (a,) = sup.ledger.attempts(j)
                placed = a.progress.get("placement", {}).get("physical_device")
                assert placed == a.physical_device, f"[{FINDING_COORDINATION}] UUID not verified"
                used.add(placed)
            assert len(used) == 2  # both GPUs did work
        finally:
            _close(stage)
        # The same slide on each GPU alone: equality measured and reported, never assumed (H4).
        digests = []
        for i, g in enumerate(s.gpus[:2]):
            one = Session(s.spec, (g,), s.authorization, s.campaign, s.evidence_dir)
            digests.append(_control_digest(tmp_path / f"gpu{i}", one, "same-slide", seed=99))
        s.record(
            stage=2,
            metrics=stage["metrics"],
            same_slide_store_ids_equal=digests[0][0] == digests[1][0],
            same_slide_content_equal=digests[0][1] == digests[1][1],
        )


@pytest.mark.multi_gpu
def test_g4_admission_control_under_contention_with_mixed_extraction_and_mil(
    tmp_path: Path,
) -> None:
    from domain.orchestration import JobState, StorageReserve
    from infrastructure.filesystems import capacity
    from tests.orchestration_support import mil_job

    with authorized("B15", tmp_path) as s:
        tmp_path.mkdir(exist_ok=True)
        job_bytes = 2**30  # reservation size per job (written bytes are far smaller)
        free = capacity(tmp_path).free_bytes
        reserve = StorageReserve(absolute_bytes=free - int(2.5 * job_bytes), fraction=0.0)
        stage = _stage(
            tmp_path / "stage",
            s,
            faults={"s4-0": ["kill-after-commit:1"], "s4-1": ["capacity-after-commit:1"]},
            reserve=reserve,
            disk_bytes=job_bytes,
        )
        try:
            sup = stage["sup"]
            m = stage["metrics"]
            assert m["peak_reservations"] <= 2, f"[{FINDING_COORDINATION}] overcommitted"
            assert m["peak_running"] <= 2 < len(s.gpus)  # fewer admitted than GPUs
            assert set(_states(sup, stage["ext"] + stage["mil"]).values()) == {"SUCCEEDED"}
            assert m["failures"].get("STORAGE_CAPACITY", 0) >= 1
            # A MIL job submitted while its prerequisite still runs waits (placeholder config).
            h = stage["h"]
            h.faults({"late": ["hold-after-commit:1"]})
            running, _ = sup.ledger.submit(cuda_job(h, s, "late"))
            placeholder = h.tmp / "placeholder.yaml"
            placeholder.write_text("placeholder\n")
            waiting, _ = sup.ledger.submit(
                mil_job(
                    config=placeholder,
                    store_roots=[h.stores],
                    output=h.tmp / "w",
                    requires=[running],
                )
            )
            for _ in range(20):
                sup.step()
                time.sleep(0.1)
            assert sup.ledger.job(waiting).state is JobState.WAITING
            sup.ledger.request_cancel(waiting)
            (Path(sup.ledger.attempts(running)[-1].attempt_dir) / "release").write_text("")
            sup.run(max_seconds=3600)
            s.record(stage=4, metrics=m)
        finally:
            _close(stage)


_SUPERVISE = """
import json, sys
from pathlib import Path
from bootstrap import build_supervisor
from domain.orchestration import cuda_slot
cfg = json.loads(sys.argv[1])
sup = build_supervisor(Path(cfg["run"]), slots=tuple(cuda_slot(u, m) for u, m in cfg["slots"]),
                       root=Path(cfg["root"]), launcher=tuple(cfg["launcher"]), poll_s=0.2,
                       cancel_grace_s=30.0, device_lock_directory=Path(cfg["locks"]),
                       extra_env=cfg["env"])
print("SUPERVISING", flush=True)
sup.run(max_seconds=7200)
"""


def supervisor_kill_and_restart(tmp: Path, s: Session) -> dict[str, Any]:
    """B16 (and V08 at 2 GPUs): an external supervisor dispatches 2 x N jobs; the first N
    workers are held at a barrier; the supervisor is SIGKILLed; a new supervisor adopts them,
    never reuses their GPUs while they live, and every job completes exactly once."""
    from domain.orchestration import AttemptState, JobState
    from infrastructure.ledger import JobLedger, open_reader
    from tests.orchestration_support import WORKER_COMMAND, child_env

    h, slots = hardware_harness(tmp, s)
    n = len(slots)
    slides = [f"r{i}" for i in range(2 * n)]
    h.faults({sid: ["hold-after-commit:1"] for sid in slides[:n]})
    with JobLedger.open_owner(h.run) as ledger:
        ids = [
            str(ledger.submit(cuda_job(h, s, sid, seed=i + 1))[0]) for i, sid in enumerate(slides)
        ]
    cfg = {
        "run": str(h.run),
        "root": str(h.root),
        "locks": str(h.locks),
        "env": h.env,
        "launcher": list(WORKER_COMMAND),
        "slots": [[g.uuid, g.name] for g in s.gpus],
    }
    proc = subprocess.Popen(
        [sys.executable, "-c", _SUPERVISE, json.dumps(cfg)],
        cwd=Path(__file__).resolve().parents[2],
        env=child_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout is not None and proc.stdout.readline().strip() == "SUPERVISING"
    deadline = time.time() + 1800
    held: list[Any] = []
    while len(held) < n:
        assert time.time() < deadline, "the workers never reached the barrier"
        reader = open_reader(h.run)
        try:
            live = reader.attempts(states=(AttemptState.RUNNING,))
        finally:
            reader.close()
        held = [a for a in live if (Path(a.attempt_dir) / "held").exists()]
        time.sleep(0.2)
    os.kill(proc.pid, signal.SIGKILL)
    proc.communicate(timeout=60)
    sup = h.supervisor(slots=slots)
    try:
        started = time.time()
        sup.reconcile()
        reconcile_seconds = time.time() - started
        kinds = [e.kind for j in ids for e in sup.ledger.events(j)]
        assert kinds.count("adopted-live-attempt") == n
        for _ in range(30):  # every GPU still belongs to a live worker: nothing new starts
            sup.step()
            _concurrency_guard(sup, {})
            time.sleep(0.1)
        attempts = [a for j in ids for a in sup.ledger.attempts(j)]
        assert len(attempts) == n, f"[{FINDING_COORDINATION}] a GPU was reused while held"
        for a in held:
            (Path(a.attempt_dir) / "release").write_text("")
        peak: dict[str, Any] = {}
        guarded = _Guarded(sup, peak)
        drive_measured(guarded, lambda: _terminal(sup, ids), PhaseClock())
        assert all(sup.ledger.job(j).state is JobState.SUCCEEDED for j in ids)
        assert all(len(sup.ledger.attempts(j)) == 1 for j in ids)  # none lost or redone
        stores = {str(sup.ledger.job(j).artifact_identity) for j in ids}
        assert len(stores) == len(ids)  # no duplicated or shared artifacts
        return {"gpus": n, "jobs": len(ids), "reconcile_seconds": reconcile_seconds}
    finally:
        sup.ledger.close()


@pytest.mark.multi_gpu
def test_g8_scheduler_fairness_and_supervisor_restart_mid_run(tmp_path: Path) -> None:
    with authorized("B16", tmp_path) as s:
        result = supervisor_kill_and_restart(tmp_path / "restart", s)
        stage = _stage(tmp_path / "stage", s)
        try:
            sup = stage["sup"]
            assert set(_states(sup, stage["ext"] + stage["mil"]).values()) == {"SUCCEEDED"}
            per_slot: dict[str, int] = {}
            for j in stage["ext"]:
                for a in sup.ledger.attempts(j):
                    per_slot[a.slot] = per_slot.get(a.slot, 0) + 1
            assert len(per_slot) == len(s.gpus)  # every GPU received work
            s.record(stage=8, restart=result, metrics=stage["metrics"], jobs_per_slot=per_slot)
        finally:
            _close(stage)


@pytest.mark.multi_gpu
def test_g16_full_host_throughput_disk_pressure_and_failure_injection(tmp_path: Path) -> None:
    from domain.orchestration import JobState

    with authorized("B17", tmp_path) as s:
        faults = {
            "s16-0": ["kill-after-commit:1"],
            "s16-1": ["kill-after-commit:2"],
            "s16-2": ["sigbus-after-commit:1"],
            "s16-3": ["oom-after-commit:1"],
            "s16-4": ["capacity-after-commit:1"],
        }
        stage = _stage(tmp_path / "stage", s, faults=faults)
        try:
            sup = stage["sup"]
            ext = stage["ext"]
            oom = sup.ledger.job(ext[3])
            assert (oom.state, oom.error_code) == (JobState.FAILED, "ACCELERATOR_OUT_OF_MEMORY")
            assert len(sup.ledger.attempts(ext[3])) == 1  # terminal: no retry, no batch change
            # SIGKILL, SIGBUS and the capacity stop recover; the OOM slide's MIL group is never
            # submitted (its prerequisite failed); everything else succeeds.
            others = [j for j in ext + stage["mil"] if j != ext[3]]
            assert set(_states(sup, others).values()) == {"SUCCEEDED"}
            assert len(stage["mil"]) == len(s.gpus) - 1
            sigbus = sup.ledger.attempts(ext[2])
            assert len(sigbus) == 2 and "storage-check-passed" in [
                e.kind for e in sup.ledger.events(ext[2])
            ]
            assert stage["metrics"]["failures"].get("STORAGE_CAPACITY", 0) >= 1
            s.record(stage=16, metrics=stage["metrics"])
        finally:
            _close(stage)
