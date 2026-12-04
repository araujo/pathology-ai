"""SPEC-009 Unit 005 V01–V15: the hardware validation tests that are new in Unit 005.

Executable since Unit 005-A; each is gated by `tests/hardware_support.gate` (hardware, campaign
binding, evidence) and is otherwise BLOCKED BY HARDWARE, never passed. CUDA work runs in fresh
interpreters (`tests.hardware_scenarios`) or in test workers running the production CUDA runtime.
V09–V11 need two OS accounts on one Linux host (runbook §3): the second account is driven with
`sudo -n -u $PATHOLOGY_AI_HW_SECOND_USER`, and both use the operator-provisioned shared namespace
`$PATHOLOGY_AI_HW_SHARED_NAMESPACE` (mode 2770, setgid group) and the group-writable run area
`$PATHOLOGY_AI_HW_SHARED_ROOT`.
"""

from __future__ import annotations

import json
import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from tests.hardware_support import (
    FINDING_BEHAVIOUR,
    FINDING_BITWISE,
    FINDING_COORDINATION,
    FINDING_TOLERANCE,
    SECOND_USER_ENV,
    SHARED_NAMESPACE_ENV,
    Session,
    authorized,
    cuda_job,
    hardware_harness,
    permitted,
    scenario,
    visible_gpus,
)

# GPU tests carry `cuda`; V14 and V15 need only the Linux target host (no GPU).
SHARED_ROOT_ENV = "PATHOLOGY_AI_HW_SHARED_ROOT"
WALL = "JOB_WALL_TIME_EXCEEDED"


def _fixture_args(tmp: Path) -> dict[str, Any]:
    from plugins.models.fixture import write_fixture_checkpoint

    path = tmp / "fixture.pt"
    return {"encoder": "fixture", "checkpoint": str(path), "sha": write_fixture_checkpoint(path)}


def _kinds(sup: Any, job_id: str) -> list[str]:
    return [e.kind for e in sup.ledger.events(job_id)]


def _attempt_dir(sup: Any, job_id: str) -> Path:
    from tests.orchestration_support import drive

    drive(sup, lambda: bool(sup.ledger.attempts(job_id)), timeout=1800)
    return Path(sup.ledger.attempts(job_id)[-1].attempt_dir)


def _done(sup: Any, job_id: str) -> bool:
    from domain.orchestration import JobState

    return sup.ledger.job(job_id).state in (JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED)


# --------------------------------------------------------------------------- V01–V04


@pytest.mark.cuda
def test_v01_physical_gpu_assignment_and_invalid_device_refusal(tmp_path: Path) -> None:
    with authorized("V01", tmp_path) as s:
        g = s.gpus[0]
        cases = {
            "assigned": scenario("assignment", {"uuid": g.uuid, "model": g.name}, uuids=[g.uuid]),
            "other-uuid": scenario(
                "assignment",
                {"uuid": "GPU-00000000-0000-4000-8000-00000000ffff", "model": g.name},
                uuids=[g.uuid],
            ),
            "none-visible": scenario("assignment", {"uuid": g.uuid, "model": g.name}, uuids=[]),
            "invalid-visible": scenario(
                "assignment", {"uuid": g.uuid, "model": g.name}, env={"CUDA_VISIBLE_DEVICES": "7"}
            ),
        }
        others = [x for x in visible_gpus() if x.uuid != g.uuid and permitted(s, x)]
        if others:
            cases["two-visible"] = scenario(
                "assignment", {"uuid": g.uuid, "model": g.name}, uuids=[g.uuid, others[0].uuid]
            )
        s.record(cases={k: v["error"] for k, v in cases.items()})
        assert cases["assigned"]["error"] is None
        for name, r in cases.items():
            if name != "assigned":
                assert r["error"] == "DEVICE_ASSIGNMENT_MISMATCH", f"[{FINDING_BEHAVIOUR}] {name}"


STRICT_TARGETS = {
    "cuda_matmul_fp32_precision": "ieee",
    "cudnn_conv_fp32_precision": "ieee",
    "fp32_precision_global": "ieee",
    "float32_matmul_precision": "highest",
    "deterministic_algorithms": "true",
    "deterministic_warn_only": "false",
    "sdpa_math": "true",
    "sdpa_flash": "false",
    "sdpa_mem_efficient": "false",
    "sdpa_cudnn": "false",
    "cudnn_benchmark": "false",
    "cudnn_deterministic": "true",
    "cublas_workspace_config": ":4096:8",
}


@pytest.mark.cuda
def test_v02_strict_runtime_profile_is_enforced_and_read_back() -> None:
    with authorized("V02") as s:
        p = scenario("profile", {"device": "cuda:0", "conflict": True}, uuids=s.uuids())
        s.record(enforced=p["enforced"], sticky=p["sticky_violation"])
        assert p["enforced_status"] == "enforced"
        wrong = {
            k: p["enforced"].get(k) for k, v in STRICT_TARGETS.items() if p["enforced"].get(k) != v
        }
        assert not wrong, f"[{FINDING_BEHAVIOUR}] settings not as targeted: {wrong}"
        assert p["sticky_violation"] == "NUMERICAL_POLICY_VIOLATION"  # sticky on the 2nd check too


@pytest.mark.cuda
def test_v03_tf32_is_disabled_and_verified_numerically() -> None:
    with authorized("V03") as s:
        allowed = scenario(
            "tf32", {"device": "cuda:0"}, uuids=s.uuids(), unset=("NVIDIA_TF32_OVERRIDE",)
        )
        overridden = scenario("tf32", {"device": "cuda:0"}, uuids=s.uuids())
        s.record(without_override=allowed, with_override=overridden)
        for r in (allowed, overridden):
            assert r["strict_matmul_rel"] <= 1e-5 and r["strict_conv_rel"] <= 1e-5, (
                f"[{FINDING_TOLERANCE}] strict FP32 deviates from FP64 beyond the FP32 bound"
            )
            assert r["settings"]["cuda_matmul_fp32_precision"] == "ieee"
        assert overridden["nvidia_tf32_override"] == "0"
        if float(allowed["capability"]) >= 8.0:  # TF32-capable: the probe sees TF32 when allowed
            assert allowed["tf32_matmul_rel"] > 10 * allowed["strict_matmul_rel"]
            # The worker environment's NVIDIA_TF32_OVERRIDE=0 disables TF32 even when allowed.
            assert overridden["tf32_matmul_rel"] <= 1e-5


@pytest.mark.cuda
def test_v04_incompatible_profiles_are_refused(tmp_path: Path) -> None:
    from bootstrap import build_mil, mil_dataset
    from domain.errors import EmbeddingCompatibilityError
    from infrastructure.mil_config import load_experiment_config
    from tests.orchestration_support import mil_config

    with authorized("V04", tmp_path) as s:
        fx = _fixture_args(tmp_path)
        out = tmp_path / "stores"

        def store(image: str, device: str, uuid: list[str]) -> str:
            r = scenario(
                "extract", {**fx, "device": device, "out": str(out), "image_id": image}, uuids=uuid
            )
            return str(r["store_id"])

        g = s.gpus[0]
        pairs = {"cpu-vs-cuda": {"a": ("cpu", []), "b": ("cuda:0", [g.uuid])}}
        other = [x for x in visible_gpus() if x.name != g.name and permitted(s, x)]
        if other:
            pairs["model-a-vs-model-b"] = {
                "a": ("cuda:0", [g.uuid]),
                "b": ("cuda:0", [other[0].uuid]),
            }
        refused = {}
        for name, sides in pairs.items():
            stores = {
                f"{name}-{side}{i}": store(f"{name}-{side}{i}", *sides[side])
                for side in ("a", "b")
                for i in range(2)
            }
            cfg = load_experiment_config(mil_config(tmp_path / name, stores))
            with pytest.raises(EmbeddingCompatibilityError) as err:
                mil_dataset(build_mil([out], tmp_path / f"ck-{name}"), cfg)
            refused[name] = err.value.code
        s.record(refused=refused, heterogeneous=bool(other))
        assert set(refused.values()) == {"EMBEDDING_INCOMPATIBLE"}


# --------------------------------------------------------------------------- V05–V08


def _stores_on(tmp: Path, s: Session, n: int = 4) -> tuple[Path, dict[str, str]]:
    from domain.orchestration import JobState

    h, slots = hardware_harness(tmp, s)
    sup = h.supervisor(slots=slots)
    try:
        ids = {f"d{i}": sup.ledger.submit(cuda_job(h, s, f"d{i}", seed=i + 3))[0] for i in range(n)}
        sup.run(max_seconds=3600)
        assert all(sup.ledger.job(j).state is JobState.SUCCEEDED for j in ids.values())
        return h.stores, {k: str(sup.ledger.job(j).artifact_identity) for k, j in ids.items()}
    finally:
        sup.ledger.close()


@pytest.mark.multi_gpu
@pytest.mark.cuda
def test_v05_duplicate_mil_experiment_trains_once(tmp_path: Path) -> None:
    from domain.orchestration import DeviceClass, JobState
    from tests.orchestration_support import mil_config, mil_job

    with authorized("V05", tmp_path) as s:
        root, stores = _stores_on(tmp_path / "stores", s)
        config = mil_config(tmp_path / "cfg", stores, device="cuda")
        output = tmp_path / "mil-out"
        sups, jobs = [], []
        for i, g in enumerate(s.gpus[:2]):  # two ledgers, one GPU each, one shared lock namespace
            one = Session(s.spec, (g,), s.authorization, s.campaign, s.evidence_dir)
            h, slots = hardware_harness(tmp_path / f"ledger{i}", one, name=f"run{i}")
            h.locks = tmp_path / "shared-locks"
            sup = h.supervisor(slots=slots)
            spec = mil_job(
                config=config,
                store_roots=[root],
                output=output,
                requires=[],
                device=DeviceClass.CUDA,
                authorization=s.authorization,
            )
            jobs.append(sup.ledger.submit(spec)[0])
            sups.append(sup)
        try:
            for _ in range(100000):
                for sup in sups:
                    sup.step()
                if all(_done(sup, j) for sup, j in zip(sups, jobs, strict=True)):
                    break
                time.sleep(0.1)
            done = [sup.ledger.job(j) for sup, j in zip(sups, jobs, strict=True)]
            assert all(j.state is JobState.SUCCEEDED for j in done)
            reused = sorted(bool(j.artifact_evidence["reused"]) for j in done)
            assert reused == [False, True], (
                f"[{FINDING_COORDINATION}] trained {reused.count(False)}x"
            )
            assert len({j.artifact_identity for j in done}) == 1
            busy = any(
                "EXPERIMENT_BUSY" in json.dumps([e.payload for e in sup.ledger.events(j)])
                for sup, j in zip(sups, jobs, strict=True)
            )
            s.record(reused=reused, busy_observed=busy)
        finally:
            for sup in sups:
                sup.ledger.close()


@pytest.mark.cuda
def test_v06_worker_termination_and_resume(tmp_path: Path) -> None:
    from domain.orchestration import JobState
    from infrastructure.gpu_inventory import DeviceLocks
    from infrastructure.supervisor import deliver
    from tests.orchestration_support import drive, wait_for

    with authorized("V06", tmp_path) as s:
        h, slots = hardware_harness(tmp_path / "run", s)
        h.faults({"c": ["hold-after-commit:1"], "f": ["hold-ignore-term-after-commit:1"]})
        sup = h.supervisor(slots=slots, grace=5.0)
        locks = DeviceLocks(h.locks, h.run)
        try:
            coop, _ = sup.ledger.submit(cuda_job(h, s, "c"))
            wait_for(_attempt_dir(sup, coop) / "held", timeout=1800)
            deliver(h.run, {"kind": "cancel", "job_id": coop})
            drive(sup, lambda: _done(sup, coop), timeout=1800)
            assert sup.ledger.job(coop).state is JobState.CANCELLED and locks.free(slots[0])
            again, _ = sup.ledger.submit(cuda_job(h, s, "c", generation=1))  # next generation
            drive(sup, lambda: _done(sup, again), timeout=3600)
            resumed = sup.ledger.job(again)
            assert resumed.state is JobState.SUCCEEDED
            assert resumed.artifact_evidence["patches_resumed"] > 0
            forced, _ = sup.ledger.submit(cuda_job(h, s, "f"))
            wait_for(_attempt_dir(sup, forced) / "held", timeout=1800)
            deliver(h.run, {"kind": "cancel", "job_id": forced})
            drive(sup, lambda: "sigterm-sent" in _kinds(sup, forced), timeout=600)
            assert not locks.free(slots[0])  # SIGTERM ignored: the GPU stays held
            drive(sup, lambda: _done(sup, forced), timeout=600)
            (a,) = sup.ledger.attempts(forced)
            assert a.signal == signal.SIGKILL and locks.free(slots[0])
        finally:
            sup.ledger.close()
        from tests.integration.test_orchestration_hardware import _control_digest

        control = _control_digest(tmp_path / "control", s, "c", seed=7)
        got = (str(resumed.artifact_identity), str(resumed.artifact_evidence["content_digest"]))
        s.record(resumed_equal=got == control)
        assert got == control, f"[{FINDING_BITWISE}] the resumed store differs"


@pytest.mark.multi_gpu
@pytest.mark.cuda
def test_v07_same_physical_device_continuation(tmp_path: Path) -> None:
    from domain.orchestration import BlockReason, JobState
    from tests.orchestration_support import drive

    with authorized("V07", tmp_path) as s:
        a, b = s.gpus[:2]

        def only(g: Any) -> Session:
            return Session(s.spec, (g,), s.authorization, s.campaign, s.evidence_dir)

        h, slot_a = hardware_harness(tmp_path / "run", only(a))
        _, slot_b = hardware_harness(tmp_path / "b", only(b))
        h.faults({"p": ["kill-after-commit:1"]})
        sup = h.supervisor(slots=slot_a)
        job_id, _ = sup.ledger.submit(cuda_job(h, only(a), "p"))
        try:
            drive(sup, lambda: any(x.signal for x in sup.ledger.attempts(job_id)), timeout=1800)
        finally:
            sup.ledger.close()
        sup = h.supervisor(slots=slot_b)  # only GPU b managed now
        try:
            drive(sup, lambda: sup.ledger.job(job_id).state is JobState.BLOCKED, timeout=600)
            job = sup.ledger.job(job_id)
            assert job.block_reason is BlockReason.PINNED_DEVICE_UNAVAILABLE
            assert len(sup.ledger.attempts(job_id)) == 1, f"[{FINDING_COORDINATION}] ran on b"
        finally:
            sup.ledger.close()
        sup = h.supervisor(slots=slot_a)  # GPU a back
        try:
            from infrastructure.supervisor import release

            if sup.ledger.job(job_id).state is JobState.BLOCKED:
                release(sup.ledger, job_id, "GPU a is managed again")
            drive(sup, lambda: _done(sup, job_id), timeout=3600)
            job = sup.ledger.job(job_id)
            assert job.state is JobState.SUCCEEDED and job.artifact_evidence["patches_resumed"] > 0
        finally:
            sup.ledger.close()
        from tests.integration.test_orchestration_hardware import _control_digest

        control = _control_digest(tmp_path / "control", only(a), "p", seed=7)
        got = (str(job.artifact_identity), str(job.artifact_evidence["content_digest"]))
        s.record(blocked=True, resumed_equal=got == control)
        assert got == control, f"[{FINDING_BITWISE}] the continued store differs"


@pytest.mark.multi_gpu
@pytest.mark.cuda
def test_v08_supervisor_crash_and_reconciliation(tmp_path: Path) -> None:
    from tests.integration.test_orchestration_hardware import supervisor_kill_and_restart

    with authorized("V08", tmp_path) as s:
        s.record(result=supervisor_kill_and_restart(tmp_path, s))


# --------------------------------------------------------------------------- V09–V11 (two users)

_SECOND_USER = """
import json, sys, time
from pathlib import Path
from bootstrap import build_supervisor
from domain.orchestration import cuda_slot
from infrastructure.ledger import JobLedger
from domain.orchestration import DeviceClass
from tests.orchestration_support import extraction_job
cfg = json.loads(sys.argv[1])
job = {**cfg["job"], "source": Path(cfg["job"]["source"]), "output": Path(cfg["job"]["output"])}
sup = build_supervisor(Path(cfg["run"]), slots=(cuda_slot(cfg["uuid"], cfg["model"]),),
                       root=Path(cfg["root"]), launcher=tuple(cfg["launcher"]), poll_s=0.2,
                       device_lock_directory=Path(cfg["locks"]), device_lock_mode=cfg["mode"],
                       storage_pool_directory=(
                           Path(cfg["locks"]) if cfg["mode"] == "shared" else None),
                       extra_env=cfg["env"])
job_id, _ = sup.ledger.submit(extraction_job(device=DeviceClass.CUDA, **job))
deadline = time.time() + cfg["seconds"]
while time.time() < deadline:
    sup.step()
    time.sleep(0.2)
print(json.dumps({"state": sup.ledger.job(job_id).state.value,
                  "attempts": len(sup.ledger.attempts(job_id)),
                  "events": [e.kind for e in sup.ledger.events()]}), flush=True)
sup.ledger.close()
"""


def _second_user(
    h: Any, s: Session, *, run: Path, locks: Path, mode: str, seconds: float
) -> dict[str, Any]:
    """A supervisor run as the second OS account (sudo -n), on the session's first GPU."""
    from tests.orchestration_support import WORKER_COMMAND, write_slide

    g = s.gpus[0]
    source = run.parent / f"{run.name}.slide"
    sha = write_slide(source, "u2", seed=5)
    os.chmod(source, 0o664)
    job = {
        "image_id": "u2",
        "source": str(source),
        "sha256": sha,
        "output": str(run.parent / f"{run.name}-stores"),
        "pipeline_digest": h.pipeline_digest,
        "authorization": s.authorization,
        "accelerator_model": g.name,
    }
    cfg = {
        "run": str(run),
        "root": str(h.root),
        "launcher": list(WORKER_COMMAND),
        "locks": str(locks),
        "mode": mode,
        "env": h.env,
        "uuid": g.uuid,
        "model": g.name,
        "seconds": seconds,
        "job": job,
    }
    user = os.environ[SECOND_USER_ENV]
    proc = subprocess.run(
        [
            "sudo",
            "-n",
            "-u",
            user,
            "env",
            f"PYTHONPATH={Path(__file__).resolve().parents[2]}",
            f"CUBLAS_WORKSPACE_CONFIG={h.env.get('CUBLAS_WORKSPACE_CONFIG', ':4096:8')}",
            sys.executable,
            "-c",
            _SECOND_USER,
            json.dumps(cfg, default=str),
        ],
        capture_output=True,
        text=True,
        timeout=seconds + 600,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    result: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    return result


def _shared() -> tuple[Path, Path]:
    namespace, root = os.environ.get(SHARED_NAMESPACE_ENV), os.environ.get(SHARED_ROOT_ENV)
    if not namespace or not root:
        pytest.skip(
            f"BLOCKED BY HARDWARE: set {SHARED_NAMESPACE_ENV} and {SHARED_ROOT_ENV} (runbook §3)"
        )
    return Path(namespace), Path(root)


def _first_user_held(tmp: Path, s: Session, locks: Path, mode: str) -> tuple[Any, Any, str]:
    from bootstrap import build_supervisor
    from tests.orchestration_support import WORKER_COMMAND, wait_for

    h, slots = hardware_harness(tmp, s)
    h.locks = locks
    h.faults({"u1": ["hold-after-commit:1"]})

    sup = build_supervisor(
        h.run,
        slots=slots[:1],
        root=h.root,
        launcher=WORKER_COMMAND,
        poll_s=0.1,
        device_lock_directory=locks,
        device_lock_mode=mode,
        storage_pool_directory=locks if mode == "shared" else None,
        extra_env=h.env,
    )
    job_id, _ = sup.ledger.submit(cuda_job(h, s, "u1"))
    wait_for(_attempt_dir(sup, job_id) / "held", timeout=1800)
    return h, sup, job_id


def _release_and_finish(sup: Any, job_id: str) -> None:
    from tests.orchestration_support import drive

    (Path(sup.ledger.attempts(job_id)[-1].attempt_dir) / "release").write_text("")
    drive(sup, lambda: _done(sup, job_id), timeout=1800)


@pytest.mark.cuda
def test_v09_two_os_users_share_one_gpu_namespace(tmp_path: Path) -> None:
    with authorized("V09", tmp_path) as s:
        namespace, root = _shared()
        mode = stat.S_IMODE(namespace.stat().st_mode)
        assert mode & 0o2770 == 0o2770, f"namespace mode {oct(mode)} (expected 2770, setgid)"
        s.include(root / f"v09-{os.getpid()}")
        s.include(root / f"v09-u2-{os.getpid()}-stores")
        h, sup, job_id = _first_user_held(root / f"v09-{os.getpid()}", s, namespace, "shared")
        try:
            during = _second_user(
                h, s, run=root / f"v09-u2-{os.getpid()}", locks=namespace, mode="shared", seconds=20
            )
            assert during["attempts"] == 0 and "device-busy-elsewhere" in during["events"], (
                f"[{FINDING_COORDINATION}] the second user ran on a GPU held by the first"
            )
            _release_and_finish(sup, job_id)
        finally:
            sup.ledger.close()
        after = _second_user(
            h, s, run=root / f"v09-u2-{os.getpid()}", locks=namespace, mode="shared", seconds=600
        )
        s.record(during=during["state"], after=after["state"], namespace_mode=oct(mode))
        assert after["state"] == "SUCCEEDED"


@pytest.mark.cuda
def test_v10_private_namespaces_do_not_coordinate(tmp_path: Path) -> None:
    """Negative documentation of O-G2: private namespaces give no cross-user coordination."""
    with authorized("V10", tmp_path) as s:
        _, root = _shared()
        s.include(root / f"v10-{os.getpid()}")
        s.include(root / f"v10-u2-{os.getpid()}-stores")
        h, sup, job_id = _first_user_held(
            root / f"v10-{os.getpid()}", s, tmp_path / "private-1", "private"
        )
        try:
            other = _second_user(
                h,
                s,
                run=root / f"v10-u2-{os.getpid()}",
                locks=root / f"v10-private-2-{os.getpid()}",
                mode="private",
                seconds=600,
            )
            _release_and_finish(sup, job_id)
        finally:
            sup.ledger.close()
        s.record(second_user_ran_concurrently=other["attempts"] > 0, state=other["state"])
        assert other["attempts"] > 0  # not coordinated: exactly the documented warning


@pytest.mark.cuda
def test_v11_storage_admission_across_ledgers_and_users(tmp_path: Path) -> None:
    with authorized("V11", tmp_path) as s:
        namespace, root = _shared()
        s.include(root / f"v11-{os.getpid()}")
        s.include(root / f"v11-u2-{os.getpid()}-stores")
        h, sup, job_id = _first_user_held(root / f"v11-{os.getpid()}", s, namespace, "shared")
        try:
            pools = [p for p in namespace.rglob("*") if p.is_file() and "pool" in p.name]
            modes = {p.name: oct(stat.S_IMODE(p.stat().st_mode)) for p in pools}
            during = _second_user(
                h, s, run=root / f"v11-u2-{os.getpid()}", locks=namespace, mode="shared", seconds=20
            )
            _release_and_finish(sup, job_id)
        finally:
            sup.ledger.close()
        after = _second_user(
            h, s, run=root / f"v11-u2-{os.getpid()}", locks=namespace, mode="shared", seconds=600
        )
        s.record(during=during["events"][-20:], after=after["state"], pool_modes=modes)
        assert (
            "storage-pool-owned-elsewhere" in during["events"]
            or "device-busy-elsewhere" in during["events"]
        )
        assert after["state"] == "SUCCEEDED"
        assert all(m == "0o660" for m in modes.values()), modes


# --------------------------------------------------------------------------- V12–V15


@pytest.mark.multi_gpu
@pytest.mark.cuda
def test_v12_timeout_and_cancellation_under_load(tmp_path: Path) -> None:
    from domain.orchestration import JobState
    from infrastructure.gpu_inventory import DeviceLocks
    from infrastructure.supervisor import deliver
    from tests.orchestration_support import SteppedClock, drive, wait_for

    with authorized("V12", tmp_path) as s:
        h, slots = hardware_harness(tmp_path / "run", s)
        h.faults({"t": ["hold-after-commit:1"], "u": ["hold-ignore-term-after-commit:1"]})
        clock = SteppedClock()
        sup = h.supervisor(slots=slots[:2], clock=clock, grace=600.0)
        locks = DeviceLocks(h.locks, h.run)
        burners = [
            subprocess.Popen([sys.executable, "-c", "while True: pass"])
            for _ in range(max(1, (os.cpu_count() or 2) // 2))
        ]
        try:
            timed, _ = sup.ledger.submit(cuda_job(h, s, "t", wall_time_s=3600.0))
            user, _ = sup.ledger.submit(cuda_job(h, s, "u"))
            for j in (timed, user):
                wait_for(_attempt_dir(sup, j) / "held", timeout=1800)
            deliver(h.run, {"kind": "cancel", "job_id": user})
            drive(sup, lambda: "sigterm-sent" in _kinds(sup, user), timeout=600)
            assert sup.ledger.job(timed).state is JobState.RUNNING  # its deadline not crossed
            clock.advance(3601)
            drive(sup, lambda: _done(sup, timed), timeout=600)
            t = sup.ledger.job(timed)
            assert (t.state, t.error_code, t.cancel_reason) == (JobState.FAILED, WALL, "timeout")
            assert not locks.free(slots[1])  # the user-cancelled worker ignores SIGTERM
            clock.advance(600)
            drive(sup, lambda: _done(sup, user), timeout=600)
            u = sup.ledger.job(user)
            assert (u.state, u.cancel_reason, u.error_code) == (JobState.CANCELLED, "user", None)
            assert sup.ledger.attempts(user)[-1].signal == signal.SIGKILL
            assert all(locks.free(x) for x in slots[:2]) and sup.ledger.reservations() == []
            s.record(load_processes=len(burners))
        finally:
            for b in burners:
                b.kill()
            sup.ledger.close()


@pytest.mark.cuda
def test_v13_linux_pidfd_signalling_and_pid_reuse(tmp_path: Path) -> None:
    from domain.orchestration import JobState
    from tests.orchestration_support import SteppedClock, drive, wait_for

    with authorized("V13", tmp_path) as s:
        assert hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"), "no pidfd"
        h, slots = hardware_harness(tmp_path / "run", s)
        h.faults({"o": ["hold-after-commit:1"]})
        clock = SteppedClock()
        sup = h.supervisor(slots=slots, clock=clock, grace=600.0)
        try:
            job_id, _ = sup.ledger.submit(cuda_job(h, s, "o", wall_time_s=3600.0))
            directory = _attempt_dir(sup, job_id)
            wait_for(directory / "held", timeout=1800)
            (attempt,) = sup.ledger.attempts(job_id)
            sup._procs.clear()  # as after a supervisor restart: only the recorded identity remains
            with sup.ledger._write() as c:
                c.execute(
                    "UPDATE attempts SET start_token = 'stale' WHERE attempt_id = ?",
                    (attempt.attempt_id,),
                )
            clock.advance(3601)
            for _ in range(20):
                sup.step()
                time.sleep(0.05)
            kinds = _kinds(sup, job_id)
            assert "ownership-unknown" in kinds and "sigterm-sent" not in kinds
            os.kill(attempt.pid, 0)  # alive: never signalled
            (directory / "release").write_text("")
            drive(sup, lambda: _done(sup, job_id), timeout=1800)
            assert sup.ledger.job(job_id).state in (JobState.SUCCEEDED, JobState.FAILED)
            s.record(method="pidfd", ownership_unknown=True)
        finally:
            sup.ledger.close()


def test_v14_linux_certification_prerequisites(tmp_path: Path) -> None:
    import platform

    from infrastructure.filesystems import filesystem_type
    from infrastructure.source_binding import DESCRIPTOR, default_mechanisms

    with authorized("V14", tmp_path) as s:
        root = Path(os.environ.get("PATHOLOGY_AI_HW_RUN_ROOT", str(tmp_path)))
        fs = filesystem_type(root)
        kernel = tuple(int(x) for x in platform.release().split("-")[0].split(".")[:2])
        s.record(filesystem=fs, kernel=platform.release(), mechanisms=list(default_mechanisms()))
        assert fs in ("ext4", "xfs"), f"run root on {fs}: S-1 certifies ext4/xfs only"
        assert kernel >= (5, 3) and hasattr(os, "pidfd_open")
        assert default_mechanisms() == (DESCRIPTOR,)


def test_v15_source_path_swap_on_the_target_host(tmp_path: Path) -> None:
    import hashlib

    from domain.errors import JobInputIntegrityError
    from infrastructure.source_binding import DESCRIPTOR, bind_source

    with authorized("V15", tmp_path) as s:
        root = (
            Path(os.environ.get("PATHOLOGY_AI_HW_RUN_ROOT", str(tmp_path))) / f"v15-{os.getpid()}"
        )
        root.mkdir(parents=True)
        verified, other = b"VERIFIED" * 4096, b"OTHER---" * 4096
        results = {}
        for case in ("replace", "symlink", "in-place"):
            src = root / f"{case}.svs"
            src.write_bytes(verified)
            ws = root / f"ws-{case}"
            ws.mkdir()
            with bind_source(src, hashlib.sha256(verified).hexdigest(), ws, what=case) as b:
                assert b.mechanism == DESCRIPTOR
                if case == "replace":
                    (root / "o").write_bytes(other)
                    os.replace(root / "o", src)
                elif case == "symlink":
                    (root / "o2").write_bytes(other)
                    os.symlink(root / "o2", root / "l")
                    os.replace(root / "l", src)
                else:
                    with open(src, "r+b") as f:
                        f.write(b"X")
                consumed = b.reader_path.read_bytes()
                try:
                    b.check()
                    refused = None
                except JobInputIntegrityError as exc:
                    refused = exc.code
            results[case] = {"refused": refused, "verified_bytes_only": consumed == verified}
        s.record(results=results)
        assert all(r["refused"] == "JOB_INPUT_INTEGRITY" for r in results.values())
        assert (
            results["replace"]["verified_bytes_only"] and results["symlink"]["verified_bytes_only"]
        )
