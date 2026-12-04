"""SPEC-009 Unit 004: simulated GPU slots, authorization, placement, dependencies, observability.

No CUDA device exists on the test host. CUDA slots come from a synthetic inventory; their workers
verify the launch environment and run a fake workload (the numerical CUDA path is Unit 005,
BLOCKED BY HARDWARE). Extraction-to-MIL dependencies run real fixture-encoder workers on CPU.
Engineering validation only (Q-O8).
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("torch", reason="optional extra pathology-ai[embedding]")

from domain.orchestration import (  # noqa: E402
    AttemptState,
    BlockReason,
    DeviceClass,
    JobState,
)
from infrastructure.filesystems import capacity  # noqa: E402
from infrastructure.ledger import SLOT_AVAILABLE, SLOT_QUARANTINED  # noqa: E402
from infrastructure.orchestration_status import (  # noqa: E402
    inspect,
    report,
    report_markdown,
    status,
)
from infrastructure.supervisor import deliver  # noqa: E402
from tests.orchestration_support import (  # noqa: E402
    FIXTURE_PIPELINE,
    GPU_UUIDS,
    REPO_ROOT,
    Harness,
    child_env,
    cpu_slots,
    definitions_root,
    drive,
    fixture_checkpoint,
    gpu_slots,
    mil_job,
    pipeline_digest_for,
    slide_csv,
)

AUTH = "hwval-test-synthetic"


@pytest.fixture(scope="module")
def defs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, str]:
    d = tmp_path_factory.mktemp("orchestration-devices")
    ckpt, sha = fixture_checkpoint(d)
    root = definitions_root(d, sha)
    return ckpt, root, pipeline_digest_for(root)


@pytest.fixture
def h(tmp_path: Path, defs: tuple[Path, Path, str]) -> Any:
    harness = Harness(tmp_path, defs)
    yield harness
    harness.authorize(None)  # the module-scoped registry is left empty


def _gpu_job(h: Harness, image: str, model: str | None = None, **kw: Any) -> Any:
    return h.job(image, device=DeviceClass.CUDA, authorization=AUTH, accelerator_model=model, **kw)


def _env(attempt: Any) -> dict[str, Any]:
    return dict(json.loads((Path(attempt.attempt_dir) / "env.json").read_text()))


def _kinds(sup: Any, job_id: str | None = None) -> list[str]:
    return [e.kind for e in sup.ledger.events(job_id)]


# --------------------------------------------------------------------------- O13


def test_o13_workers_receive_the_launch_environment(
    h: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    h.authorize(AUTH)
    sup = h.supervisor(slots=gpu_slots(["NVIDIA H100", "NVIDIA H100"]), threads=3)
    try:
        ids = [sup.ledger.submit(_gpu_job(h, f"slide-{i}"))[0] for i in range(2)]
        sup.run(max_seconds=120)
        assert {sup.ledger.job(j).state for j in ids} == {JobState.SUCCEEDED}
        slots = set()
        for job_id in ids:
            (attempt,) = sup.ledger.attempts(job_id)
            env = _env(attempt)
            assert env["CUDA_VISIBLE_DEVICES"] == attempt.slot  # exactly the slot's GPU, by UUID
            assert env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
            assert env["NVIDIA_TF32_OVERRIDE"] == "0"
            assert env["OMP_NUM_THREADS"] == env["MKL_NUM_THREADS"] == "3"
            assert env["PATHOLOGY_AI_WORKER_ID"] == attempt.attempt_id
            assert env["PYTHONHASHSEED"] == "0"
            assert env["torch_imported"] is False
            assert attempt.device == "cuda:0"
            slots.add(attempt.slot)
        assert slots == set(GPU_UUIDS[:2])
        monkeypatch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1")
        cpu_env = sup.worker_environment(cpu_slots(1)[0], "x")
        assert cpu_env["CUDA_VISIBLE_DEVICES"] == ""  # CPU workers see no GPU
        assert "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE" not in cpu_env
    finally:
        sup.ledger.close()


# --------------------------------------------------------------------------- O14 / O10


def test_o14_profile_constrained_placement_on_heterogeneous_gpus(h: Harness) -> None:
    h.authorize(AUTH)
    sup = h.supervisor(slots=gpu_slots(["NVIDIA A100", "NVIDIA H100", "NVIDIA A100"]))
    try:
        h100, _ = sup.ledger.submit(_gpu_job(h, "slide-h", "NVIDIA H100"))
        v100, _ = sup.ledger.submit(_gpu_job(h, "slide-v", "NVIDIA V100"))
        sup.run(max_seconds=120)
        (attempt,) = sup.ledger.attempts(h100)
        assert attempt.slot == GPU_UUIDS[1] and sup.ledger.job(h100).state is JobState.SUCCEEDED
        assert sup.ledger.job(v100).state is JobState.QUEUED  # no matching model here
        assert sup.ledger.attempts(v100) == [] and "no-matching-slot" in _kinds(sup, v100)
    finally:
        sup.ledger.close()


def test_o10_a_pinned_job_runs_only_on_its_pinned_gpu(h: Harness) -> None:
    h.authorize(AUTH)
    sup = h.supervisor(slots=gpu_slots(["NVIDIA H100", "NVIDIA H100"]))
    try:
        pinned, _ = sup.ledger.submit(_gpu_job(h, "slide-p"))
        sup.ledger.set_pin(pinned, f"cuda:{GPU_UUIDS[1][4:]}", "test")  # torch's spelling
        missing, _ = sup.ledger.submit(_gpu_job(h, "slide-m"))
        sup.ledger.set_pin(missing, f"cuda:{GPU_UUIDS[2]}", "test")
        sup.run(max_seconds=120)
        (attempt,) = sup.ledger.attempts(pinned)
        assert (
            attempt.slot == GPU_UUIDS[1] and _env(attempt)["CUDA_VISIBLE_DEVICES"] == (GPU_UUIDS[1])
        )
        job = sup.ledger.job(missing)
        assert (job.state, job.block_reason) == (
            JobState.BLOCKED,
            BlockReason.PINNED_DEVICE_UNAVAILABLE,
        )
        assert sup.ledger.attempts(missing) == []
    finally:
        sup.ledger.close()


# --------------------------------------------------------------------------- O12


def test_o12_cuda_jobs_need_a_registry_authorization_rechecked_at_every_dispatch(
    h: Harness,
) -> None:
    h.faults({"slide-k": ["kill"]})
    sup = h.supervisor(slots=gpu_slots(["NVIDIA H100"]))
    try:
        job_id, _ = sup.ledger.submit(_gpu_job(h, "slide-k"))
        sup.step()
        job = sup.ledger.job(job_id)
        assert (job.state, job.block_reason) == (JobState.BLOCKED, BlockReason.AUTHORIZATION)
        assert sup.ledger.attempts(job_id) == []  # nothing ran
        h.authorize(AUTH)
        drive(sup, lambda: sup.ledger.job(job_id).state is JobState.RETRY_WAIT)
        h.authorize(None)  # removed between attempts
        drive(sup, lambda: sup.ledger.job(job_id).state is JobState.BLOCKED)
        assert sup.ledger.job(job_id).block_reason is BlockReason.AUTHORIZATION
        assert len(sup.ledger.attempts(job_id)) == 1
        h.authorize(AUTH)
        drive(sup, lambda: sup.ledger.job(job_id).state is JobState.SUCCEEDED)
        assert len(sup.ledger.attempts(job_id)) == 2
        kinds = _kinds(sup, job_id)
        assert kinds.count("authorization-missing") == 2
        assert kinds.count("authorization-restored") == 2
    finally:
        sup.ledger.close()


# --------------------------------------------------------------------------- slots and ledgers


def test_a_device_assignment_mismatch_quarantines_the_slot(h: Harness) -> None:
    h.authorize(AUTH)
    h.faults({"slide-x": ["mismatch"]})
    sup = h.supervisor(slots=gpu_slots(["NVIDIA H100", "NVIDIA H100"]))
    try:
        bad, _ = sup.ledger.submit(_gpu_job(h, "slide-x", priority=1))
        sup.step()
        drive(sup, lambda: sup.ledger.job(bad).state is JobState.BLOCKED)
        assert sup.ledger.job(bad).block_reason is BlockReason.DEVICE_MISMATCH
        (attempt,) = sup.ledger.attempts(bad)
        quarantined = {s.slot for s in sup.ledger.slots() if s.state == SLOT_QUARANTINED}
        assert quarantined == {attempt.slot}
        good, _ = sup.ledger.submit(_gpu_job(h, "slide-y"))
        sup.run(max_seconds=120)
        (other,) = sup.ledger.attempts(good)
        assert other.slot != attempt.slot and sup.ledger.job(good).state is JobState.SUCCEEDED
        deliver(h.run, {"kind": "unquarantine", "slot": attempt.slot, "note": "checked"})
        sup.step()
        assert {s.state for s in sup.ledger.slots()} == {SLOT_AVAILABLE}
    finally:
        sup.ledger.close()


def test_different_ledgers_never_share_a_gpu(tmp_path: Path, defs: Any) -> None:
    """Device locks alone: the second ledger gets its own storage-pool namespace so that only
    the GPU allocation lock can stop it (pool coordination is tested separately, O-C5)."""
    a, b = Harness(tmp_path, defs, "run-a"), Harness(tmp_path, defs, "run-b")
    a.authorize(AUTH)
    a.faults({"slide-a": ["sleep:3"]})
    slot = gpu_slots(["NVIDIA H100"])
    sup_a = a.supervisor(slots=slot)
    sup_b = b.supervisor(slots=slot, pool_directory=tmp_path / "pool-b")
    try:
        ja, _ = sup_a.ledger.submit(_gpu_job(a, "slide-a"))
        jb, _ = sup_b.ledger.submit(_gpu_job(b, "slide-b"))
        drive(sup_a, lambda: sup_a.ledger.job(ja).state is JobState.RUNNING)
        for _ in range(5):
            sup_b.step()
        assert sup_b.ledger.job(jb).state is JobState.QUEUED
        assert sup_b.ledger.attempts(jb) == []
        assert "device-busy-elsewhere" in _kinds(sup_b)
        drive(sup_a, lambda: sup_a.ledger.job(ja).state is JobState.SUCCEEDED)
        drive(sup_b, lambda: sup_b.ledger.job(jb).state is JobState.SUCCEEDED)
        (first,), (second,) = sup_a.ledger.attempts(ja), sup_b.ledger.attempts(jb)
        assert first.ended is not None and second.started is not None
        assert first.ended <= second.started
    finally:
        sup_a.ledger.close()
        sup_b.ledger.close()
        a.authorize(None)


def test_oc5_one_admission_authority_per_storage_pool(tmp_path: Path, defs: Any) -> None:
    """Two ledgers on one filesystem cannot both admit (they could overcommit it together).
    The second waits while the first owns the pool and while any of its workers still writes,
    then takes over; the first is then refused in turn."""
    a, b = Harness(tmp_path, defs, "run-a"), Harness(tmp_path, defs, "run-b")
    a.authorize(AUTH)
    a.faults({"slide-a": ["sleep:3"]})
    slot = gpu_slots(["NVIDIA H100", "NVIDIA H100"])
    sup_a = a.supervisor(slots=slot[:1])
    sup_b = b.supervisor(slots=slot[1:])
    a_open = True
    try:
        ja, _ = sup_a.ledger.submit(_gpu_job(a, "slide-a"))
        jb, _ = sup_b.ledger.submit(_gpu_job(b, "slide-b"))
        drive(sup_a, lambda: sup_a.ledger.job(ja).state is JobState.RUNNING)
        for _ in range(3):
            sup_b.step()
        assert sup_b.ledger.job(jb).state is JobState.QUEUED and sup_b.ledger.attempts(jb) == []
        assert "storage-pool-owned-elsewhere" in _kinds(sup_b, jb)
        # Supervisor A goes away while its worker still writes: B is still refused.
        sup_a._pools.release_all()
        for _ in range(3):
            sup_b.step()
        assert sup_b.ledger.attempts(jb) == []
        drive(sup_a, lambda: sup_a.ledger.job(ja).state is JobState.SUCCEEDED)
        sup_a.ledger.close()
        a_open = False
        drive(sup_b, lambda: sup_b.ledger.job(jb).state is JobState.SUCCEEDED)
        filesystem = capacity(b.stores).filesystem
        assert sup_b._pools.owner(filesystem) == sup_b.ledger.ledger_id
        again = a.supervisor(slots=slot[:1])
        try:
            jc, _ = again.ledger.submit(_gpu_job(a, "slide-c"))
            for _ in range(3):
                again.step()
            assert again.ledger.attempts(jc) == []  # B is the authority now
        finally:
            again.ledger.close()
    finally:
        if a_open:
            sup_a.ledger.close()
        sup_b.ledger.close()
        a.authorize(None)


# --------------------------------------------------------------------------- dependencies


def _mil_config(directory: Path, stores: dict[str, str]) -> Path:
    labels = directory / "labels.csv"
    with open(labels, "w", newline="") as f:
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
            label = ("negative", "positive")[i % 2]
            w.writerow([slide, store, label, slide, "synthetic", "site-1", "eligible", ""])
    split = directory / "split.csv"
    with open(split, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slide_id", "partition"])
        for i, slide in enumerate(sorted(stores)):
            w.writerow([slide, "train" if i < 2 else "validation"])
    text = (REPO_ROOT / "projects/examples/spec009/mil-v2-cpu.yaml").read_text()
    text = text.replace(
        "  strategy: group-stratified@1\n  seed: 7\n"
        "  fractions: {train: 0.6, validation: 0.2, test: 0.2}\n",
        "  strategy: external@1\n  file: split.csv\n",
    )
    assert "external@1" in text
    config = directory / "mil.yaml"
    config.write_text(text)
    return config


def test_a_mil_job_waits_for_verified_extractions_then_trains(h: Harness) -> None:
    sup = h.supervisor(slots=cpu_slots(2))
    try:
        ids = {
            f"slide-{i}": sup.ledger.submit(h.job(f"slide-{i}", seed=i + 1))[0] for i in range(4)
        }
        placeholder = h.tmp / "placeholder.yaml"
        placeholder.write_text("not yet written\n")
        sup.run(max_seconds=300)
        assert {sup.ledger.job(j).state for j in ids.values()} == {JobState.SUCCEEDED}
        stores = {s: str(sup.ledger.job(j).artifact_identity) for s, j in ids.items()}
        config = _mil_config(h.tmp, stores)
        mil, _ = sup.ledger.submit(
            mil_job(
                config=config,
                store_roots=[h.stores],
                output=h.tmp / "mil",
                requires=list(ids.values()),
            )
        )
        assert sup.ledger.job(mil).state is JobState.WAITING
        sup.run(max_seconds=300)
        job = sup.ledger.job(mil)
        assert job.state is JobState.SUCCEEDED, inspect(sup.ledger, mil)
        assert "dependencies-satisfied" in _kinds(sup, mil)
        assert job.artifact_identity and job.artifact_identity.startswith("pai-milexp-")
        assert job.artifact_evidence["reused"] is False
        (attempt,) = sup.ledger.attempts(mil)
        assert attempt.progress.get("placement", {}).get("physical_device", "").startswith("cpu@")
    finally:
        sup.ledger.close()


def test_failed_cancelled_or_pending_prerequisites_hold_or_block_mil(h: Harness) -> None:
    h.faults({"slide-f": ["raise:NUMERICAL_POLICY_VIOLATION"]})
    config = h.tmp / "mil.yaml"
    config.write_text("placeholder\n")
    sup = h.supervisor(slots=cpu_slots(1))
    try:
        failed, _ = sup.ledger.submit(h.job("slide-f", priority=2))
        cancelled, _ = sup.ledger.submit(h.job("slide-c", priority=1))
        pending, _ = sup.ledger.submit(h.job("slide-p"))
        m_failed, _ = sup.ledger.submit(
            mil_job(config=config, store_roots=[h.stores], output=h.tmp / "m1", requires=[failed])
        )
        m_cancelled, _ = sup.ledger.submit(
            mil_job(
                config=config, store_roots=[h.stores], output=h.tmp / "m2", requires=[cancelled]
            )
        )
        m_pending, _ = sup.ledger.submit(
            mil_job(
                config=config,
                store_roots=[h.stores],
                output=h.tmp / "m3",
                requires=[pending, failed],
            )
        )
        sup.ledger.request_cancel(cancelled)
        drive(sup, lambda: sup.ledger.job(failed).state is JobState.FAILED)
        sup.step()
        for job_id in (m_failed, m_cancelled, m_pending):
            job = sup.ledger.job(job_id)
            assert (job.state, job.block_reason) == (JobState.BLOCKED, BlockReason.DEPENDENCY)
            assert sup.ledger.attempts(job_id) == []
        assert "dependency-failed" in _kinds(sup, m_pending)
        # An operator release re-verifies the prerequisites (WAITING), which still fail.
        deliver(h.run, {"kind": "release", "job_id": m_cancelled})
        sup.step()
        kinds = _kinds(sup, m_cancelled)
        assert kinds.count("dependency-failed") == 2 and "released" in kinds
        assert sup.ledger.job(m_cancelled).state is JobState.BLOCKED
    finally:
        sup.ledger.close()


def test_a_mil_job_waits_while_prerequisites_run(h: Harness) -> None:
    h.faults({"slide-s": ["slow:0.3"]})
    config = h.tmp / "mil.yaml"
    config.write_text("placeholder\n")
    sup = h.supervisor(slots=cpu_slots(1))
    try:
        running, _ = sup.ledger.submit(h.job("slide-s"))
        mil, _ = sup.ledger.submit(
            mil_job(config=config, store_roots=[h.stores], output=h.tmp / "m", requires=[running])
        )
        drive(sup, lambda: sup.ledger.job(running).state is JobState.RUNNING)
        for _ in range(3):
            sup.step()
            assert sup.ledger.job(mil).state is JobState.WAITING
        sup.ledger.request_cancel(mil)
        assert sup.ledger.job(mil).state is JobState.CANCELLED
        drive(sup, lambda: sup.ledger.job(running).state is JobState.SUCCEEDED)
    finally:
        sup.ledger.close()


def test_a_corrupt_or_unreachable_prerequisite_store_blocks_mil(h: Harness) -> None:
    sup = h.supervisor()
    try:
        done, _ = sup.ledger.submit(h.job("slide-a"))
        sup.run(max_seconds=300)
        store = str(sup.ledger.job(done).artifact_identity)
        config = h.tmp / "mil.yaml"
        config.write_text("placeholder\n")
        outside, _ = sup.ledger.submit(
            mil_job(
                config=config,
                store_roots=[h.tmp / "elsewhere"],
                output=h.tmp / "m1",
                requires=[done],
            )
        )
        sup.step()
        assert sup.ledger.job(outside).block_reason is BlockReason.DEPENDENCY
        assert "outside" in str(sup.ledger.job(outside).error_detail)
        data = h.stores / store / "embeddings.npy"
        array = np.load(data, mmap_mode="r+")
        array[0, 0] += 1.0  # silent corruption of a committed chunk
        array.flush()
        del array
        corrupt, _ = sup.ledger.submit(
            mil_job(config=config, store_roots=[h.stores], output=h.tmp / "m2", requires=[done])
        )
        sup.step()
        job = sup.ledger.job(corrupt)
        assert (job.state, job.block_reason) == (JobState.BLOCKED, BlockReason.DEPENDENCY)
        assert "EMBEDDING_STORE_CORRUPT" in str(job.error_detail)
        assert data.exists()  # never discarded or repaired automatically (Q-O5)
    finally:
        sup.ledger.close()


# --------------------------------------------------------------------------- O16 and the CLI


def _cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", "import sys, cli; raise SystemExit(cli.orchestrate_main())", *args],
        cwd=REPO_ROOT,
        env=child_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )


def test_o16_cli_submit_status_inspect_cancel_and_report(h: Harness) -> None:
    rows = []
    for i in range(3):
        path, sha = h.slide(f"slide-{i}", seed=i + 3)
        rows.append({"image_id": f"slide-{i}", "source": path.name, "sha256": sha})
    slides = slide_csv(h.tmp / "slides.csv", rows)
    out = _cli(
        "submit",
        "--run",
        str(h.run),
        "--root",
        str(h.root),
        "--slides",
        str(slides),
        "--pipeline",
        FIXTURE_PIPELINE,
        "--output",
        str(h.stores),
        "--device",
        "cpu",
        "--backend",
        "synthetic-file",
        "--embedding-dim",
        "32",
        "--max-patches",
        "64",
        "--note",
        "cli test",
    )
    assert out.returncode == 0, out.stderr
    submitted = json.loads(out.stdout)
    assert submitted["applied"] is True and len(submitted["job_ids"]) == 3
    again = json.loads(
        _cli(
            "submit",
            "--run",
            str(h.run),
            "--root",
            str(h.root),
            "--slides",
            str(slides),
            "--pipeline",
            FIXTURE_PIPELINE,
            "--output",
            str(h.stores),
            "--device",
            "cpu",
            "--backend",
            "synthetic-file",
            "--embedding-dim",
            "32",
            "--max-patches",
            "64",
        ).stdout
    )
    assert [r["created"] for r in again["results"][0]["jobs"]] == [False] * 3  # idempotent
    st = json.loads(_cli("status", "--run", str(h.run)).stdout)
    assert st["counts"] == {"QUEUED": 3} and "engineering validation only" in st["notice"]
    cancel = json.loads(_cli("cancel", "--run", str(h.run), submitted["job_ids"][0]).stdout)
    assert cancel[0]["results"][0]["state"] == "CANCELLED"
    sup = h.supervisor()
    try:
        sup.run(max_seconds=300)
    finally:
        sup.ledger.close()
    ins = json.loads(_cli("inspect", "--run", str(h.run), submitted["job_ids"][1]).stdout)
    assert ins["state"] == "SUCCEEDED" and ins["spec"]["operational"]["note"] == "cli test"
    kinds = [e["kind"] for e in ins["events"]]
    for expected in (
        "submitted",
        "duplicate-submission",
        "claimed",
        "worker-started",
        "artifact-identity",
        "attempt-ended",
    ):
        assert expected in kinds
    (attempt,) = ins["attempt_history"]
    assert attempt["phase"] == "finished" and attempt["throughput"]["chunks_per_s"] > 0
    assert attempt["placement"]["physical_device"].startswith("cpu@")
    md = h.tmp / "report.md"
    rep = json.loads(_cli("report", "--run", str(h.run), "--out", str(md)).stdout)
    assert rep["counts"] == {"CANCELLED": 1, "SUCCEEDED": 2}
    assert rep["batches"][0]["jobs"] == 3
    assert "# Orchestration run report" in md.read_text()
    bad = _cli("run", "--run", str(h.run), "--gpus", "none")
    assert bad.returncode != 0 and "no execution slots" in bad.stderr


def test_o16_status_and_report_distinguish_success_sources(h: Harness) -> None:
    h.faults({"slide-r": ["no-result"], "slide-c": ["contaminate-after-publish"]})
    sup = h.supervisor()
    try:
        for image, seed in (("slide-w", 1), ("slide-r", 2), ("slide-c", 3)):
            sup.ledger.submit(h.job(image, seed=seed))
        sup.run(max_seconds=300)
        st = status(sup.ledger)
        assert st["counts"] == {"SUCCEEDED": 3}
        sources = {j["subject"]: j["artifact_source"] for j in st["jobs"]}
        assert sources == {
            "slide-w": "worker-result",
            "slide-r": "reconciliation",
            "slide-c": "worker-result",
        }
        rep = report(sup.ledger)
        assert rep["success_sources"] == {"reconciliation": 1, "worker-result": 2}
        assert rep["contaminated_workers"] == 1
        assert [(i["kind"], i["payload"]["incident"]) for i in rep["incidents"]] == [
            ("incident", "contaminated-worker")
        ]
        assert rep["throughput_by_model"]
        text = report_markdown(rep)
        assert "Contaminated workers | 1" in text and "reconciliation 1" in text
        for job in sup.ledger.jobs():
            kinds = _kinds(sup, job.job_id)
            assert kinds[0] == "submitted" and "attempt-ended" in kinds
        assert all(a.state is AttemptState.ENDED for a in sup.ledger.attempts())
    finally:
        sup.ledger.close()


# --------------------------------------------------------------------------- SPEC-009 §10 Unit 004


@pytest.fixture(scope="module")
def sequential(defs: Any, tmp_path_factory: pytest.TempPathFactory) -> dict[str, tuple[str, str]]:
    """Four synthetic slides through one CPU worker: image -> (store id, content digest)."""
    h = Harness(tmp_path_factory.mktemp("sequential"), defs)
    sup = h.supervisor(slots=cpu_slots(1))
    try:
        for i in range(4):
            sup.ledger.submit(h.job(f"slide-{i}", seed=i + 20))
        sup.run(max_seconds=600)
        out = {}
        for job in sup.ledger.jobs():
            assert job.state is JobState.SUCCEEDED
            out[job.spec.work.image_id] = (
                str(job.artifact_identity),
                str(job.artifact_evidence["content_digest"]),
            )
        return out
    finally:
        sup.ledger.close()


@pytest.mark.parametrize("workers", [2, 4])
def test_parallel_workers_reproduce_the_sequential_run(
    tmp_path: Path, defs: Any, sequential: dict[str, tuple[str, str]], workers: int
) -> None:
    """Every slide is processed to one finalized store, with the store ids and content digests
    of a sequential run. Execution is at-least-once; uniqueness holds per identity within the
    store root (the protected artifact namespace)."""
    h = Harness(tmp_path, defs)
    sup = h.supervisor(slots=cpu_slots(workers))
    try:
        for i in range(4):
            sup.ledger.submit(h.job(f"slide-{i}", seed=i + 20))
        sup.run(max_seconds=600)
        got = {
            job.spec.work.image_id: (
                str(job.artifact_identity),
                str(job.artifact_evidence["content_digest"]),
            )
            for job in sup.ledger.jobs()
        }
        assert got == sequential
        assert len(sup.ledger.attempts()) == 4
        stores = sorted(p.name for p in h.stores.iterdir() if not p.name.startswith("."))
        assert stores == sorted(s for s, _ in sequential.values())
        spans = sorted((a.started, a.ended) for a in sup.ledger.attempts())
        overlapping = any(spans[i + 1][0] < spans[i][1] for i in range(len(spans) - 1))
        assert overlapping  # the workers really ran concurrently
    finally:
        sup.ledger.close()
