"""SPEC-009 Unit 005-A: the hardware scenarios execute (CPU dry run of every body).

Every CUDA test delegates its workload to a `tests.hardware_scenarios` scenario in a fresh
interpreter. Here each scenario runs on `cpu` with the same harness, so the bodies are proven
executable on the engineering host; only the device differs on the target. These are not hardware
results: nothing here is reported for B01–B17 or V01–V15, which stay BLOCKED BY HARDWARE until run
on NVIDIA GPUs. The CPU analogues of H2/H3/H7 (bitwise repeat and kill/resume) are asserted too.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("torch", reason="optional extra pathology-ai[embedding]")

from tests.hardware_support import (  # noqa: E402
    PhaseClock,
    ResourceSampler,
    drive_measured,
    row_comparison,
    scenario,
    stage_metrics,
)


@pytest.fixture(scope="module")
def fx(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    from plugins.models.fixture import write_fixture_checkpoint

    path = tmp_path_factory.mktemp("hw-local") / "fixture.pt"
    return {"encoder": "fixture", "checkpoint": str(path), "sha": write_fixture_checkpoint(path)}


def test_encode_runs_strict_and_is_bitwise_repeatable(fx: dict[str, Any], tmp_path: Path) -> None:
    args = {**fx, "device": "cpu", "tiles": 16, "seed": 3, "batch": 8}
    a = scenario("encode", {**args, "out": str(tmp_path / "a.npy")})
    b = scenario("encode", {**args, "out": str(tmp_path / "b.npy")})
    assert a["numerics_status"] == "enforced" and a["finite"] and a["shape"] == [16, 32]
    assert a["sha256"] == b["sha256"]
    cmp = row_comparison(np.load(tmp_path / "a.npy"), np.load(tmp_path / "b.npy"))
    assert cmp["bitwise_equal"] == 1.0 and cmp["cosine_min"] > 0.999999


def test_extract_repeats_bitwise_and_resumes_after_sigkill(
    fx: dict[str, Any], tmp_path: Path
) -> None:
    args = {**fx, "device": "cpu"}
    one = scenario("extract", {**args, "out": str(tmp_path / "one")})
    two = scenario("extract", {**args, "out": str(tmp_path / "two")})
    assert (one["store_id"], one["content_digest"]) == (two["store_id"], two["content_digest"])
    assert one["numerics_status"] == "enforced" and one["finite"] and one["dim"] == 32
    with pytest.raises(AssertionError, match="exited -9"):
        scenario("extract", {**args, "out": str(tmp_path / "k"), "kill_after_commit": 1})
    resumed = scenario("extract", {**args, "out": str(tmp_path / "k")})
    assert resumed["patches_resumed"] > 0
    assert resumed["content_digest"] == one["content_digest"]


def test_train_repeats_bitwise(tmp_path: Path) -> None:
    a, b = (scenario("train", {"device": "cpu", "out": str(tmp_path / n)}) for n in "ab")
    assert (a["weights_sha256"], a["scores_sha256"]) == (b["weights_sha256"], b["scores_sha256"])
    assert a["numerics_status"] == "enforced"


def test_rng_isolation_scenario() -> None:
    r = scenario("rng", {"device": "cpu"})
    assert r["solo"] == r["interleaved"] == r["disturbed"]
    assert r["external_states_restored"] and r["unrelated_device_untouched"]


@pytest.mark.parametrize("case,expected", [("ok", None), ("contaminated", "PROCESS_CONTAMINATED")])
def test_preflight_scenarios(case: str, expected: str | None) -> None:
    assert scenario("preflight", {"device": "cpu", "case": case})["error"] == expected


def test_profile_tf32_and_v1_refusal_scenarios(fx: dict[str, Any], tmp_path: Path) -> None:
    p = scenario("profile", {"device": "cpu"})
    assert p["complete"] and p["enforced_status"] == "enforced"
    assert p["enforced"]["deterministic_algorithms"] == "true"
    t = scenario("tf32", {"device": "cpu"})
    assert t["strict_matmul_rel"] <= 1e-5 and t["strict_conv_rel"] <= 1e-5
    v1 = scenario("v1-cuda", {**fx, "device": "cuda", "out": str(tmp_path / "v1")})
    assert v1["error"] == "LEGACY_EXECUTION_REFUSED" and v1["patch_reads"] == 0


def test_assignment_scenario_refuses_a_cuda_slot_without_that_gpu() -> None:
    r = scenario(
        "assignment",
        {"uuid": "GPU-00000000-0000-4000-8000-000000000001", "model": "NVIDIA Test"},
        uuids=[],
    )
    assert r["error"] == "DEVICE_ASSIGNMENT_MISMATCH"


def test_stage_metrics_on_a_cpu_stage(tmp_path: Path) -> None:
    """The progressive-stage instrumentation, on two CPU slots (no GPU metrics here)."""
    from domain.orchestration import JobState
    from tests.orchestration_support import (
        Harness,
        cpu_slots,
        definitions_root,
        fixture_checkpoint,
        pipeline_digest_for,
    )

    ckpt, sha = fixture_checkpoint(tmp_path)
    root = definitions_root(tmp_path, sha)
    h = Harness(tmp_path, (ckpt, root, pipeline_digest_for(root)))
    sup = h.supervisor(slots=cpu_slots(2))
    try:
        ids = [sup.ledger.submit(h.job(f"m{i}", seed=i + 1))[0] for i in range(4)]
        phases = PhaseClock()
        with ResourceSampler(tmp_path, interval=0.2) as sampler:
            drive_measured(
                sup,
                lambda: all(sup.ledger.job(j).state is JobState.SUCCEEDED for j in ids),
                phases,
                timeout=600,
            )
        m = stage_metrics(sup, ids, sampler, phases)
        assert m["patches"] > 0 and m["patches_per_second"] and m["slides_per_hour"]
        assert m["attempts"] == 4 and m["failures"] == {} and m["states"] == ["SUCCEEDED"] * 4
        assert m["worker_startup_seconds"]["median"] is not None
    finally:
        sup.ledger.close()
