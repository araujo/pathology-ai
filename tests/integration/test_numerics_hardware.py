"""SPEC-009 Unit 003: NVIDIA hardware tests H1–H8 (spec 009-003 §11) = Unit 005 B05–B12.

Executable since Unit 005-A. They run only on NVIDIA hardware, under a reviewed engineering
hardware-validation authorization with a campaign binding (`tests/hardware_support.py`: gate,
limits, evidence). Anywhere else they are reported as BLOCKED BY HARDWARE, never as passed.
Inputs are synthetic tiles and synthetic cohorts only (no WSI). Every CUDA workload runs in a
fresh interpreter (`tests.hardware_scenarios`) with the production worker environment.

- **Bitwise:** byte-identical outputs (content digest or SHA-256). Required for repeated runs on
  the same device under the same profile.
- **Tolerance:** bounded difference, only across device kinds (CUDA vs CPU): H1. The bounds below
  are the proposed ones, unchanged; a failing bound is a finding, never auto-calibrated (Q-V5).
- **Cross-GPU equality (H4):** measured and reported, never assumed (I-8; Q-N7, Q-V6).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.hardware_support import (
    FINDING_BEHAVIOUR,
    FINDING_BITWISE,
    FINDING_TOLERANCE,
    Session,
    authorized,
    permitted,
    row_comparison,
    scenario,
    uni_checkpoint,
    visible_gpus,
)

pytestmark = pytest.mark.cuda
# Proposed initial tolerances for H1 (CUDA strict vs CPU); unchanged in Unit 005-A (Q-V5).
REL_L2_MEDIAN, REL_L2_MAX, MIN_COSINE = 1e-5, 1e-4, 0.99999
H1_TILES = 128  # tier A: <= 1,024 tiles per run (spec 009-005 §7)
UNI_DIM = 1024


def _uni(tmp: Path, **extra: Any) -> dict[str, Any]:
    path, sha = uni_checkpoint()
    return {"encoder": "uni", "checkpoint": str(path), "sha": sha, "batch": 32, **extra}


def _fixture(tmp: Path) -> dict[str, Any]:
    from plugins.models.fixture import write_fixture_checkpoint

    path = tmp / "fixture.pt"
    return {"encoder": "fixture", "checkpoint": str(path), "sha": write_fixture_checkpoint(path)}


def test_h1_uni_cuda_strict_matches_cpu_within_tolerance(tmp_path: Path) -> None:
    with authorized("B05", tmp_path) as s:
        base = _uni(tmp_path, tiles=H1_TILES, seed=11)
        uuid = s.uuids()[:1]
        cuda = scenario(
            "encode", {**base, "device": "cuda:0", "out": str(tmp_path / "c.npy")}, uuids=uuid
        )
        cpu = scenario("encode", {**base, "device": "cpu", "out": str(tmp_path / "r.npy")})
        tf32 = scenario(
            "encode",
            {**base, "device": "cuda:0", "mode": "default-tf32", "out": str(tmp_path / "t.npy")},
            uuids=uuid,
            unset=("NVIDIA_TF32_OVERRIDE",),
        )
        c, r, t = (np.load(tmp_path / f"{n}.npy") for n in ("c", "r", "t"))
        strict, allowed = row_comparison(c, r), row_comparison(t, r)
        s.record(strict_vs_cpu=strict, tf32_allowed_vs_cpu=allowed, cuda=cuda, cpu=cpu, tf32=tf32)
        assert cuda["numerics_status"] == "enforced", f"[{FINDING_BEHAVIOUR}] not enforced"
        assert cuda["shape"] == [H1_TILES, UNI_DIM] and cuda["dtype"] == "float32"
        assert cuda["finite"] and cpu["finite"]
        assert cuda["device_peak_bytes"] > 0
        within = (
            strict["rel_l2_median"] <= REL_L2_MEDIAN
            and strict["rel_l2_max"] <= REL_L2_MAX
            and strict["cosine_min"] >= MIN_COSINE
        )
        assert within, f"[{FINDING_TOLERANCE}] H1 bounds exceeded: {strict}"


def test_h2_repeated_uni_extraction_same_gpu_is_bitwise(tmp_path: Path) -> None:
    with authorized("B06", tmp_path) as s:
        args = _uni(tmp_path, device="cuda:0", size=4096)
        runs = [
            scenario("extract", {**args, "out": str(tmp_path / f"run{i}")}, uuids=s.uuids()[:1])
            for i in (1, 2)
        ]
        s.record(runs=runs)
        for r in runs:
            assert r["numerics_status"] == "enforced" and r["device_kind"] == "cuda"
            assert r["dim"] == UNI_DIM and r["dtype"] == "float32" and r["finite"]
        a, b = runs
        assert (a["store_id"], a["content_digest"]) == (b["store_id"], b["content_digest"]), (
            f"[{FINDING_BITWISE}] repeated strict UNI extraction differs on one GPU"
        )


def test_h3_repeated_mil_training_same_gpu_is_bitwise(tmp_path: Path) -> None:
    with authorized("B07", tmp_path) as s:
        runs = [
            scenario("train", {"device": "cuda:0", "out": str(tmp_path / f"t{i}")}, uuids=s.uuids())
            for i in (1, 2)
        ]
        s.record(runs=runs)
        assert all(r["numerics_status"] == "enforced" and not r["reused"] for r in runs)
        a, b = runs
        assert a["experiment"] == b["experiment"]
        assert (a["weights_sha256"], a["scores_sha256"]) == (
            b["weights_sha256"],
            b["scores_sha256"],
        ), f"[{FINDING_BITWISE}] repeated strict MIL training differs on one GPU"


@pytest.mark.multi_gpu
def test_h4_equivalent_gpus_are_measured_not_assumed(tmp_path: Path) -> None:
    """Either outcome passes; the result is evidence for Q-N7 / Q-V6, never a policy."""
    with authorized("B08", tmp_path) as s:
        a, b = s.gpus[:2]
        profiles = [scenario("profile", {"device": "cuda:0"}, uuids=[g.uuid]) for g in (a, b)]
        assert profiles[0]["digest"] == profiles[1]["digest"], "the pair is not equivalent"
        fx = _fixture(tmp_path)
        measured: dict[str, Any] = {}
        enc = [
            scenario(
                "encode",
                {
                    **fx,
                    "device": "cuda:0",
                    "tiles": 256,
                    "seed": 5,
                    "out": str(tmp_path / f"f{i}.npy"),
                },
                uuids=[g.uuid],
            )
            for i, g in enumerate((a, b))
        ]
        measured["fixture_encoder"] = row_comparison(
            np.load(tmp_path / "f0.npy"), np.load(tmp_path / "f1.npy")
        )
        mil = [
            scenario("train", {"device": "cuda:0", "out": str(tmp_path / f"m{i}")}, uuids=[g.uuid])
            for i, g in enumerate((a, b))
        ]
        measured["mil_weights_equal"] = mil[0]["weights_sha256"] == mil[1]["weights_sha256"]
        try:
            base = _uni(tmp_path, tiles=256, seed=5)
        except pytest.skip.Exception:
            measured["uni"] = "not measured: checkpoint not provided"
        else:
            for i, g in enumerate((a, b)):
                scenario(
                    "encode",
                    {**base, "device": "cuda:0", "out": str(tmp_path / f"u{i}.npy")},
                    uuids=[g.uuid],
                )
            measured["uni"] = row_comparison(
                np.load(tmp_path / "u0.npy"), np.load(tmp_path / "u1.npy")
            )
        s.record(profile_digest=profiles[0]["digest"], measured=measured, encode=enc, mil=mil)
        assert all(e["numerics_status"] == "enforced" for e in enc)


def _second_gpu(s: Session) -> list[str]:
    others = [g for g in visible_gpus() if g.uuid not in s.uuids() and permitted(s, g)]
    return [*s.uuids(), others[0].uuid] if others else list(s.uuids())


def test_h5_cuda_rng_isolation_and_unrelated_devices(tmp_path: Path) -> None:
    with authorized("B09", tmp_path) as s:
        uuids = _second_gpu(s)
        r = scenario("rng", {"device": "cuda:0"}, uuids=uuids)
        s.record(result=r, visible=len(uuids))
        assert r["solo"] == r["interleaved"] == r["disturbed"], f"[{FINDING_BITWISE}] R1/R3"
        assert r["external_states_restored"], f"[{FINDING_BEHAVIOUR}] R2"
        assert r["unrelated_device_untouched"], f"[{FINDING_BEHAVIOUR}] R4 (cuda:1 touched)"
        assert r["other_device_present"] is (len(uuids) > 1)


def test_h6_deterministic_preflight_on_a_real_context(tmp_path: Path) -> None:
    with authorized("B10", tmp_path) as s:
        u = s.uuids()

        def run(case: str, **kw: Any) -> dict[str, Any]:
            return scenario("preflight", {"device": "cuda:0", "case": case}, uuids=u, **kw)

        results = {
            "ok": run("ok"),
            "missing": run("missing", unset=("CUBLAS_WORKSPACE_CONFIG",)),
            "invalid": run("invalid", env={"CUBLAS_WORKSPACE_CONFIG": ":1:1"}),
            "changed": run("changed"),
            "nondeterministic": run("nondeterministic"),
            "contaminated": run("contaminated"),
        }
        s.record(results=results)
        assert results["ok"]["error"] is None
        for case in ("missing", "invalid"):
            assert results[case]["error"] == "NUMERICAL_PREFLIGHT", case
        assert results["changed"]["first"] is None
        assert results["changed"]["error"] == "NUMERICAL_PREFLIGHT"  # no fallback
        assert results["nondeterministic"]["error"] == "NONDETERMINISTIC_OPERATION"
        assert results["contaminated"]["first"] == "NUMERICAL_CONTEXT_RESTORE"
        assert results["contaminated"]["error"] == "PROCESS_CONTAMINATED"


def test_h7_sigkill_during_strict_cuda_extraction_resumes_bitwise(tmp_path: Path) -> None:
    with authorized("B11", tmp_path) as s:
        args = _uni(tmp_path, device="cuda:0", size=4096)
        u = s.uuids()[:1]
        with pytest.raises(AssertionError, match="exited -9"):
            scenario(
                "extract", {**args, "out": str(tmp_path / "k"), "kill_after_commit": 2}, uuids=u
            )
        resumed = scenario("extract", {**args, "out": str(tmp_path / "k")}, uuids=u)  # same UUID
        control = scenario("extract", {**args, "out": str(tmp_path / "c")}, uuids=u)
        s.record(resumed=resumed, control=control)
        assert resumed["patches_resumed"] > 0
        assert (resumed["store_id"], resumed["content_digest"]) == (
            control["store_id"],
            control["content_digest"],
        ), f"[{FINDING_BITWISE}] the resumed store differs from the uninterrupted one"


def test_h8_performance_of_strict_and_deterministic_execution(tmp_path: Path) -> None:
    """Measured only (Q-N8, Q-V14): no threshold. The default-mode runs never publish."""
    with authorized("B12", tmp_path) as s:
        base = _uni(tmp_path, tiles=512, seed=21)
        u = s.uuids()[:1]
        runs: dict[str, list[dict[str, Any]]] = {"strict": [], "default-tf32": []}
        for i in range(3):  # <= 3 per mode (spec 009-005 §7)
            for mode in runs:
                runs[mode].append(
                    scenario(
                        "encode",
                        {
                            **base,
                            "device": "cuda:0",
                            "mode": mode,
                            "out": str(tmp_path / f"{mode}{i}.npy"),
                        },
                        uuids=u,
                        unset=() if mode == "strict" else ("NVIDIA_TF32_OVERRIDE",),
                    )
                )
        summary = {
            mode: {
                "tiles_per_second": [r["tiles_per_second"] for r in rs],
                "device_peak_bytes": max(r["device_peak_bytes"] for r in rs),
                "host_peak_rss_mib": max(r["host_peak_rss_mib"] or 0 for r in rs),
            }
            for mode, rs in runs.items()
        }
        strict = float(np.median(summary["strict"]["tiles_per_second"]))
        default = float(np.median(summary["default-tf32"]["tiles_per_second"]))
        s.record(summary=summary, strict_overhead=default / strict if strict else None)
        assert all(r["numerics_status"] == "enforced" for r in runs["strict"])
        assert all(r["numerics_status"] == "measurement-only" for r in runs["default-tf32"])
