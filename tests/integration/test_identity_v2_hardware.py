"""SPEC-009 Unit 002, T16: identity checks against real NVIDIA devices (Unit 005 B02–B04).

These run only where the hardware exists, under a reviewed hardware-validation authorization
(`tests/hardware_support.py`). Anywhere else they are reported as `BLOCKED BY HARDWARE`, never as
passed. They observe only: nothing is trained or extracted. Each device is observed in a fresh
interpreter that sees exactly that GPU (`CUDA_VISIBLE_DEVICES=<UUID>`).

Unit 005-A harness fix (spec 009-005 §6.3): B03 and B04 choose an identical, or a differing, pair
among the visible GPUs instead of requiring every visible GPU to match.
"""

from __future__ import annotations

import pytest

from tests.hardware_support import FINDING_BEHAVIOUR, authorized, scenario


@pytest.mark.cuda
def test_real_cuda_profile_is_completely_observed() -> None:
    with authorized("B02") as s:
        p = scenario("profile", {"device": "cuda:0"}, uuids=s.uuids())
        s.record(complete=p["complete"], missing=p["missing"], fields=p["fields"], model=p["model"])
        assert p["complete"], p["missing"]  # model, capability, CUDA, cuDNN, cuBLAS, driver
        assert p["uuid"] and p["uuid"].lower() in s.gpus[0].uuid.lower()
        assert p["model"] == s.gpus[0].name
        # Observed (unenforced) numerics are refused; only an attested context qualifies.
        assert p["observed_refused"] == "EXECUTION_PROFILE_UNQUALIFIED", f"[{FINDING_BEHAVIOUR}]"
        assert p["enforced_status"] == "enforced"


@pytest.mark.multi_gpu
def test_two_identical_gpus_share_one_profile() -> None:
    with authorized("B03") as s:
        a, b = (scenario("profile", {"device": "cuda:0"}, uuids=[g.uuid]) for g in s.gpus[:2])
        s.record(digests=[a["digest"], b["digest"]], model=a["model"])
        assert a["digest"] == b["digest"] and a["uuid"] != b["uuid"]


@pytest.mark.multi_gpu
def test_different_gpu_models_never_share_a_profile() -> None:
    with authorized("B04") as s:
        a, b = (scenario("profile", {"device": "cuda:0"}, uuids=[g.uuid]) for g in s.gpus[:2])
        s.record(models=[a["model"], b["model"]], digests=[a["digest"], b["digest"]])
        assert a["model"] != b["model"] and a["digest"] != b["digest"]
