"""SPEC-009 Unit 005-A, work package C: the hardware-test catalog is complete and executable.

- Every B01–B17 and V01–V15 entry names a real test whose body calls `authorized("<id>")`, and
  every test in the hardware files is catalogued (traceability is one-to-one).
- No placeholder or unconditional skip is left in the hardware test files.
- The gate blocks without hardware or authorization, fails on a misconfigured campaign, and
  enforces operations, revision, devices and the GPU-hour budget (simulated GPUs and registry).
- Evidence is redacted.
"""

from __future__ import annotations

import ast
import datetime as dt
import json
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

import tests.hardware_support as hs
from infrastructure.authorizations import OPERATIONS, SCHEMA
from tests.conftest import REPO_ROOT

FILES = (
    "tests/unit/test_torch_encoders.py",
    "tests/integration/test_identity_v2_hardware.py",
    "tests/integration/test_numerics_hardware.py",
    "tests/integration/test_orchestration_hardware.py",
    "tests/integration/test_hardware_validation.py",
)
IDS = {f"B{i:02d}" for i in range(1, 18)} | {f"V{i:02d}" for i in range(1, 16)}


def _functions(path: str) -> dict[str, ast.FunctionDef]:
    tree = ast.parse((REPO_ROOT / path).read_text())
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}


def _gated_ids(fn: ast.FunctionDef) -> set[str]:
    return {
        str(c.args[0].value)
        for c in ast.walk(fn)
        if isinstance(c, ast.Call)
        and getattr(c.func, "id", None) in ("authorized", "gate")
        and c.args
        and isinstance(c.args[0], ast.Constant)
    }


def test_the_catalog_covers_exactly_b01_b17_and_v01_v15() -> None:
    assert set(hs.CATALOG) == IDS


@pytest.mark.parametrize("test_id", sorted(IDS))
def test_every_entry_is_complete_and_names_a_gated_test(test_id: str) -> None:
    t = hs.CATALOG[test_id]
    for name in ("requirement", "expected", "acceptance", "evidence", "operation"):
        assert getattr(t, name), name
    assert t.failures and t.operation in OPERATIONS
    assert t.limits.gpu_seconds >= 0 and t.limits.storage_mib > 0
    path, _, func = t.nodeid.partition("::")
    fn = _functions(path).get(func)
    assert fn is not None, t.nodeid
    assert _gated_ids(fn) == {test_id}


def test_every_hardware_test_is_catalogued_once() -> None:
    catalogued = {t.nodeid for t in hs.CATALOG.values()}
    found = set()
    for path in FILES:
        for name, fn in _functions(path).items():
            if name.startswith("test_") and _gated_ids(fn):
                found.add(f"{path}::{name}")
    assert found == catalogued


def test_no_placeholder_or_unconditional_skip_remains() -> None:
    for path in FILES[1:]:
        text = (REPO_ROOT / path).read_text()
        assert "defined for Unit 005" not in text
        for fn in _functions(path).values():
            for node in fn.body:  # a skip at the top level of a test body is unconditional
                call = node.value if isinstance(node, ast.Expr) else None
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                    assert call.func.attr != "skip", f"{path}::{fn.name}"


def test_pair_selection_fixes_the_b03_b04_harness_gap() -> None:
    a1, a2, b1 = hs.Gpu(0, "GPU-a1", "A"), hs.Gpu(1, "GPU-a2", "A"), hs.Gpu(2, "GPU-b1", "B")
    assert hs.pick([a1, b1, a2], 2, "identical") == (a1, a2)
    assert hs.pick([a1, a2, b1], 2, "different") == (a1, b1)
    assert hs.pick([a1, a2], 2, "different") is None
    assert hs.pick([a1], 2, "any") is None and hs.pick([], 0, "any") == ()


def test_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(hs.SALT_ENV, "salt-1")
    one = hs.redact("GPU-1234")
    monkeypatch.setenv(hs.SALT_ENV, "salt-2")
    assert one.startswith("h:") and one != hs.redact("GPU-1234") and "1234" not in one
    import socket

    with pytest.raises(AssertionError, match="unredacted"):
        hs.assert_redacted(json.dumps({"host": socket.gethostname()}))


# --------------------------------------------------------------------------- the gate

GPUS = (hs.Gpu(0, "GPU-11111111-1111-4111-8111-111111111111", "NVIDIA Test GPU"),)


def _campaign(**over: Any) -> dict[str, Any]:
    today = dt.date.today()
    doc: dict[str, Any] = yaml.safe_load(
        (REPO_ROOT / "projects/spec009/proposed/hwval-agdx-campaign.proposed.yaml").read_text()
    )["entry"]
    doc["id"] = doc["campaign"]["id"] = "hwval-test"
    doc["approved_by"], doc["approved_on"] = "reviewer", str(today)
    c = doc["campaign"]
    c.update(
        code_revision="b" * 40,
        valid_from=str(today - dt.timedelta(days=1)),
        valid_until=str(today + dt.timedelta(days=1)),
    )
    c["devices"].update(models=["NVIDIA Test GPU"], uuid_hashes=[])
    for key, value in over.items():
        c[key] = value
    return doc


@pytest.fixture
def simulated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    def configure(entry: dict[str, Any] | None, *, revision: str = "b" * 40) -> None:
        registry = tmp_path / "projects/spec009/hardware-validation-authorizations.yaml"
        registry.parent.mkdir(parents=True, exist_ok=True)
        entries = [] if entry is None else [entry]
        registry.write_text(yaml.safe_dump({"schema": SCHEMA, "authorizations": entries}))
        monkeypatch.setattr(hs, "REPO_ROOT", tmp_path)
        monkeypatch.setattr(hs, "_revision", lambda: (revision, True))
        monkeypatch.setattr(hs, "visible_gpus", lambda: GPUS)
        monkeypatch.setenv(hs.AUTH_ENV, "hwval-test")
        monkeypatch.setenv(hs.EVIDENCE_ENV, str(tmp_path / "evidence"))
        monkeypatch.setenv(hs.SALT_ENV, "salt")

    return configure


def test_without_gpus_a_test_is_blocked_by_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hs, "visible_gpus", lambda: ())
    with pytest.raises(pytest.skip.Exception, match="BLOCKED BY HARDWARE: B05 needs 1 NVIDIA GPUs"):
        hs.gate("B05")
    with pytest.raises(pytest.skip.Exception, match="BLOCKED BY HARDWARE: B04 needs 2"):
        hs.gate("B04")


def test_a_homogeneous_host_blocks_the_different_model_test(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(hs, "visible_gpus", lambda: GPUS * 2)
    with pytest.raises(pytest.skip.Exception, match="of different models"):
        hs.gate("B04")


def test_without_an_authorization_nothing_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hs, "visible_gpus", lambda: GPUS)
    monkeypatch.delenv(hs.AUTH_ENV, raising=False)
    with pytest.raises(
        pytest.skip.Exception, match="no reviewed hardware-validation authorization"
    ):
        hs.gate("B02")


def test_an_authorized_campaign_opens_a_session_and_writes_redacted_evidence(
    simulated: Any,
) -> None:
    simulated(_campaign())
    with hs.authorized("B02") as s:
        assert s.gpus == GPUS and s.campaign.campaign_id == "hwval-test"
        s.record(sample=1)
    evidence = Path(s.evidence_dir)
    doc = json.loads((evidence / "B02-profile.json").read_text())
    assert doc["outcome"] == "passed" and doc["gpus"][0]["uuid"].startswith("h:")
    assert GPUS[0].uuid not in (evidence / "B02-profile.json").read_text()
    assert json.loads((evidence / "budget.json").read_text())["B02"]["gpu_seconds"] >= 0


@pytest.mark.parametrize(
    "entry,revision,match",
    [
        (_campaign(operations=["runtime-inventory"]), "b" * 40, "orchestration is not authorized"),
        (_campaign(), "c" * 40, "not the approved revision"),
        (None, "b" * 40, "not in the reviewed registry"),
    ],
)
def test_a_misconfigured_campaign_fails_loudly(
    simulated: Any, entry: Any, revision: str, match: str
) -> None:
    simulated(entry, revision=revision)
    with pytest.raises((pytest.fail.Exception, Exception), match=match):
        hs.gate("V01")


def test_devices_outside_the_campaign_are_refused(simulated: Any) -> None:
    entry = _campaign()
    entry["campaign"]["devices"]["models"] = ["NVIDIA Other GPU"]
    simulated(entry)
    with pytest.raises(pytest.fail.Exception, match="model .* is not permitted"):
        hs.gate("B02")


def test_the_gpu_hour_budget_is_enforced_before_running(simulated: Any, tmp_path: Path) -> None:
    entry = _campaign()
    entry["campaign"]["limits"]["max_gpu_hours"] = 1
    simulated(entry)
    (tmp_path / "evidence").mkdir()
    (tmp_path / "evidence/budget.json").write_text(json.dumps({"B05": {"gpu_seconds": 3500.0}}))
    with pytest.raises(pytest.fail.Exception, match="BUDGET.*gpu_seconds"):
        hs.gate("B13")  # 3600 GPU-seconds more would exceed 1 GPU-hour


# --------------------------------------------------------------------------- C-A5


def test_missing_evidence_is_a_deployment_prerequisite(
    simulated: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    simulated(_campaign())
    monkeypatch.delenv(hs.EVIDENCE_ENV)
    with pytest.raises(pytest.skip.Exception, match="^BLOCKED BY DEPLOYMENT PREREQUISITES"):
        hs.gate("B02")


def test_a_missing_second_account_is_a_deployment_prerequisite(
    simulated: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    simulated(_campaign())
    monkeypatch.setattr("tests.hardware_support.sys.platform", "linux")
    monkeypatch.delenv(hs.SECOND_USER_ENV, raising=False)
    with pytest.raises(pytest.skip.Exception, match="^BLOCKED BY DEPLOYMENT PREREQUISITES"):
        hs.gate("V09")


@pytest.mark.parametrize(
    "limit,used", [("slides", 159.0), ("patches", 199_000.0), ("storage_mib", 25_600.0)]
)
def test_cumulative_campaign_limits_are_enforced_before_a_test(
    simulated: Any, tmp_path: Path, limit: str, used: float
) -> None:
    simulated(_campaign())
    (tmp_path / "evidence").mkdir()
    (tmp_path / "evidence/budget.json").write_text(json.dumps({"earlier": {limit: used}}))
    with pytest.raises(pytest.fail.Exception, match=f"BUDGET.*{limit}"):
        hs.gate("B13")  # its declared slides/patches/storage would cross the campaign limit


def test_patches_per_slide_above_the_campaign_limit_are_refused(simulated: Any) -> None:
    entry = _campaign()
    entry["campaign"]["limits"]["max_patches_per_slide"] = 100
    simulated(entry)
    with pytest.raises(pytest.fail.Exception, match="patches per slide"):
        hs.gate("B06")


def test_actual_usage_is_measured_charged_and_enforced(simulated: Any, tmp_path: Path) -> None:
    import numpy as np

    simulated(_campaign())
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(pytest.fail.Exception, match="exceeded its declared limits.*patches"):
        with hs.authorized("B02", work):  # B02 declares 0 patches
            np.save(work / "tiles.npy", np.zeros((5, 4), np.float32))
    ledger = json.loads((tmp_path / "evidence/budget.json").read_text())
    assert ledger["B02"]["patches"] == 5.0  # charged even though the test failed
    doc = json.loads((tmp_path / "evidence/B02-profile.json").read_text())
    assert doc["outcome"] == "failed" and doc["results"]["exceeded"] == {"patches": 5.0}


def test_the_gpu_time_allowance_is_a_hard_timeout(simulated: Any) -> None:
    simulated(_campaign())
    with hs.authorized("B02") as s:
        s.started -= hs.CATALOG["B02"].limits.gpu_seconds + 1  # the allowance is used up
        with pytest.raises(pytest.fail.Exception, match="allowance is used up"):
            hs.scenario("profile", {"device": "cpu"})
        s.started = time.time()


def test_synthetic_bags_are_not_counted_as_slides(tmp_path: Path) -> None:
    store = tmp_path / "pai-emb-0123"
    store.mkdir()
    import numpy as np

    np.save(store / "embeddings.npy", np.zeros((7, 4), np.float32))
    header = {"body": {"identity": {"encoder": {"component": {"name": "synthetic-mil-bag"}}}}}
    (store / "header.json").write_text(json.dumps(header))
    usage = hs.account(tmp_path)
    assert (usage["slides"], usage["patches"], usage["synthetic_bags"]) == (0.0, 0.0, 1.0)
    header["body"]["identity"]["encoder"]["component"]["name"] = "uni"
    (store / "header.json").write_text(json.dumps(header))
    assert (hs.account(tmp_path)["slides"], hs.account(tmp_path)["patches"]) == (1.0, 7.0)
