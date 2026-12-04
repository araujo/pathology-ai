"""SPEC-009 Unit 005-A, work package D (Q-V2): the campaign binding of hardware-validation
authorizations, and the proposed AGDX entry, which must stay inactive until approved."""

from __future__ import annotations

import copy
import datetime as dt
from pathlib import Path
from typing import Any

import pytest
import yaml

from domain.errors import ExecutionProfileUnqualifiedError
from infrastructure.authorizations import (
    OPERATIONS,
    REGISTRY,
    SCHEMA,
    campaign_binding,
    hardware_validation_authorization,
    load_authorizations,
    parse_campaign,
)
from tests.conftest import REPO_ROOT

PROPOSAL = REPO_ROOT / "projects/spec009/proposed/hwval-agdx-campaign.proposed.yaml"
AUTH_ID = "hwval-20270110-agdx"
FILLED: dict[str, Any] = {
    "id": AUTH_ID,
    "approved_by": "architecture reviewer",
    "approved_on": "2027-01-08",
    "code_revision": "a" * 40,
    "valid_from": "2027-01-10",
    "valid_until": "2027-01-20",
    "models": ["NVIDIA A100-SXM4-80GB"],
    "uuid_hashes": ["h:1a2b3c4d"],
}


def _proposed_entry() -> dict[str, Any]:
    doc = yaml.safe_load(PROPOSAL.read_text())
    return copy.deepcopy(doc["entry"])


def _filled() -> dict[str, Any]:
    e = _proposed_entry()
    e["id"] = e["campaign"]["id"] = AUTH_ID
    e["approved_by"], e["approved_on"] = FILLED["approved_by"], FILLED["approved_on"]
    c = e["campaign"]
    c["code_revision"] = FILLED["code_revision"]
    c["valid_from"], c["valid_until"] = FILLED["valid_from"], FILLED["valid_until"]
    c["devices"]["models"], c["devices"]["uuid_hashes"] = FILLED["models"], FILLED["uuid_hashes"]
    return e


def _registry(tmp: Path, *entries: dict[str, Any]) -> Path:
    path = tmp / REGISTRY
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"schema": SCHEMA, "authorizations": list(entries)}))
    return tmp


def test_the_committed_registry_stays_empty_and_the_proposal_inactive() -> None:
    assert load_authorizations(REPO_ROOT) == {}
    doc = yaml.safe_load(PROPOSAL.read_text())
    assert doc["status"] == "proposed-inactive"
    with pytest.raises(ExecutionProfileUnqualifiedError, match="not in the reviewed registry"):
        hardware_validation_authorization(REPO_ROOT, doc["entry"]["id"])


def test_the_unfilled_proposal_is_refused_as_a_binding() -> None:
    with pytest.raises(ExecutionProfileUnqualifiedError, match="code_revision"):
        parse_campaign(_proposed_entry()["campaign"])


def test_the_filled_proposal_binds_every_required_element(tmp_path: Path) -> None:
    root = _registry(tmp_path, _filled())
    day = dt.date(2027, 1, 12)
    auth = hardware_validation_authorization(root, AUTH_ID, today=day)
    assert auth.device_kinds == ("cuda",) and "not production" in auth.limitation
    c = campaign_binding(root, AUTH_ID, today=day)
    assert c is not None
    assert c.code_revision == "a" * 40 and c.execution_profiles == ("strict-fp32@1",)
    assert c.device_models == tuple(FILLED["models"]) and c.max_gpus == 16
    # At most two real WSI fixtures (C-A2): F-CZI-01 as an engineering fixture only.
    assert [f[0] for f in c.fixtures] == ["F-SVS-01", "F-CZI-01"]
    from tests.imaging_support import CZI_FIXTURE_SHA256, CZI_FIXTURE_SIZE, SVS_FIXTURE_SHA256

    assert dict((f[0], f[1:]) for f in c.fixtures) == {
        "F-SVS-01": (SVS_FIXTURE_SHA256, 1_938_955),
        "F-CZI-01": (CZI_FIXTURE_SHA256, CZI_FIXTURE_SIZE),
    }
    assert c.encoder_checkpoint is not None and c.encoder_checkpoint[0] == "uni"
    assert c.operations == OPERATIONS
    assert c.limit("max_gpu_hours") == 20 and c.limit("max_patches_per_slide") == 1024
    assert "are ever committed" in c.retention and "deletes them" in c.retention


@pytest.mark.parametrize(
    "day,valid",
    [("2027-01-09", False), ("2027-01-10", True), ("2027-01-20", True), ("2027-01-21", False)],
)
def test_an_authorization_is_refused_outside_its_validity_window(
    tmp_path: Path, day: str, valid: bool
) -> None:
    root = _registry(tmp_path, _filled())
    if valid:
        hardware_validation_authorization(root, AUTH_ID, today=dt.date.fromisoformat(day))
    else:
        with pytest.raises(ExecutionProfileUnqualifiedError, match="valid from"):
            hardware_validation_authorization(root, AUTH_ID, today=dt.date.fromisoformat(day))


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("scientific_training", True, "never authorizes scientific training"),
        ("operations", ["cohort-training"], "unknown operations"),
        ("execution_profiles", ["relaxed-tf32@1"], "only strict-fp32@1"),
        ("code_revision", "151304a", "40-character"),
        ("valid_until", "2027-01-01", "precedes"),
        ("retention", "", "retention"),
    ],
)
def test_a_campaign_that_could_exceed_engineering_validation_is_refused(
    field: str, value: Any, match: str
) -> None:
    c = _filled()["campaign"]
    c[field] = value
    with pytest.raises(ExecutionProfileUnqualifiedError, match=match):
        parse_campaign(c)


def test_limits_and_fields_are_exact(tmp_path: Path) -> None:
    e = _filled()
    del e["campaign"]["limits"]["max_gpu_hours"]
    with pytest.raises(ExecutionProfileUnqualifiedError, match="limits"):
        load_authorizations(_registry(tmp_path, e))
    e = _filled()
    e["campaign"]["bypass"] = True
    with pytest.raises(ExecutionProfileUnqualifiedError, match="fields must be exactly"):
        load_authorizations(_registry(tmp_path / "b", e))


def test_entries_without_a_campaign_still_load(tmp_path: Path) -> None:
    e = _filled()
    del e["campaign"]
    root = _registry(tmp_path, e)
    assert hardware_validation_authorization(root, AUTH_ID).authorization_id == AUTH_ID
    assert campaign_binding(root, AUTH_ID) is None
