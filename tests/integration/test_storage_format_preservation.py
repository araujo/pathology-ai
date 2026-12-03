"""SPEC-009 Unit 001 / ADR-009C D6: formats, bytes and identity digests are unchanged.

`goldens-v1.json` was captured with `python -m tests.storage_goldens` at baseline `73fd6fc`,
before any Unit 001 change. Locks, staging and abandoned temporaries must never appear inside an
artifact directory.
"""

from __future__ import annotations

import json
from pathlib import Path

from tests.storage_goldens import GOLDENS, compute_goldens


def test_every_baseline_golden_is_reproduced(tmp_path: Path) -> None:
    expected = json.loads(GOLDENS.read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(compute_goldens(tmp_path)))
    for section in expected:
        assert actual[section] == expected[section], section


def test_spec008_documents_are_byte_identical_to_their_pins() -> None:
    g = json.loads(GOLDENS.read_text(encoding="utf-8"))["spec008_documents"]
    assert g["cohort_outputs"] == g["pinned_cohort_outputs"]
    assert g["inventory"] == g["pinned_inventory"]
    assert g["pilot_selection"] == g["pinned_pilot_selection"]


def test_artifact_directories_hold_exactly_the_v1_file_set() -> None:
    g = json.loads(GOLDENS.read_text(encoding="utf-8"))
    for key in ("contract_store", "pipeline_store"):
        files = set(g[key]["files"])
        chunks = {f for f in files if f.startswith("chunks/")}
        assert files - chunks == {"header.json", "embeddings.npy", "level0.npy", "manifest.json"}
        assert all(Path(f).name[0] != "." for f in files)
    assert set(g["mil"]["checkpoint_files"]) == {"weights.bin", "checkpoint.json"}


# --------------------------------------------------------------------------- SPEC-009 Unit 002


def test_v2_goldens_reproduce(tmp_path: Path) -> None:
    """T11: v2 canonical forms and identities, pinned with Unit 002 (synthetic profiles)."""
    from tests.identity_goldens import GOLDENS_V2, compute_goldens_v2

    expected = json.loads(GOLDENS_V2.read_text(encoding="utf-8"))
    actual = json.loads(json.dumps(compute_goldens_v2(tmp_path)))
    for section in expected:
        assert actual[section] == expected[section], section


def test_v1_and_v2_identities_never_coincide() -> None:
    """Version-domain separation: the same content gets distinct v1 and v2 identities."""
    from tests.identity_goldens import GOLDENS_V2

    v1 = json.loads(GOLDENS.read_text(encoding="utf-8"))["pipeline_store"]
    v2 = json.loads(GOLDENS_V2.read_text(encoding="utf-8"))["pipeline_v2"]
    assert v1["content_digest"] == v2["content_digest"]  # identical embedding bytes
    assert v1["store_id"] != v2["store_id"] and v1["run_identity"] != v2["run_identity"]


# --------------------------------------------------------------------------- SPEC-009 Unit 003


def test_enforced_profile_goldens_reproduce_and_separate_from_observed() -> None:
    """G1: enforced (`execution-profile/2`) canonical forms are pinned; enforced and observed
    profiles derive distinct store and experiment identities."""
    from tests.numerics_goldens import GOLDENS_ENFORCED, compute_goldens_enforced

    expected = json.loads(GOLDENS_ENFORCED.read_text(encoding="utf-8"))
    assert json.loads(json.dumps(compute_goldens_enforced())) == expected
    for ids in expected["identities"].values():
        assert ids["store_id_enforced"] != ids["store_id_observed"]
        assert ids["experiment_enforced"] != ids["experiment_observed"]
