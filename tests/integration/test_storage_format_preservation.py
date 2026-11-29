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
