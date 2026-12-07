"""SPEC-010 Unit 001: dataset and bound-dataset documents and tables are write-once and verified.
SYNTHETIC."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from domain.errors import DatasetContractError, ExperimentConflictError, GroupLeakageError
from domain.hashing import digest
from domain.task_binding import bind
from infrastructure.dataset_sources import (
    load_binding,
    load_dataset,
    read_bound,
    read_dataset_manifest,
    write_bound,
    write_dataset_manifest,
    write_table_once,
)
from tests.dataset_support import EXTERNAL, THREE_WAY, write_binding, write_dataset

TASK = {
    "id": "toy",
    "version": "1",
    "type": "binary_classification",
    "classes": ["neg", "pos"],
    "positive_class": "pos",
}


def _dataset(tmp_path: Path) -> Path:
    rows = [
        {
            "slide_id": f"S{p}",
            "patient_id": f"P{p}",
            "root": "wsi",
            "path": f"{p}.czi",
            "format": "zeiss-czi",
            "sha256": f"{p:064x}",
            "label.outcome": "POS" if p % 2 else "NEG",
            "official_partition": ("tr", "tr", "va", "te")[p % 4],
        }
        for p in range(8)
    ]
    return write_dataset(tmp_path / "ds", rows, official=THREE_WAY)


def test_documents_round_trip_and_are_write_once(tmp_path: Path) -> None:
    d = load_dataset(_dataset(tmp_path))
    b = bind(
        d,
        *load_binding(
            write_binding(tmp_path / "b.yaml", TASK, EXTERNAL, mapping={"NEG": "neg", "POS": "pos"})
        ),
    )
    out = tmp_path / "out"
    dp, bp = write_dataset_manifest(out, d), write_bound(out, b)
    assert read_dataset_manifest(dp) == d and read_bound(bp) == b
    assert read_bound(bp).digest == b.digest
    write_dataset_manifest(out, d)  # identical: accepted
    assert load_dataset(_dataset(tmp_path / "elsewhere")) == d  # location-independent
    with pytest.raises(ExperimentConflictError):
        write_dataset_manifest(out, replace(d, display_name="another"))


def test_an_edited_document_is_refused(tmp_path: Path) -> None:
    d = load_dataset(_dataset(tmp_path))
    path = write_dataset_manifest(tmp_path / "out", d)
    doc = json.loads(path.read_text())
    doc["body"]["slides"][0]["patient_id"] = "P7"
    path.write_text(json.dumps(doc))
    with pytest.raises(DatasetContractError, match="digest"):
        read_dataset_manifest(path)
    doc["digest"] = digest(doc["body"])
    path.write_text(json.dumps(doc))
    # A re-signed edit is re-validated on decode: patient P7 now spans two official partitions.
    with pytest.raises(GroupLeakageError):
        read_dataset_manifest(path)


def test_pinned_slide_table_is_verified_before_parsing(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    table = ds / "slides.csv"
    table.write_text(table.read_text().replace("NEG", "POS", 1))
    with pytest.raises(DatasetContractError, match="differs from the pinned"):
        load_dataset(ds)


def test_unknown_descriptor_keys_and_columns_are_refused(tmp_path: Path) -> None:
    write_dataset(
        tmp_path / "a",
        [
            {
                "slide_id": "S1",
                "patient_id": "P1",
                "root": "wsi",
                "path": "a.czi",
                "format": "zeiss-czi",
                "label.outcome": "A",
                "organ": "lung",
            }
        ],
    )
    with pytest.raises(DatasetContractError, match="unknown column"):
        load_dataset(tmp_path / "a")
    row = {
        "slide_id": "S1",
        "patient_id": "P1",
        "root": "wsi",
        "path": "a.czi",
        "format": "zeiss-czi",
        "label.outcome": "A",
    }
    write_dataset(tmp_path / "b", [row], extra={"defaults": {"format": "zeiss-czi"}})
    with pytest.raises(DatasetContractError, match="unknown key"):
        load_dataset(tmp_path / "b")


def test_tables_are_write_once(tmp_path: Path) -> None:
    path = tmp_path / "split.csv"
    rows = [{"slide_id": "S1", "partition": "train"}]
    sha = write_table_once(path, ("slide_id", "partition"), rows)
    assert write_table_once(path, ("slide_id", "partition"), rows) == sha
    assert path.read_text() == "slide_id,partition\nS1,train\n"
    with pytest.raises(ExperimentConflictError):
        write_table_once(path, ("slide_id", "partition"), [{"slide_id": "S1", "partition": "test"}])
