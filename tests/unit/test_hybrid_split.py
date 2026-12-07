"""SPEC-010 Unit 001: `official-test+group-stratified@1`. SYNTHETIC patients and labels."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from domain.dataset_contract import DatasetManifest
from domain.errors import SplitError
from domain.hashing import digest
from domain.mil import Partition
from domain.task_binding import BoundDataset, bind
from infrastructure.dataset_sources import load_binding, load_dataset
from tests.dataset_support import HYBRID, TRAIN_TEST, write_binding, write_dataset

TASK = {
    "id": "toy",
    "version": "1",
    "type": "binary_classification",
    "classes": ["neg", "pos"],
    "positive_class": "pos",
}


def dataset(tmp_path: Path, patients: int = 40) -> DatasetManifest:
    rows = []
    for p in range(patients):
        for s in range(1 + p % 3):  # one to three slides per patient
            rows.append(
                {
                    "slide_id": f"S{p:03d}_{s}",
                    "patient_id": f"P{p:03d}",
                    "root": "wsi",
                    "path": f"{p}/{s}.tif",
                    "format": "generic-tiff",
                    "label.outcome": "POS" if p % 2 else "NEG",
                    "official_partition": "te" if p % 5 == 0 else "tr",
                }
            )
    return load_dataset(write_dataset(tmp_path / "ds", rows, official=TRAIN_TEST))


def hybrid(tmp_path: Path, d: DatasetManifest, **split: object) -> BoundDataset:
    path = write_binding(
        tmp_path / "b.yaml", TASK, {**HYBRID, **split}, mapping={"NEG": "neg", "POS": "pos"}
    )
    return bind(d, *load_binding(path))


def test_official_test_is_preserved_exactly(tmp_path: Path) -> None:
    d = dataset(tmp_path)
    b = hybrid(tmp_path, d)
    official_test = {s for s, p in d.official_assignment() if p is Partition.TEST}
    assigned_test = {s for s, p in b.assignment().items() if p is Partition.TEST}
    assert assigned_test == official_test
    official_train = {s for s, p in d.official_assignment() if p is Partition.TRAIN}
    assert {s for s, p in b.assignment().items() if p is not Partition.TEST} == official_train


def test_validation_is_patient_disjoint_stratified_and_near_its_fraction(tmp_path: Path) -> None:
    d = dataset(tmp_path)
    b = hybrid(tmp_path, d)
    by_patient: dict[str, set[Partition]] = {}
    for r in b.eligible():
        assert r.partition is not None
        by_patient.setdefault(r.patient_id, set()).add(r.partition)
    assert all(len(parts) == 1 for parts in by_patient.values())
    validation = [r for r in b.eligible() if r.partition is Partition.VALIDATION]
    train = [r for r in b.eligible() if r.partition is Partition.TRAIN]
    assert {r.label for r in validation} == {"neg", "pos"}
    fraction = len(validation) / (len(validation) + len(train))
    assert 0.15 <= fraction <= 0.35
    assert Counter(r.label for r in validation)["neg"] > 0


def test_hybrid_is_deterministic_and_seeded(tmp_path: Path) -> None:
    d = dataset(tmp_path)
    a, b = hybrid(tmp_path, d), hybrid(tmp_path, d)
    assert a.assignment() == b.assignment() and a.digest == b.digest
    c = hybrid(tmp_path, d, seed=8)
    assert c.assignment() != a.assignment()

    def test_of(x: BoundDataset) -> set[str]:
        return {s for s, p in x.assignment().items() if p is Partition.TEST}

    assert test_of(c) == test_of(a)
    derivation = dict(a.derivation)
    assert derivation["strategy"] == "official-test+group-stratified@1"
    assert derivation["seed"] == "7" and derivation["validation_fraction"] == "0.25"
    eligible = sorted(r.slide_id for r in a.eligible())
    official = dict(d.official_assignment())
    assert derivation["official_assignment_digest"] == digest(
        tuple((s, official[s]) for s in eligible)
    )


def test_too_few_patients_for_validation_is_refused(tmp_path: Path) -> None:
    rows = [
        {
            "slide_id": f"S{p}",
            "patient_id": f"P{p}",
            "root": "wsi",
            "path": f"{p}.tif",
            "format": "generic-tiff",
            "label.outcome": "NEG" if p else "POS",
            "official_partition": "te" if p == 2 else "tr",
        }
        for p in range(3)
    ]
    d = load_dataset(write_dataset(tmp_path / "small", rows, official=TRAIN_TEST))
    with pytest.raises(SplitError, match="validation partition has no eligible"):
        hybrid(tmp_path, d, validation_fraction=0.1)
