"""SPEC-010 Unit 001 (ADR-010A D2): the read-only `cohort/1` -> `dataset/1` projection of the
committed SurGen manifest v1. Nothing under `projects/cohorts/` is written; every C2-bound file
keeps its pinned SHA-256. No image is read and nothing is trained."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from domain.cohort import EligibilityStatus
from domain.dataset_contract import ImageIdRule, from_cohort
from domain.errors import DatasetFormatError
from domain.mil import Partition
from domain.task_binding import bind
from infrastructure.cohort_sources import read_manifest
from infrastructure.dataset_sources import (
    load_binding,
    read_dataset_manifest,
    write_dataset_manifest,
)
from infrastructure.format_support import require_known
from tests.conftest import REPO_ROOT
from tests.dataset_support import write_binding

MANIFEST = REPO_ROOT / "projects/cohorts/surgen-msi/manifests/v1/cohort-manifest.json"
BINDING = REPO_ROOT / "projects/cohorts/surgen-msi/c2-pilot/c2-binding.json"
HISTORICAL_IMAGE_IDS = {
    "SR1482_40X_HE_T130_01": "sr1482_40x_he_t130_01",
    "SR1482_40X_HE_T156_01": "sr1482_40x_he_t156_01",
    "SR1482_40X_HE_T224_01": "sr1482_40x_he_t224_01",
    "SR1482_40X_HE_T368_01": "sr1482_40x_he_t368_01",
    "SR386_40X_HE_T558_01": "sr386_40x_he_t558_01",
}
TERMS: dict[str, str] = {
    "license": "CC BY 4.0 (S-BIAD1285; recorded in SPEC-008 D-10)",
    "access_terms": "SPEC-008 D-10",
}


def _bound_files() -> dict[str, str]:
    files: dict[str, str] = json.loads(BINDING.read_text())["files"]
    return files


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_projection_reproduces_the_eligible_records_and_imported_split(tmp_path: Path) -> None:
    before = {f: _sha(REPO_ROOT / f) for f in _bound_files()}
    cohort = read_manifest(MANIFEST)
    d = from_cohort(
        cohort,
        root="surgen",
        image_format="zeiss-czi",
        license=TERMS["license"],
        access_terms=TERMS["access_terms"],
    )
    eligible = cohort.eligible()
    assert [s.slide_id for s in d.slides] == [r.slide_id for r in eligible]
    for s, r in zip(d.slides, eligible, strict=True):
        assert (s.patient_id, s.site, s.label("msi_dmmr")) == (r.group_id, r.cohort, r.label)
        assert r.partition is not None and s.official_partition is Partition(r.partition)
        assert s.path == r.wsi.file_name and s.image_id == r.slide_id.lower()
    counts = Counter(s.official_partition.value for s in d.slides if s.official_partition)
    assert counts == {p.partition: p.slides for p in cohort.split.partitions if p.slides}
    # The 820-slide view keeps the official 490/165/165 split exactly.
    assert len(d.slides) == 820 and counts == {"train": 490, "validation": 165, "test": 165}
    # Historical identities: the image ids of the SPEC-008 smoke E2E stores (embedding manifests
    # `out/embed-*.manifest.json`, listing a680a938) are reproduced unchanged by lowercase@1.
    assert d.image_id_rule is ImageIdRule.LOWERCASE_V1
    image_ids = {s.slide_id: s.image_id for s in d.slides}
    assert {s: image_ids[s] for s in HISTORICAL_IMAGE_IDS} == HISTORICAL_IMAGE_IDS
    provenance = dict(d.provenance)
    assert provenance["cohort_digest"] == cohort.digest and provenance["cohort_ref"] == cohort.ref
    omitted = sum(r.status is not EligibilityStatus.ELIGIBLE for r in cohort.records)
    assert any("non-eligible cohort records omitted" in n for n in d.limitations) == bool(omitted)
    # Deterministic, and written only where asked.
    again = from_cohort(
        read_manifest(MANIFEST),
        root="surgen",
        image_format="zeiss-czi",
        license=TERMS["license"],
        access_terms=TERMS["access_terms"],
    )
    assert again.digest == d.digest
    assert read_dataset_manifest(write_dataset_manifest(tmp_path, d)) == d
    # The SurGen binary task binds through the generic path with the imported split unchanged.
    task = {
        "id": "surgen-msi-replay",
        "version": "1",
        "type": "binary_classification",
        "classes": list(cohort.target.classes),
        "positive_class": cohort.target.positive_class,
    }
    mapping = {c: c for c in cohort.target.classes}
    path = write_binding(
        tmp_path / "b.yaml",
        task,
        {"strategy": "external@1"},
        mapping=mapping,
        label_field="msi_dmmr",
    )
    bound = bind(d, *load_binding(path))
    assert bound.assignment() == {
        r.slide_id: Partition(r.partition) for r in eligible if r.partition
    }
    facts = dict(bound.derivation)
    assert facts["official_test_slides"] == facts["official_test_evaluated"] == "165"
    after = {f: _sha(REPO_ROOT / f) for f in _bound_files()}
    assert after == before == _bound_files()  # C2-bound files untouched and as pinned


def test_the_format_is_declared_never_guessed() -> None:
    # The adapter takes the format explicitly (keyword-only, no default) and the CLI checks it
    # against the known codes; a malformed code is refused by the domain itself.
    with pytest.raises(DatasetFormatError):
        require_known("czi")
    with pytest.raises(DatasetFormatError):
        from_cohort(
            read_manifest(MANIFEST),
            root="surgen",
            image_format="CZI file",
            license=TERMS["license"],
            access_terms=TERMS["access_terms"],
        )
