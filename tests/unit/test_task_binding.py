"""SPEC-010 Unit 001: binding a dataset to a task, and the three split strategies. SYNTHETIC."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from application.dataset_service import DatasetService
from domain.dataset_contract import SLIDE_IS_PATIENT_LIMITATION, DatasetManifest
from domain.errors import (
    DatasetContractError,
    GroupLeakageError,
    LabelMappingError,
    PatientLabelInheritanceError,
    SplitError,
    UnsupportedTaskError,
)
from domain.hashing import digest
from domain.mil import LabelStatus, Partition, SplitFractions
from domain.orchestration import SlideBatch, parse_slide_rows
from domain.task_binding import (
    OFFICIAL_TEST_HYBRID,
    SLIDE_LEVEL_METRICS_LIMITATION,
    BoundDataset,
    BoundRecord,
    SplitRequest,
    TaskBinding,
    bind,
)
from infrastructure.dataset_sources import (
    load_binding,
    load_dataset,
    read_bound,
    read_dataset_manifest,
    write_bound,
    write_dataset_manifest,
)
from infrastructure.format_support import FORMAT_SUPPORT
from tests.dataset_support import (
    EXTERNAL,
    GENERATED,
    HYBRID,
    THREE_WAY,
    TRAIN_TEST,
    write_binding,
    write_dataset,
)

BINARY: dict[str, Any] = {
    "id": "toy-binary",
    "version": "1",
    "type": "binary_classification",
    "classes": ["neg", "pos"],
    "positive_class": "pos",
}
MULTI: dict[str, Any] = {
    "id": "toy-multi",
    "version": "1",
    "type": "multiclass_classification",
    "classes": ["x", "y", "z"],
}


def rows(
    n_patients: int = 12, slides: int = 2, official: str | None = None
) -> list[dict[str, str]]:
    out = []
    for p in range(n_patients):
        for s in range(slides):
            row = {
                "slide_id": f"S{p:02d}_{s}",
                "patient_id": f"P{p:02d}",
                "root": "wsi",
                "path": f"p{p}/s{s}.czi",
                "format": "zeiss-czi",
                "tissue": "lung" if p % 3 else "breast",
                "label.outcome": ("NEG", "POS", "UNK")[p % 3],
            }
            if official == "train-test":
                row["official_partition"] = "te" if p % 4 == 3 else "tr"
            elif official == "three-way":
                row["official_partition"] = ("tr", "tr", "va", "te")[p % 4]
            out.append(row)
    return out


def dataset(tmp_path: Path, official: str | None = None, **kw: object) -> DatasetManifest:
    names = {"train-test": TRAIN_TEST, "three-way": THREE_WAY}.get(official or "")
    return load_dataset(
        write_dataset(tmp_path / f"ds-{official}", rows(official=official), official=names, **kw)  # type: ignore[arg-type]
    )


def binding(
    tmp_path: Path,
    task: Mapping[str, Any] = BINARY,
    split: Mapping[str, Any] = GENERATED,
    mapping: Mapping[Any, str] | None = None,
    **kw: Any,
) -> tuple[TaskBinding, SplitRequest]:
    kw.setdefault("exclude_values", ["UNK"])
    path = write_binding(
        tmp_path / "binding.yaml",
        task,
        split,
        mapping=mapping if mapping is not None else {"NEG": "neg", "POS": "pos"},
        **kw,
    )
    return load_binding(path)


def test_binary_binding_maps_excludes_and_records_patients(tmp_path: Path) -> None:
    d = dataset(tmp_path)
    b = bind(d, *binding(tmp_path))
    assert len(b.records) == len(d.slides)
    excluded = [r for r in b.records if r.status is LabelStatus.UNLABELED]
    assert excluded and all(r.reason == "excluded_value:UNK" and r.label is None for r in excluded)
    eligible = b.eligible()
    assert {r.label for r in eligible} == {"neg", "pos"}
    assert all(r.patient_id == d.slide(r.slide_id).patient_id for r in b.records)
    labels = b.slide_labels()
    assert {lbl.group_id for lbl in labels} == {r.patient_id for r in b.records}
    assert all(lbl.source == d.ref and lbl.source_version == b.bound_id for lbl in labels)


def test_unmapped_raw_values_are_listed_and_refused(tmp_path: Path) -> None:
    with pytest.raises(LabelMappingError, match="'UNK' \\(8 slide"):
        bind(dataset(tmp_path), *binding(tmp_path, exclude_values=[]))


def test_mapping_must_cover_every_class_and_use_only_task_classes(tmp_path: Path) -> None:
    with pytest.raises(LabelMappingError, match="no raw value maps"):
        binding(tmp_path, mapping={"NEG": "neg", "POS": "neg"})
    with pytest.raises(LabelMappingError, match="not a class"):
        binding(tmp_path, mapping={"NEG": "neg", "POS": "positive"})
    with pytest.raises(LabelMappingError, match="both mapped and excluded"):
        binding(tmp_path, exclude_values=["POS"])


def test_yaml_raw_values_must_be_quoted_strings(tmp_path: Path) -> None:
    with pytest.raises(DatasetContractError, match="quoted strings"):
        binding(tmp_path, mapping={0: "neg", 1: "pos"})


def test_missing_label_refuse_and_exclude(tmp_path: Path) -> None:
    r = rows()
    r[0]["label.outcome"] = ""
    d = load_dataset(write_dataset(tmp_path / "ds", r))
    with pytest.raises(LabelMappingError, match="missing_label is refuse"):
        bind(d, *binding(tmp_path))
    b = bind(d, *binding(tmp_path, missing_label="exclude"))
    rec = next(x for x in b.records if x.slide_id == "S00_0")
    assert rec.status is LabelStatus.UNLABELED and rec.reason == "missing_label"


def test_two_bindings_over_one_dataset_are_distinct_and_deterministic(tmp_path: Path) -> None:
    d = dataset(tmp_path)
    b1 = bind(d, *binding(tmp_path))
    assert bind(d, *binding(tmp_path)).digest == b1.digest
    merged = binding(
        tmp_path,
        task=MULTI,
        mapping={"NEG": "x", "POS": "y", "UNK": "z"},
        exclude_values=[],
    )
    b2 = bind(d, *merged)
    assert b2.digest != b1.digest and {r.label for r in b2.eligible()} == {"x", "y", "z"}
    assert b2.dataset_digest == b1.dataset_digest == d.digest


def test_filters_are_explicit_and_recorded(tmp_path: Path) -> None:
    d = dataset(tmp_path)
    b = bind(d, *binding(tmp_path, filters={"tissue": ["lung"]}))
    assert all(d.slide(r.slide_id).tissue == "lung" for r in b.records)
    assert dict(b.derivation)["filtered_out"] == str(len(d.slides) - len(b.records))
    with pytest.raises(DatasetContractError, match="unknown filter field"):
        binding(tmp_path, filters={"organ": ["lung"]})
    with pytest.raises(DatasetContractError, match="no slide in scope"):
        bind(d, *binding(tmp_path, filters={"tissue": ["skin"]}))


def test_patient_level_labels_need_declared_inheritance(tmp_path: Path) -> None:
    fields = {"outcome": {"kind": "categorical", "level": "patient"}}
    d = load_dataset(write_dataset(tmp_path / "ds", rows(), label_fields=fields))
    with pytest.raises(PatientLabelInheritanceError, match="declared"):
        bind(d, *binding(tmp_path))
    b = bind(d, *binding(tmp_path, patient_label_inheritance="declared"))
    assert any("declared inheritance" in n for n in b.limitations)
    single = load_dataset(write_dataset(tmp_path / "one", rows(slides=1), label_fields=fields))
    assert bind(single, *binding(tmp_path)).eligible()  # one slide per patient: nothing inherited


@pytest.mark.parametrize(
    "task_type", ["multilabel_classification", "ordinal_classification", "regression"]
)
def test_unsupported_task_types_are_refused_not_substituted(tmp_path: Path, task_type: str) -> None:
    with pytest.raises(UnsupportedTaskError, match="never substituted"):
        binding(tmp_path, task={**MULTI, "type": task_type})


# --------------------------------------------------------------------------- splits


def test_generated_split_records_no_assignment(tmp_path: Path) -> None:
    b = bind(dataset(tmp_path), *binding(tmp_path))
    assert all(r.partition is None for r in b.records)
    assert dict(b.derivation) == {
        "filtered_out": "0",
        "metric_unit": "slide",
        "patient_identity": "declared",
        "seed": "7",
        "strategy": "group-stratified@1",
    }
    with pytest.raises(SplitError, match="generate_split"):
        b.assignment()


def test_official_split_is_never_silently_discarded(tmp_path: Path) -> None:
    d = dataset(tmp_path, "train-test")
    with pytest.raises(SplitError, match="official split"):
        bind(d, *binding(tmp_path))
    b = bind(d, *binding(tmp_path, split={**GENERATED, "ignore_official": "benchmark reuse"}))
    assert "official split ignored: benchmark reuse" in b.limitations
    with pytest.raises(SplitError, match="no official split to ignore"):
        bind(dataset(tmp_path), *binding(tmp_path, split={**GENERATED, "ignore_official": "x"}))
    with pytest.raises(SplitError, match="needs the dataset's official split"):
        bind(dataset(tmp_path), *binding(tmp_path, split=EXTERNAL))


def test_external_split_is_imported_unchanged(tmp_path: Path) -> None:
    d = dataset(tmp_path, "three-way")
    b = bind(d, *binding(tmp_path, split=EXTERNAL))
    official = dict(d.official_assignment())
    assert b.assignment() == {r.slide_id: official[r.slide_id] for r in b.eligible()}
    assert "official_assignment_digest" in dict(b.derivation)
    with pytest.raises(SplitError, match="validation partition has no eligible"):
        bind(dataset(tmp_path, "train-test"), *binding(tmp_path, split=EXTERNAL))


def test_split_request_shape_is_checked() -> None:
    with pytest.raises(SplitError, match="unknown split strategy"):
        SplitRequest("random@1")
    with pytest.raises(SplitError, match="seed"):
        SplitRequest("external@1", seed=1)
    with pytest.raises(SplitError, match="fractions"):
        SplitRequest("group-stratified@1", seed=1)
    with pytest.raises(SplitError, match="validation_fraction"):
        SplitRequest(OFFICIAL_TEST_HYBRID, seed=1)
    with pytest.raises(SplitError, match="strictly between"):
        SplitRequest(OFFICIAL_TEST_HYBRID, seed=1, validation_fraction=1.0)
    ok = SplitRequest("group-stratified@1", seed=1, fractions=SplitFractions(0.6, 0.2, 0.2))
    assert ok.ignore_official is None


def test_bound_dataset_refuses_a_leaking_record_set(tmp_path: Path) -> None:
    b = bind(dataset(tmp_path, "three-way"), *binding(tmp_path, split=EXTERNAL))
    r0 = b.eligible()[0]
    sibling = next(r for r in b.eligible() if r.patient_id == r0.patient_id and r is not r0)
    other = Partition.TEST if sibling.partition is not Partition.TEST else Partition.TRAIN
    records = tuple(replace(r, partition=other) if r is sibling else r for r in b.records)
    with pytest.raises(GroupLeakageError):
        BoundDataset(b.dataset_ref, b.dataset_digest, b.binding, b.split, records, b.derivation)
    bad = tuple(
        BoundRecord(
            r.slide_id,
            r.image_id,
            r.patient_id,
            r.status,
            "other",
            r.raw_value,
            r.reason,
            r.site,
            r.partition,
        )
        if r is r0
        else r
        for r in b.records
    )
    with pytest.raises(DatasetContractError, match="inconsistent"):
        BoundDataset(b.dataset_ref, b.dataset_digest, b.binding, b.split, bad, b.derivation)


def test_hybrid_split_requires_train_and_test_without_official_validation(tmp_path: Path) -> None:
    with pytest.raises(SplitError, match="has a validation partition"):
        bind(dataset(tmp_path, "three-way"), *binding(tmp_path, split=HYBRID))
    with pytest.raises(SplitError, match="needs the dataset's official split"):
        bind(dataset(tmp_path), *binding(tmp_path, split=HYBRID))


# --------------------------------------------------------------------------- scientific inputs


def _with_checksums(r: list[dict[str, str]]) -> list[dict[str, str]]:
    """Recorded (fake) checksums, so that the slides can be listed for extraction."""
    return [dict(row, sha256=hashlib.sha256(row["slide_id"].encode()).hexdigest()) for row in r]


def _batch(d: DatasetManifest, b: BoundDataset, root: Path) -> SlideBatch:
    """The generated slide list, parsed by the existing SPEC-009 slide-list parser."""
    return parse_slide_rows(DatasetService(FORMAT_SUPPORT).slide_list(d, b, {"wsi": root}))


def test_two_task_bindings_share_identical_extraction_inputs(tmp_path: Path) -> None:
    """C-D3: the dataset keeps raw labels for two fields; two different tasks over it ask the
    encoder for exactly the same inputs, so verified embeddings can serve both."""
    r = [
        dict(row, **{"label.grade": ("G1", "G2", "G3")[i % 3]})
        for i, row in enumerate(_with_checksums(rows()))
    ]
    fields = {
        "grade": {"kind": "categorical", "level": "slide"},
        "outcome": {"kind": "categorical", "level": "slide"},
    }
    d = load_dataset(
        write_dataset(tmp_path / "ds", r, label_fields=fields, image_id_rule="namespaced@1")
    )
    b1 = bind(
        d, *binding(tmp_path, mapping={"NEG": "neg", "POS": "pos", "UNK": "pos"}, exclude_values=[])
    )
    b2 = bind(
        d,
        *binding(
            tmp_path,
            task=MULTI,
            mapping={"G1": "x", "G2": "y", "G3": "z"},
            label_field="grade",
            exclude_values=[],
        ),
    )
    assert b1.digest != b2.digest and b1.binding.task != b2.binding.task
    assert [r.image_id for r in b1.records] == [r.image_id for r in b2.records]
    batch1, batch2 = _batch(d, b1, tmp_path), _batch(d, b2, tmp_path)
    assert batch1 == batch2 and batch1.digest == batch2.digest
    assert {e.image_id for e in batch1.entries} == {s.image_id for s in d.slides}


def test_relocated_roots_change_only_the_operational_locator(tmp_path: Path) -> None:
    """Review items 3 and 7: the slide list is accepted by the existing parser; binding the root
    elsewhere changes the locator only, never the image ids and checksums the batch binds."""
    d = load_dataset(write_dataset(tmp_path / "ds", _with_checksums(rows())))
    b = bind(d, *binding(tmp_path))
    here, there = _batch(d, b, tmp_path / "a"), _batch(d, b, tmp_path / "b")
    assert here.digest == there.digest
    assert not {e.source for e in here.entries} & {e.source for e in there.entries}
    by_image = {s.image_id: s.sha256 for s in d.slides}
    assert all(e.sha256 == by_image[e.image_id] for e in there.entries)


def test_official_test_membership_is_accounted_for(tmp_path: Path) -> None:
    """Review item 6: label policies and filters never shrink the evaluated test set silently;
    the official membership itself is unchanged and its digest recorded."""
    r = rows(official="three-way")
    r[[x["slide_id"] for x in r].index("S07_1")]["label.outcome"] = ""
    d = load_dataset(write_dataset(tmp_path / "ds", r, official=THREE_WAY))
    official_test = sorted(s for s, p in d.official_assignment() if p is Partition.TEST)
    b = bind(
        d,
        *binding(tmp_path, split=EXTERNAL, missing_label="exclude", filters={"tissue": ["lung"]}),
    )
    facts = dict(b.derivation)
    assert facts["official_test_digest"] == digest(tuple(official_test))
    assert (
        facts["official_test_slides"],
        facts["official_test_evaluated"],
        facts["official_test_missing_label"],
        facts["official_test_excluded_value"],
        facts["official_test_filtered_out"],
    ) == ("6", "1", "1", "2", "2")
    assert any(n.startswith("official test partition: 1 of 6") for n in b.limitations)
    tested = {s for s, p in b.assignment().items() if p is Partition.TEST}
    assert tested == {"S07_0"} and tested <= set(official_test)
    whole = bind(
        d,
        *binding(
            tmp_path,
            split=EXTERNAL,
            mapping={"NEG": "neg", "POS": "pos", "UNK": "pos"},
            exclude_values=[],
            missing_label="exclude",
        ),
    )
    assert dict(whole.derivation)["official_test_evaluated"] == "5"  # S07_1 has no label
    full = load_dataset(
        write_dataset(tmp_path / "full", rows(official="three-way"), official=THREE_WAY)
    )
    complete = bind(
        full,
        *binding(
            tmp_path,
            split=EXTERNAL,
            mapping={"NEG": "neg", "POS": "pos", "UNK": "pos"},
            exclude_values=[],
        ),
    )
    assert dict(complete.derivation)["official_test_evaluated"] == "6"
    assert not any(n.startswith("official test partition") for n in complete.limitations)


def test_slide_is_patient_limitations_survive_binding_and_serialization(tmp_path: Path) -> None:
    """C-D5: the limitation and the slide-level metric unit travel from the dataset document to
    the bound document, which the SPEC-007 label records point at; they cannot be dropped."""
    r = [{k: v for k, v in row.items() if k != "patient_id"} for row in rows()]
    d = load_dataset(write_dataset(tmp_path / "ds", r, patient_identity="slide_is_patient"))
    d = read_dataset_manifest(write_dataset_manifest(tmp_path / "out", d))
    assert SLIDE_IS_PATIENT_LIMITATION in d.limitations
    b = read_bound(write_bound(tmp_path / "out", bind(d, *binding(tmp_path))))
    facts = dict(b.derivation)
    assert (facts["patient_identity"], facts["metric_unit"]) == ("slide_is_patient", "slide")
    assert {SLIDE_IS_PATIENT_LIMITATION, SLIDE_LEVEL_METRICS_LIMITATION} <= set(b.limitations)
    assert all(lbl.source_version == b.bound_id for lbl in b.slide_labels())
    with pytest.raises(DatasetContractError, match="must carry its limitations"):
        replace(b, limitations=tuple(x for x in b.limitations if x != SLIDE_IS_PATIENT_LIMITATION))
    with pytest.raises(DatasetContractError, match="patient identity"):
        replace(b, derivation=tuple((k, v) for k, v in b.derivation if k != "patient_identity"))
    declared = bind(dataset(tmp_path), *binding(tmp_path))
    assert SLIDE_LEVEL_METRICS_LIMITATION not in declared.limitations
