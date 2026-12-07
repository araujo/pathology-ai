"""SPEC-010 Unit 001: the task-agnostic dataset manifest (`pathology-ai.dataset/1`). SYNTHETIC."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from domain.dataset_contract import (
    SLIDE_IS_PATIENT_LIMITATION,
    DatasetManifest,
    ImageIdRule,
    image_id_for,
)
from domain.errors import (
    DatasetContractError,
    DatasetFormatError,
    GroupLeakageError,
    PatientIdentityError,
)
from domain.mil import Partition
from infrastructure.dataset_sources import load_dataset
from tests.dataset_support import THREE_WAY, TRAIN_TEST, write_dataset


def rows(n_patients: int = 4, slides: int = 2, **extra: str) -> list[dict[str, str]]:
    out = []
    for p in range(n_patients):
        for s in range(slides):
            out.append(
                {
                    "slide_id": f"S{p:02d}_{s}",
                    "patient_id": f"P{p:02d}",
                    "root": "wsi",
                    "path": f"p{p}/s{s}.czi",
                    "format": "zeiss-czi",
                    "label.outcome": "A" if p % 2 else "B",
                    **extra,
                }
            )
    return out


def load(tmp_path: Path, r: list[dict[str, str]], **kw: object) -> DatasetManifest:
    return load_dataset(write_dataset(tmp_path / "ds", r, **kw))  # type: ignore[arg-type]


def test_valid_dataset_loads_with_several_slides_per_patient(tmp_path: Path) -> None:
    d = load(tmp_path, rows())
    assert d.ref == "synthetic-onboarding@1" and len(d.slides) == 8
    assert d.patients() == ("P00", "P01", "P02", "P03")
    assert d.slide("S01_1").image_id == "s01_1"
    assert d.slide("S00_0").label("outcome") == "B"
    assert not d.official_split and d.limitations == ()


def test_digest_is_independent_of_row_order_and_location(tmp_path: Path) -> None:
    a = load_dataset(write_dataset(tmp_path / "a", rows()))
    b = load_dataset(write_dataset(tmp_path / "elsewhere" / "b", list(reversed(rows()))))
    assert a.digest == b.digest and a == b
    c = load_dataset(write_dataset(tmp_path / "c", rows(), version="2"))
    assert c.digest != a.digest


def test_missing_patient_id_is_refused_never_inferred(tmp_path: Path) -> None:
    r = rows()
    r[3]["patient_id"] = ""
    with pytest.raises(PatientIdentityError, match="never inferred"):
        load(tmp_path, r)
    no_column = [{k: v for k, v in row.items() if k != "patient_id"} for row in rows()]
    with pytest.raises(DatasetContractError, match="patient_id"):
        load(tmp_path / "x", no_column)


def test_slide_is_patient_is_declared_and_carries_its_limitation(tmp_path: Path) -> None:
    r = [{k: v for k, v in row.items() if k != "patient_id"} for row in rows()]
    d = load(tmp_path, r, patient_identity="slide_is_patient")
    assert all(s.patient_id == s.slide_id for s in d.slides)
    assert d.limitations == (SLIDE_IS_PATIENT_LIMITATION,)
    # The limitation cannot be dropped from, or added to, a manifest by editing it.
    with pytest.raises(PatientIdentityError):
        replace(d, limitations=())
    declared = load(tmp_path / "decl", rows())
    with pytest.raises(PatientIdentityError):
        replace(declared, limitations=(SLIDE_IS_PATIENT_LIMITATION,))
    # A patient id that contradicts slide_is_patient is refused.
    with pytest.raises(PatientIdentityError):
        load(tmp_path / "bad", rows(), patient_identity="slide_is_patient")


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ("../escape.czi", "normalised"),
        ("/abs/file.czi", "relative POSIX"),
        ("a//b.czi", "normalised"),
        ("./a.czi", "normalised"),
        ("a\\b.czi", "relative POSIX"),
    ],
)
def test_paths_cannot_leave_their_root(tmp_path: Path, path: str, message: str) -> None:
    r = rows(1, 1)
    r[0]["path"] = path
    with pytest.raises(DatasetContractError, match=message):
        load(tmp_path, r)


def test_undeclared_root_and_unknown_format_are_refused(tmp_path: Path) -> None:
    r = rows(1, 1)
    r[0]["root"] = "other"
    with pytest.raises(DatasetContractError, match="undeclared root"):
        load(tmp_path / "a", r)
    r = rows(1, 1)
    r[0]["format"] = "jpeg"
    with pytest.raises(DatasetFormatError, match="unknown image format"):
        load(tmp_path / "b", r)


def test_image_id_rule_lowercase_collisions_and_colons(tmp_path: Path) -> None:
    assert image_id_for("TCGA-AB-1234-01Z-00-DX1", ImageIdRule.LOWERCASE_V1) == (
        "tcga-ab-1234-01z-00-dx1"
    )
    with pytest.raises(DatasetContractError, match="':'"):
        image_id_for("site:slide1", ImageIdRule.LOWERCASE_V1)
    r = rows(2, 1)
    r[1]["slide_id"] = r[0]["slide_id"].lower()
    with pytest.raises(DatasetContractError, match="duplicate image id"):
        load(tmp_path, r)


def test_namespaced_image_ids(tmp_path: Path) -> None:
    """C-D2: `namespaced@1` keeps the slide id, yields a valid ImageId, separates datasets and
    case-sensitive ids, and ignores paths, labels and the dataset version."""
    # The encoding is pinned: changing it needs a new rule name.
    assert image_id_for("TCGA-AB-1234-01Z-00-DX1", ImageIdRule.NAMESPACED_V1, "tcga-brca") == (
        "tcga-ab-1234-01z-00-dx1-4fe8d69c0952703ecbffee6e580ac720"
    )
    assert image_id_for("site:Slide1", ImageIdRule.NAMESPACED_V1, "tcga-brca") == (
        "site-slide1-b7f4ca71a40baab22209716798ab1780"
    )
    assert len(image_id_for("A" * 128, ImageIdRule.NAMESPACED_V1, "x")) == 128
    with pytest.raises(DatasetContractError, match="needs the dataset id"):
        image_id_for("S1", ImageIdRule.NAMESPACED_V1)
    r = rows(2, 1)
    r.append(dict(r[0], slide_id=r[0]["slide_id"].lower(), path="p0/lower.czi"))  # case differs
    r.append(dict(r[1], slide_id="site:S01_0", path="p1/colon.czi"))
    kw = {"image_id_rule": "namespaced@1"}
    d = load(tmp_path / "a", r, **kw)
    ids = {s.slide_id: s.image_id for s in d.slides}
    assert set(ids) == {row["slide_id"] for row in r}  # slide ids kept exactly
    assert len(set(ids.values())) == len(r)  # "S00_0" and "s00_0" are distinct images
    assert all(
        i == image_id_for(s, ImageIdRule.NAMESPACED_V1, "synthetic-onboarding")
        for s, i in ids.items()
    )
    moved = [
        dict(row, path=f"elsewhere/{n}.czi", **{"label.outcome": "C"}) for n, row in enumerate(r)
    ]
    assert {s.slide_id: s.image_id for s in load(tmp_path / "b", moved, **kw).slides} == ids
    assert {s.slide_id: s.image_id for s in load(tmp_path / "c", r, version="2", **kw).slides} == (
        ids
    )
    other = load(tmp_path / "d", r, dataset_id="another-dataset", **kw)
    assert not {s.image_id for s in other.slides} & set(ids.values())
    # A forged or colliding image id is refused, whatever its origin.
    first, second = d.slides[0], d.slides[1]
    with pytest.raises(DatasetContractError, match="duplicate image id"):
        replace(d, slides=(first, replace(second, image_id=first.image_id), *d.slides[2:]))
    with pytest.raises(DatasetContractError, match="namespaced@1"):
        replace(d, slides=(replace(first, image_id="forged"), *d.slides[1:]))


def test_image_id_column_rule(tmp_path: Path) -> None:
    r = [
        dict(row, slide_id=f"site:{row['slide_id']}", image_id=f"img-{i}")
        for i, row in enumerate(rows(2, 1))
    ]
    d = load(tmp_path / "ok", r, image_id_rule="column")
    assert [s.image_id for s in d.slides] == ["img-0", "img-1"]
    with pytest.raises(DatasetContractError, match="image_id column"):
        load(tmp_path / "missing", rows(2, 1), image_id_rule="column")


def test_duplicate_slides_and_files_are_refused(tmp_path: Path) -> None:
    r = rows(2, 1)
    r.append(dict(r[0]))
    with pytest.raises(DatasetContractError, match="duplicate"):
        load(tmp_path / "a", r)
    r = rows(2, 1)
    r[1]["path"] = r[0]["path"]
    with pytest.raises(DatasetContractError, match="duplicate slide file"):
        load(tmp_path / "b", r)


def test_label_columns_must_match_declared_fields(tmp_path: Path) -> None:
    r = [dict(row, **{"label.grade": "3"}) for row in rows()]
    with pytest.raises(DatasetContractError, match="unknown column"):
        load(tmp_path / "a", r)
    fields = {
        "outcome": {"kind": "categorical", "level": "slide"},
        "grade": {"kind": "categorical", "level": "slide"},
    }
    with pytest.raises(DatasetContractError, match="missing column"):
        load(tmp_path / "b", rows(), label_fields=fields)
    d = load(tmp_path / "c", r, label_fields=fields)
    assert [f.name for f in d.label_fields] == ["grade", "outcome"]
    with pytest.raises(DatasetContractError, match="kind"):
        load(
            tmp_path / "d", rows(), label_fields={"outcome": {"kind": "ordinal", "level": "slide"}}
        )


def test_empty_label_cell_is_a_missing_label_not_a_class(tmp_path: Path) -> None:
    r = rows()
    r[0]["label.outcome"] = "   "
    d = load(tmp_path, r)
    assert d.slide("S00_0").label("outcome") is None


def test_patient_level_field_has_one_value_per_patient(tmp_path: Path) -> None:
    fields = {"stage": {"kind": "categorical", "level": "patient"}}
    r = [
        {k: v for k, v in row.items() if k != "label.outcome"} | {"label.stage": "pN1"}
        for row in rows()
    ]
    assert load(tmp_path / "ok", r, label_fields=fields).field("stage").level.value == "patient"
    r[1]["label.stage"] = "pN2"  # second slide of patient P00 disagrees
    with pytest.raises(PatientIdentityError, match="disagree"):
        load(tmp_path / "bad", r, label_fields=fields)


def test_official_split_is_mapped_and_complete(tmp_path: Path) -> None:
    r = [
        dict(row, official_partition="tr" if row["patient_id"] < "P02" else "te") for row in rows()
    ]
    d = load(tmp_path / "ok", r, official=TRAIN_TEST)
    assert d.official_split
    assert {p for _, p in d.official_assignment()} == {Partition.TRAIN, Partition.TEST}
    r[0]["official_partition"] = ""
    with pytest.raises(DatasetContractError, match="official_partition"):
        load(tmp_path / "empty", r, official=TRAIN_TEST)
    r[0]["official_partition"] = "holdout"
    with pytest.raises(DatasetContractError, match="official_partition"):
        load(tmp_path / "unknown", r, official=TRAIN_TEST)
    with pytest.raises(DatasetContractError, match="official_partition column"):
        load(tmp_path / "nocol", rows(), official=THREE_WAY)


def test_patient_spanning_official_partitions_is_refused_not_repaired(tmp_path: Path) -> None:
    r = [dict(row, official_partition="tr") for row in rows()]
    r[1]["official_partition"] = "te"  # P00's second slide in the official test set
    with pytest.raises(GroupLeakageError, match="never repaired"):
        load(tmp_path, r, official=TRAIN_TEST)


def test_provenance_licence_and_access_terms_are_mandatory(tmp_path: Path) -> None:
    write_dataset(tmp_path / "ds", rows())
    doc = yaml.safe_load((tmp_path / "ds" / "dataset.yaml").read_text())
    del doc["provenance"]["license"]
    (tmp_path / "ds" / "dataset.yaml").write_text(yaml.safe_dump(doc))
    with pytest.raises(DatasetContractError, match="license"):
        load_dataset(tmp_path / "ds")


def test_tokens_in_metadata_and_annotations(tmp_path: Path) -> None:
    with pytest.raises(DatasetContractError, match="tissue"):
        load(tmp_path / "a", rows(1, 1, tissue="lung tissue"))
    sha = "a" * 64
    ann = {
        "annotation.root": "wsi",
        "annotation.path": "ann/x.xml",
        "annotation.sha256": sha,
        "annotation.format": "asap-xml",
    }
    d = load(tmp_path / "b", rows(1, 1, **ann))
    assert d.slides[0].annotations[0].path == "ann/x.xml"
    partial = {k: v for k, v in ann.items() if k != "annotation.format"}
    with pytest.raises(DatasetContractError, match="annotation columns"):
        load(tmp_path / "c", rows(1, 1, **partial))
