"""Helpers for SPEC-010 tests: SYNTHETIC dataset directories and task bindings on disk.

Nothing here describes a real cohort. Slide, patient and label values are invented; the files the
tables point to are either absent, empty placeholders, or tiny generated CZI files.
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from domain.mil import Partition
from tests.mil_support import Cohort

PROVENANCE = {
    "source": "synthetic generator (tests)",
    "license": "CC0-1.0 (synthetic)",
    "access_terms": "none (synthetic)",
}
RAW = {"class-a": "A", "class-b": "B", "class-c": "C"}  # raw dataset value of each test class


def write_dataset(
    directory: Path,
    rows: Sequence[Mapping[str, str]],
    *,
    label_fields: Mapping[str, Mapping[str, str]] | None = None,
    official: Mapping[str, str] | None = None,
    patient_identity: str = "declared",
    image_id_rule: str = "lowercase@1",
    roots: Sequence[str] = ("wsi",),
    limitations: Sequence[str] = (),
    dataset_id: str = "synthetic-onboarding",
    version: str = "1",
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write `dataset.yaml` and `slides.csv` (columns in first-seen order) and pin the table."""
    directory.mkdir(parents=True, exist_ok=True)
    columns: list[str] = []
    for row in rows:
        columns.extend(k for k in row if k not in columns)
    table = directory / "slides.csv"
    with open(table, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({c: row.get(c, "") for c in columns})
    doc: dict[str, Any] = {
        "schema": "pathology-ai.dataset/1",
        "dataset_id": dataset_id,
        "version": version,
        "display_name": "Synthetic onboarding dataset (tests)",
        "provenance": dict(PROVENANCE),
        "roots": list(roots),
        "slides": "slides.csv",
        "slides_sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
        "label_fields": dict(
            label_fields
            if label_fields is not None
            else {"outcome": {"kind": "categorical", "level": "slide"}}
        ),
        "patient_identity": patient_identity,
        "image_id_rule": image_id_rule,
        "limitations": list(limitations),
    }
    if official is not None:
        doc["official_split"] = {"partitions": dict(official)}
    doc.update(extra or {})
    (directory / "dataset.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), "utf-8")
    return directory


def rows_from_cohort(
    c: Cohort,
    *,
    official: Mapping[str, str] | None = None,
    tissue: tuple[str, ...] = ("breast", "lung"),
) -> list[dict[str, str]]:
    """One row per synthetic slide. `official` maps group ids to an official partition name."""
    rows = []
    for i, s in enumerate(c.slides):
        row = {
            "slide_id": s.slide_id,
            "patient_id": s.group_id,
            "root": "wsi",
            "path": f"images/{s.slide_id}.czi",
            "format": "zeiss-czi",
            "tissue": tissue[i % len(tissue)],
            "label.outcome": RAW[s.label],
        }
        if official is not None:
            row["official_partition"] = official[s.group_id]
        rows.append(row)
    return rows


def official_by_group(c: Cohort, names: Sequence[str]) -> dict[str, str]:
    """Deterministic official partition names cycling over the sorted groups."""
    groups = sorted({s.group_id for s in c.slides})
    return {g: names[i % len(names)] for i, g in enumerate(groups)}


def task_doc(c: Cohort) -> dict[str, Any]:
    t: dict[str, Any] = {
        "id": str(c.task.task_id),
        "version": str(c.task.version),
        "type": c.task.task_type.value,
        "classes": list(c.task.classes),
    }
    if c.task.positive_class is not None:
        t["positive_class"] = c.task.positive_class
    return t


def write_binding(
    path: Path,
    task: Mapping[str, Any],
    split: Mapping[str, Any],
    *,
    mapping: Mapping[Any, str] | None = None,
    label_field: str = "outcome",
    **options: Any,
) -> Path:
    classes = list(task["classes"])
    doc: dict[str, Any] = {
        "schema": "pathology-ai.task-binding/1",
        "task": dict(task),
        "label_field": label_field,
        "mapping": dict(mapping if mapping is not None else {RAW[c]: c for c in classes}),
        "split": dict(split),
        **options,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False), "utf-8")
    return path


HYBRID = {"strategy": "official-test+group-stratified@1", "seed": 7, "validation_fraction": 0.25}
GENERATED = {
    "strategy": "group-stratified@1",
    "seed": 7,
    "fractions": {"train": 0.6, "validation": 0.2, "test": 0.2},
}
EXTERNAL = {"strategy": "external@1"}
TRAIN_TEST = {"tr": Partition.TRAIN.value, "te": Partition.TEST.value}
THREE_WAY = {"tr": "train", "va": "validation", "te": "test"}
