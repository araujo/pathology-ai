"""Dataset descriptors, task bindings and onboarding documents on disk (SPEC-010 Unit 001).

A dataset is a directory holding `dataset.yaml` (`pathology-ai.dataset/1`) and the slide table it
names. The table is pinned by SHA-256 in the descriptor and verified before any row is parsed.
Unknown keys and unknown columns are errors, so a misspelt option never falls back to a default.

Slide table (CSV, UTF-8, header required):

    slide_id,root,path,format            required
    patient_id                           required unless patient_identity is slide_is_patient
    image_id                             required exactly when image_id_rule is column
    sha256,tissue,specimen,site          optional
    official_partition                   required exactly when an official split is declared
    label.<field>                        one column per declared label field, no other
    annotation.root,annotation.path,annotation.sha256,annotation.format
                                         optional, all four together (one annotation per slide)

Cells are stripped of surrounding whitespace; an empty cell is an absent value (for a label: a
missing label, never a class). Raw label values are kept exactly otherwise.

Task binding (`pathology-ai.task-binding/1`, YAML): the task, the label field, the raw -> class
mapping (raw values must be quoted strings), exclusions, the missing-label and inheritance
policies, filters and the split request.

Outputs are write-once: `dataset-manifest.json` and `bound-dataset.json` are `{"body",
"digest"}` documents; tables are refused if a different table already exists at the path.
"""

from __future__ import annotations

import csv
import hashlib
import io
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from domain.dataset_contract import (
    DATASET_SCHEMA,
    AnnotationRef,
    DatasetManifest,
    DatasetSlide,
    ImageIdRule,
    LabelField,
    LabelLevel,
    PatientIdentity,
    build_dataset,
    image_id_for,
)
from domain.errors import (
    DatasetContractError,
    DatasetFormatError,
    ExperimentConflictError,
    InvalidIdentifierError,
    InvalidLabelError,
    PatientIdentityError,
    SplitError,
    UnsupportedTaskError,
)
from domain.ids import DatasetId, TaskId, Version
from domain.mil import MILTask, Partition, SplitFractions
from domain.task import TaskType
from domain.task_binding import (
    BoundDataset,
    Inheritance,
    MissingLabelPolicy,
    SplitRequest,
    TaskBinding,
)
from infrastructure.durable import publish_new, storage_io
from infrastructure.format_support import FORMAT_SUPPORT
from infrastructure.mil_artifacts import read_document, write_once

DESCRIPTOR_FILE = "dataset.yaml"
BINDING_SCHEMA = "pathology-ai.task-binding/1"
MANIFEST_FILE = "dataset-manifest.json"
BOUND_FILE = "bound-dataset.json"
REQUIRED_COLUMNS = ("format", "path", "root", "slide_id")
OPTIONAL_COLUMNS = (
    "image_id",
    "official_partition",
    "patient_id",
    "sha256",
    "site",
    "specimen",
    "tissue",
)
ANNOTATION_COLUMNS = (
    "annotation.format",
    "annotation.path",
    "annotation.root",
    "annotation.sha256",
)
LABEL_PREFIX = "label."


def _keys(
    doc: Any, where: str, required: set[str], optional: set[str] | None = None
) -> dict[str, Any]:
    if not isinstance(doc, Mapping):
        raise DatasetContractError(f"{where} must be a mapping")
    keys = set(doc)
    missing = sorted(required - keys)
    unknown = sorted(str(k) for k in keys - required - (optional or set()))
    if missing or unknown:
        raise DatasetContractError(
            f"{where}: "
            + "; ".join(
                part
                for part in (
                    f"missing key(s) {missing}" if missing else "",
                    f"unknown key(s) {unknown}" if unknown else "",
                )
                if part
            )
        )
    return dict(doc)


def _str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DatasetContractError(f"{where} must be a non-empty string")
    return value.strip()


def _strs(value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise DatasetContractError(f"{where} must be a list of strings")
    return tuple(_str(v, f"{where}[{i}]") for i, v in enumerate(value))


def _yaml(path: Path) -> Any:
    try:
        return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise DatasetContractError(f"{Path(path).name} cannot be read: {exc}") from None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --------------------------------------------------------------------------- dataset


def _cell(row: Mapping[str, str | None], key: str) -> str | None:
    value = (row.get(key) or "").strip()
    return value or None


def _table(data: bytes, name: str) -> tuple[tuple[str, ...], list[dict[str, str | None]]]:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetContractError(f"{name} is not UTF-8: {exc}") from None
    reader = csv.DictReader(io.StringIO(text, newline=""))
    header = tuple(h.strip() for h in (reader.fieldnames or ()))
    if not header:
        raise DatasetContractError(f"{name} has no header")
    dupes = sorted(h for h, n in Counter(header).items() if n > 1)
    if dupes:
        raise DatasetContractError(f"{name}: duplicate column(s) {dupes}")
    reader.fieldnames = list(header)
    rows = []
    for n, row in enumerate(reader, start=2):
        if None in row:
            raise DatasetContractError(f"{name} line {n} has more cells than the header")
        rows.append(row)
    return header, rows


def load_dataset(directory: Path) -> DatasetManifest:
    """Read `dataset.yaml` and its pinned slide table into a validated `DatasetManifest`."""
    directory = Path(directory)
    d = _keys(
        _yaml(directory / DESCRIPTOR_FILE),
        DESCRIPTOR_FILE,
        {
            "schema",
            "dataset_id",
            "version",
            "display_name",
            "provenance",
            "roots",
            "slides",
            "slides_sha256",
            "label_fields",
            "patient_identity",
            "image_id_rule",
        },
        {"official_split", "limitations", "description"},
    )
    if d["schema"] != DATASET_SCHEMA:
        raise DatasetContractError(f"{DESCRIPTOR_FILE}: schema must be {DATASET_SCHEMA}")
    try:
        dataset_id = DatasetId(_str(d["dataset_id"], "dataset_id"))
        version = Version(str(d["version"]))
    except InvalidIdentifierError as exc:
        raise DatasetContractError(f"{DESCRIPTOR_FILE}: {exc}") from None
    provenance = d["provenance"]
    if not isinstance(provenance, Mapping):
        raise DatasetContractError("provenance must be a mapping")
    prov = tuple((str(k), _str(str(v), f"provenance.{k}")) for k, v in provenance.items())
    roots = _strs(d["roots"], "roots")
    fields_doc = d["label_fields"] or {}
    if not isinstance(fields_doc, Mapping):
        raise DatasetContractError("label_fields must be a mapping of field name to definition")
    fields = []
    for name, spec in fields_doc.items():
        f = _keys(spec, f"label_fields.{name}", {"kind", "level"}, {"description"})
        try:
            level = LabelLevel(f["level"])
        except ValueError:
            raise DatasetContractError(
                f"label_fields.{name}.level must be one of {[x.value for x in LabelLevel]}"
            ) from None
        fields.append(LabelField(str(name), level, str(f["kind"]), str(f.get("description", ""))))
    try:
        identity = PatientIdentity(d["patient_identity"])
        rule = ImageIdRule(d["image_id_rule"])
    except ValueError as exc:
        raise DatasetContractError(f"{DESCRIPTOR_FILE}: {exc}") from None
    official: dict[str, Partition] = {}
    if d.get("official_split") is not None:
        o = _keys(d["official_split"], "official_split", {"partitions"})
        if not isinstance(o["partitions"], Mapping) or not o["partitions"]:
            raise DatasetContractError("official_split.partitions must be a non-empty mapping")
        for source_name, canonical in o["partitions"].items():
            try:
                official[str(source_name)] = Partition(canonical)
            except ValueError:
                raise DatasetContractError(
                    f"official_split.partitions.{source_name}: {canonical!r} is not one of "
                    f"{[p.value for p in Partition]}"
                ) from None
    limitations = _strs(d.get("limitations") or [], "limitations")

    table_name = _str(d["slides"], "slides")
    if "/" in table_name or "\\" in table_name:
        raise DatasetContractError("slides must name a file next to dataset.yaml")
    try:
        data = (directory / table_name).read_bytes()
    except OSError as exc:
        raise DatasetContractError(f"{table_name} cannot be read: {exc}") from None
    pin = _str(d["slides_sha256"], "slides_sha256")
    if sha256_bytes(data) != pin:
        raise DatasetContractError(
            f"{table_name} SHA-256 {sha256_bytes(data)} differs from the pinned {pin}; the table "
            "changed since the descriptor was written"
        )
    header, rows = _table(data, table_name)
    label_columns = {LABEL_PREFIX + f.name: f.name for f in fields}
    known = set(REQUIRED_COLUMNS) | set(OPTIONAL_COLUMNS) | set(ANNOTATION_COLUMNS)
    unknown = sorted(set(header) - known - set(label_columns))
    missing = sorted((set(REQUIRED_COLUMNS) | set(label_columns)) - set(header))
    if identity is PatientIdentity.DECLARED and "patient_id" not in header:
        missing.append("patient_id")
    if (rule is ImageIdRule.COLUMN) != ("image_id" in header):
        raise DatasetContractError(
            f"{table_name}: the image_id column is required exactly when image_id_rule is column"
        )
    if bool(official) != ("official_partition" in header):
        raise DatasetContractError(
            f"{table_name}: the official_partition column is required exactly when "
            "official_split is declared"
        )
    annotations = set(ANNOTATION_COLUMNS) & set(header)
    if annotations and annotations != set(ANNOTATION_COLUMNS):
        raise DatasetContractError(
            f"{table_name}: annotation columns come together: {list(ANNOTATION_COLUMNS)}"
        )
    if unknown or missing:
        raise DatasetContractError(
            f"{table_name}: unknown column(s) {unknown}, missing column(s) {sorted(missing)}"
        )
    slides = []
    for n, row in enumerate(rows, start=2):
        where = f"{table_name} line {n}"
        slide_id = _cell(row, "slide_id")
        if slide_id is None:
            raise DatasetContractError(f"{where}: slide_id is empty")
        patient = _cell(row, "patient_id")
        if identity is PatientIdentity.DECLARED and patient is None:
            raise PatientIdentityError(
                f"{where}: slide {slide_id} has no patient_id; patient identity is never inferred "
                "(declare patient_identity: slide_is_patient only if no patient id exists)"
            )
        if identity is PatientIdentity.SLIDE_IS_PATIENT:
            if patient is not None and patient != slide_id:
                raise PatientIdentityError(
                    f"{where}: slide_is_patient is declared but slide {slide_id} names patient "
                    f"{patient}"
                )
            patient = slide_id
        assert patient is not None
        image_id = (
            _cell(row, "image_id")
            if rule is ImageIdRule.COLUMN
            else image_id_for(slide_id, rule, dataset_id.value)
        )
        if image_id is None:
            raise DatasetContractError(f"{where}: image_id is empty")
        partition = None
        if official:
            text = _cell(row, "official_partition")
            if text not in official:
                raise DatasetContractError(
                    f"{where}: official_partition {text!r} is not one of {sorted(official)}"
                )
            partition = official[text]
        refs: tuple[AnnotationRef, ...] = ()
        if annotations and any(_cell(row, c) for c in ANNOTATION_COLUMNS):
            values = [_cell(row, c) for c in ANNOTATION_COLUMNS]
            if any(v is None for v in values):
                raise DatasetContractError(f"{where}: annotation cells are all given or all empty")
            fmt, apath, aroot, asha = (str(v) for v in values)
            refs = (AnnotationRef(aroot, apath, asha, fmt),)
        slides.append(
            DatasetSlide(
                slide_id=slide_id,
                image_id=image_id,
                patient_id=patient,
                root=_cell(row, "root") or "",
                path=_cell(row, "path") or "",
                format=_cell(row, "format") or "",
                sha256=_cell(row, "sha256"),
                tissue=_cell(row, "tissue"),
                specimen=_cell(row, "specimen"),
                site=_cell(row, "site"),
                labels=tuple(
                    sorted((name, _cell(row, col)) for col, name in label_columns.items())
                ),
                official_partition=partition,
                annotations=refs,
            )
        )
    for s in slides:
        if s.format not in FORMAT_SUPPORT:
            raise DatasetFormatError(
                f"slide {s.slide_id}: unknown image format {s.format!r} (known: "
                f"{', '.join(sorted(FORMAT_SUPPORT))})"
            )
    return build_dataset(
        dataset_id=dataset_id,
        version=version,
        display_name=_str(d["display_name"], "display_name"),
        provenance=prov,
        roots=roots,
        label_fields=fields,
        official_split=bool(official),
        patient_identity=identity,
        image_id_rule=rule,
        slides=slides,
        limitations=limitations,
    )


# --------------------------------------------------------------------------- binding


def _task(doc: Any) -> MILTask:
    t = _keys(doc, "task", {"id", "version", "type", "classes"}, {"positive_class"})
    supported = (TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION)
    if t["type"] not in [s.value for s in supported]:
        raise UnsupportedTaskError(
            f"task type {t['type']!r} is not supported in SPEC-010 R1 (binary_classification and "
            "multiclass_classification only); it is never substituted by another task type"
        )
    task_type = TaskType(t["type"])
    try:
        return MILTask(
            TaskId(_str(t["id"], "task.id")),
            Version(str(t["version"])),
            task_type,
            _strs(t["classes"], "task.classes"),
            t.get("positive_class"),
        )
    except (InvalidIdentifierError, InvalidLabelError) as exc:
        raise DatasetContractError(f"task: {exc}") from None


def _split(doc: Any) -> SplitRequest:
    s = _keys(
        doc,
        "split",
        {"strategy"},
        {"seed", "fractions", "validation_fraction", "ignore_official"},
    )
    fractions = None
    if s.get("fractions") is not None:
        f = _keys(s["fractions"], "split.fractions", {"train", "validation", "test"})
        fractions = SplitFractions(float(f["train"]), float(f["validation"]), float(f["test"]))
    seed = s.get("seed")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise SplitError("split.seed must be an integer")
    vf = s.get("validation_fraction")
    if vf is not None and (isinstance(vf, bool) or not isinstance(vf, int | float)):
        raise SplitError("split.validation_fraction must be a number")
    return SplitRequest(
        strategy=_str(s["strategy"], "split.strategy"),
        seed=seed,
        fractions=fractions,
        validation_fraction=None if vf is None else float(vf),
        ignore_official=s.get("ignore_official"),
    )


def _raw_values(value: Any, where: str) -> list[str]:
    if not isinstance(value, list) or any(not isinstance(v, str) for v in value):
        raise DatasetContractError(f"{where} must be a list of quoted strings")
    return [v.strip() for v in value]


def load_binding(path: Path) -> tuple[TaskBinding, SplitRequest]:
    return parse_binding(_yaml(path), Path(path).name)


def parse_binding(doc: Any, where: str) -> tuple[TaskBinding, SplitRequest]:
    """A `task-binding/1` document already read from YAML (a file, or the `task` and `split`
    sections of a research project, SPEC-010 Unit 002)."""
    d = _keys(
        doc,
        where,
        {"schema", "task", "label_field", "mapping", "split"},
        {"exclude_values", "missing_label", "patient_label_inheritance", "filters"},
    )
    if d["schema"] != BINDING_SCHEMA:
        raise DatasetContractError(f"{where}: schema must be {BINDING_SCHEMA}")
    mapping = d["mapping"]
    if not isinstance(mapping, Mapping):
        raise DatasetContractError("mapping must be a mapping of raw value to class")
    pairs = []
    for raw, cls in mapping.items():
        if not isinstance(raw, str) or not isinstance(cls, str):
            raise DatasetContractError(
                f"mapping entry {raw!r}: {cls!r}: raw values and classes must be quoted strings "
                "(YAML would otherwise turn 0, 1, yes or no into numbers or booleans)"
            )
        pairs.append((raw.strip(), cls.strip()))
    filters_doc = d.get("filters") or {}
    if not isinstance(filters_doc, Mapping):
        raise DatasetContractError("filters must be a mapping of field to allowed values")
    filters = tuple(
        sorted(
            (str(k), tuple(sorted(set(_raw_values(v, f"filters.{k}")))))
            for k, v in filters_doc.items()
        )
    )
    try:
        missing = MissingLabelPolicy(d.get("missing_label", "refuse"))
        inheritance = Inheritance(d.get("patient_label_inheritance", "forbid"))
    except ValueError as exc:
        raise DatasetContractError(str(exc)) from None
    binding = TaskBinding(
        task=_task(d["task"]),
        label_field=_str(d["label_field"], "label_field"),
        mapping=tuple(sorted(pairs)),
        exclude_values=tuple(
            sorted(set(_raw_values(d.get("exclude_values") or [], "exclude_values")))
        ),
        missing_label=missing,
        inheritance=inheritance,
        filters=filters,
    )
    return binding, _split(d["split"])


# --------------------------------------------------------------------------- documents


def write_dataset_manifest(directory: Path, manifest: DatasetManifest) -> Path:
    path = Path(directory) / MANIFEST_FILE
    write_once(path, manifest)
    return path


def read_dataset_manifest(path: Path) -> DatasetManifest:
    return read_document(DatasetManifest, path, DatasetContractError)


def write_bound(directory: Path, bound: BoundDataset) -> Path:
    path = Path(directory) / BOUND_FILE
    write_once(path, bound)
    return path


def read_bound(path: Path) -> BoundDataset:
    return read_document(BoundDataset, path, DatasetContractError)


def table_bytes(columns: Sequence[str], rows: Sequence[Mapping[str, str]]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(columns), lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({c: row.get(c, "") for c in columns})
    return buf.getvalue().encode("utf-8")


def write_table_once(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, str]]) -> str:
    """Write a CSV table, or accept an identical one; never replace a different table."""
    path = Path(path)
    data = table_bytes(columns, rows)
    with storage_io("write", path):
        path.parent.mkdir(parents=True, exist_ok=True)
        created = not path.exists() and publish_new(path, data)
    if not created and path.read_bytes() != data:
        raise ExperimentConflictError(f"{path.name} already holds another table; never replaced")
    return sha256_bytes(data)


def load_store_map(path: Path) -> dict[str, str]:
    """`image_id,store_id` rows: the finalized store holding each image's embedding bag."""
    _, rows = _table(Path(path).read_bytes(), Path(path).name)
    out: dict[str, str] = {}
    for n, row in enumerate(rows, start=2):
        image_id, store_id = _cell(row, "image_id"), _cell(row, "store_id")
        if image_id is None or store_id is None or image_id in out:
            raise DatasetContractError(
                f"{Path(path).name} line {n}: image_id and store_id are required, image ids unique"
            )
        out[image_id] = store_id
    return out
