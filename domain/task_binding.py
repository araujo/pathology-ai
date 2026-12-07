"""Binding a task-agnostic dataset to one classification task (SPEC-010, ADR-010A D3-D5).

The binding is the only place where a raw label value becomes a class. It declares:

* the label field it reads and a complete raw-value -> class mapping. A raw value that is
  neither mapped nor explicitly excluded refuses the binding (`LABEL_MAPPING`), listing every
  such value. Every task class must be the image of at least one raw value;
* what a missing label means: `refuse` (default) or `exclude` (recorded with a reason). An
  empty value is never a class and never imputed;
* a slide without a class in this task (missing label under `exclude`, or an explicitly excluded
  raw value) is recorded with status `unlabeled` (SPEC-007: no class, inference only) and its
  reason. SPEC-007 `excluded` means a *labelled* slide withheld from supervised use, which a
  binding never produces;
* whether a patient-level label may be applied to each of a patient's slides. Without
  `declared` inheritance this is allowed only when every patient in scope has one slide;
* explicit metadata filters (tissue, specimen, site). A filtered-out slide is absent, not
  excluded; a slide without the filtered value never matches.

Splits (`SplitRequest`):

* `external@1`: the dataset's official train/validation/test assignment, unchanged;
* `group-stratified@1`: generated later by SPEC-007 `generate_split` over the MIL dataset. A
  dataset with an official split is refused unless the request says, in words, why the official
  split is ignored;
* `official-test+group-stratified@1`: the official test partition unchanged; validation drawn by
  patient from the official training partition, stratified like `generate_split` and ranked
  with the same seeded SHA-256 (`domain.mil.rank`).

The resulting `BoundDataset` (`pathology-ai.bound-dataset/1`) records every in-scope slide with
its status, class, patient and (for imported or hybrid splits) partition, plus the derivation of
the split. Its assignment enters SPEC-007 through `import_split` (`external@1`), so `mil-split/1`
and every existing digest stay unchanged.

The derivation also records the metric unit (`slide`) and the dataset's patient identity mode, and,
for splits that use the official assignment, what became of every official test slide (evaluated,
missing label, excluded value, filtered out) with the digest of the full official membership. A
`slide_is_patient` binding must carry the dataset's limitation and the slide-level-metrics
limitation. SPEC-007 label records point at this document (`source_version` = `bound_id`), so the
facts stay bound to the MIL dataset without changing any SPEC-007 schema.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum

from domain.dataset_contract import (
    METADATA_FIELDS,
    SLIDE_IS_PATIENT_LIMITATION,
    DatasetManifest,
    DatasetSlide,
    LabelLevel,
    PatientIdentity,
)
from domain.errors import (
    DatasetContractError,
    GroupLeakageError,
    LabelMappingError,
    PatientLabelInheritanceError,
    SplitError,
)
from domain.hashing import digest, short_digest
from domain.mil import (
    EXTERNAL_STRATEGY,
    GENERATED_STRATEGY,
    LabelStatus,
    MILTask,
    Partition,
    SlideLabel,
    SplitFractions,
    rank,
)

BOUND_DATASET_SCHEMA = "pathology-ai.bound-dataset/1"
OFFICIAL_TEST_HYBRID = "official-test+group-stratified@1"
SPLIT_STRATEGIES = (EXTERNAL_STRATEGY, GENERATED_STRATEGY, OFFICIAL_TEST_HYBRID)
MISSING_LABEL_REASON = "missing_label"
EXCLUDED_VALUE_REASON = "excluded_value"
# SPEC-007 evaluates one prediction per slide; no patient-level metric exists in R1 (D-9).
METRIC_UNIT = "slide"
SLIDE_LEVEL_METRICS_LIMITATION = (
    "metrics computed from this binding are slide-level; with slide_is_patient they make no claim "
    "of patient-level independence between partitions"
)


class MissingLabelPolicy(StrEnum):
    REFUSE = "refuse"
    EXCLUDE = "exclude"


class Inheritance(StrEnum):
    FORBID = "forbid"
    DECLARED = "declared"


def _raw(what: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise LabelMappingError(f"{what} must be a non-empty string, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class TaskBinding:
    task: MILTask
    label_field: str
    mapping: tuple[tuple[str, str], ...]  # raw value -> class, sorted by raw value
    exclude_values: tuple[str, ...] = ()
    missing_label: MissingLabelPolicy = MissingLabelPolicy.REFUSE
    inheritance: Inheritance = Inheritance.FORBID
    filters: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def __post_init__(self) -> None:
        raws = [r for r, _ in self.mapping]
        if not raws:
            raise LabelMappingError("the mapping is empty")
        if raws != sorted(set(raws)):
            raise LabelMappingError("mapping raw values must be sorted and unique")
        for raw, cls in self.mapping:
            _raw("raw label value", raw)
            if cls not in self.task.classes:
                raise LabelMappingError(
                    f"raw value {raw!r} maps to {cls!r}, which is not a class of task "
                    f"{self.task.task_id} ({list(self.task.classes)})"
                )
        unused = [c for c in self.task.classes if c not in {cls for _, cls in self.mapping}]
        if unused:
            raise LabelMappingError(
                f"no raw value maps to class(es) {unused}; every task class needs a source value"
            )
        if list(self.exclude_values) != sorted(set(self.exclude_values)):
            raise LabelMappingError("excluded values must be sorted and unique")
        for raw in self.exclude_values:
            _raw("excluded value", raw)
        both = sorted(set(raws) & set(self.exclude_values))
        if both:
            raise LabelMappingError(f"value(s) both mapped and excluded: {both}")
        keys = [k for k, _ in self.filters]
        if keys != sorted(set(keys)):
            raise DatasetContractError("filter fields must be sorted and unique")
        for key, allowed in self.filters:
            if key not in METADATA_FIELDS:
                raise DatasetContractError(
                    f"unknown filter field {key!r} (known: {', '.join(METADATA_FIELDS)})"
                )
            if not allowed or list(allowed) != sorted(set(allowed)):
                raise DatasetContractError(
                    f"filter {key}: allowed values must be non-empty, sorted and unique"
                )

    def classify(self, raw: str) -> str | None:
        for r, cls in self.mapping:
            if r == raw:
                return cls
        return None


@dataclass(frozen=True, slots=True)
class SplitRequest:
    strategy: str
    seed: int | None = None
    fractions: SplitFractions | None = None
    validation_fraction: float | None = None
    ignore_official: str | None = None

    def __post_init__(self) -> None:
        if self.strategy not in SPLIT_STRATEGIES:
            raise SplitError(
                f"unknown split strategy {self.strategy!r} (known: {', '.join(SPLIT_STRATEGIES)})"
            )
        seeded = self.strategy != EXTERNAL_STRATEGY
        if seeded != (self.seed is not None):
            raise SplitError(f"{self.strategy}: a seed is required exactly for generated splits")
        if (self.strategy == GENERATED_STRATEGY) != (self.fractions is not None):
            raise SplitError("fractions are given exactly for group-stratified@1")
        if (self.strategy == OFFICIAL_TEST_HYBRID) != (self.validation_fraction is not None):
            raise SplitError(f"validation_fraction is given exactly for {OFFICIAL_TEST_HYBRID}")
        if self.validation_fraction is not None:
            v = self.validation_fraction
            if isinstance(v, bool) or not (math.isfinite(v) and 0.0 < v < 1.0):
                raise SplitError("validation_fraction must lie strictly between 0 and 1")
        if self.ignore_official is not None:
            if self.strategy != GENERATED_STRATEGY:
                raise SplitError("only group-stratified@1 can ignore an official split")
            if not self.ignore_official.strip():
                raise SplitError("ignoring an official split needs a written justification")


@dataclass(frozen=True, slots=True)
class BoundRecord:
    slide_id: str
    image_id: str
    patient_id: str
    status: LabelStatus
    label: str | None
    raw_value: str | None
    reason: str | None
    site: str | None
    partition: Partition | None


@dataclass(frozen=True, slots=True)
class BoundDataset:
    """One dataset bound to one task and split request (`pathology-ai.bound-dataset/1`)."""

    dataset_ref: str
    dataset_digest: str
    binding: TaskBinding
    split: SplitRequest
    records: tuple[BoundRecord, ...]
    derivation: tuple[tuple[str, str], ...]
    limitations: tuple[str, ...] = ()
    schema_version: str = BOUND_DATASET_SCHEMA

    def __post_init__(self) -> None:
        if self.schema_version != BOUND_DATASET_SCHEMA:
            raise DatasetContractError(f"unsupported bound-dataset schema {self.schema_version!r}")
        ids = [r.slide_id for r in self.records]
        if ids != sorted(set(ids)):
            raise DatasetContractError("bound records must be sorted by slide id and unique")
        assigned = self.split.strategy != GENERATED_STRATEGY
        eligible = [r for r in self.records if r.status is LabelStatus.ELIGIBLE]
        if not eligible:
            raise DatasetContractError("the binding leaves no eligible slide")
        for r in self.records:
            if r.status is LabelStatus.ELIGIBLE:
                if r.label not in self.binding.task.classes or r.reason is not None:
                    raise DatasetContractError(f"eligible slide {r.slide_id} is inconsistent")
                if assigned != (r.partition is not None):
                    raise SplitError(
                        f"slide {r.slide_id}: a partition is recorded exactly for imported and "
                        "hybrid splits"
                    )
            elif r.status is LabelStatus.UNLABELED:
                if r.label is not None or not r.reason or r.partition is not None:
                    raise DatasetContractError(f"unlabeled slide {r.slide_id} is inconsistent")
            else:
                raise DatasetContractError(f"slide {r.slide_id}: unsupported status {r.status}")
        _check_disjoint(eligible)
        if assigned:
            members = {r.partition for r in eligible}
            for p in (Partition.TRAIN, Partition.VALIDATION):
                if p not in members:
                    raise SplitError(f"the {p.value} partition has no eligible slide")
        keys = [k for k, _ in self.derivation]
        if keys != sorted(set(keys)):
            raise DatasetContractError("derivation keys must be sorted and unique")
        facts = dict(self.derivation)
        if facts.get("metric_unit") != METRIC_UNIT:
            raise DatasetContractError(f"the derivation must record metric_unit {METRIC_UNIT}")
        try:
            identity = PatientIdentity(facts.get("patient_identity", ""))
        except ValueError:
            raise DatasetContractError("the derivation must record the patient identity") from None
        if identity is PatientIdentity.SLIDE_IS_PATIENT:
            absent = [
                text
                for text in (SLIDE_IS_PATIENT_LIMITATION, SLIDE_LEVEL_METRICS_LIMITATION)
                if text not in self.limitations
            ]
            if absent:
                raise DatasetContractError(
                    "a slide_is_patient binding must carry its limitations: " + "; ".join(absent)
                )

    @property
    def digest(self) -> str:
        return digest(self)

    @property
    def bound_id(self) -> str:
        return short_digest(self, "bound")

    def eligible(self) -> tuple[BoundRecord, ...]:
        return tuple(r for r in self.records if r.status is LabelStatus.ELIGIBLE)

    def assignment(self) -> dict[str, Partition]:
        """The imported or hybrid partition of every eligible slide (SPEC-007 `external@1`)."""
        if self.split.strategy == GENERATED_STRATEGY:
            raise SplitError(
                "group-stratified@1 is generated over the MIL dataset by SPEC-007 generate_split "
                f"(seed {self.split.seed}); the binding records no assignment"
            )
        out: dict[str, Partition] = {}
        for r in self.eligible():
            assert r.partition is not None
            out[r.slide_id] = r.partition
        return out

    def slide_labels(self) -> tuple[SlideLabel, ...]:
        """SPEC-007 label records: the patient is the group, the bound dataset the source."""
        source_version = self.bound_id
        return tuple(
            SlideLabel(
                slide_id=r.slide_id,
                task=self.binding.task.ref,
                value=r.label,
                source=self.dataset_ref,
                source_version=source_version,
                status=r.status,
                group_id=r.patient_id,
                site=r.site,
                status_reason=None,  # the binding's reason stays in the bound record
            )
            for r in self.records
        )


def _check_disjoint(records: Iterable[BoundRecord]) -> None:
    parts: dict[str, set[Partition]] = defaultdict(set)
    for r in records:
        if r.partition is not None:
            parts[r.patient_id].add(r.partition)
    leaking = sorted(p for p, s in parts.items() if len(s) > 1)
    if leaking:
        raise GroupLeakageError(
            f"{len(leaking)} patient(s) span several partitions: {', '.join(leaking[:10])}"
        )


# --------------------------------------------------------------------------- binding


def _in_scope(slide: DatasetSlide, filters: tuple[tuple[str, tuple[str, ...]], ...]) -> bool:
    return all(slide.metadata(key) in allowed for key, allowed in filters)


def _hybrid(
    records: Mapping[str, BoundRecord], train_ids: list[str], seed: int, validation: float
) -> dict[str, Partition]:
    """Validation drawn by patient from the official training slides (the `generate_split`
    rule restricted to train and validation)."""
    by_patient: dict[str, list[BoundRecord]] = defaultdict(list)
    for slide_id in train_ids:
        r = records[slide_id]
        by_patient[r.patient_id].append(r)
    strata: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for patient, members in by_patient.items():
        strata[tuple(sorted({m.label or "" for m in members}))].append(patient)
    targets = {Partition.TRAIN: 1.0 - validation, Partition.VALIDATION: validation}
    order = (Partition.TRAIN, Partition.VALIDATION)
    out: dict[str, Partition] = {}
    for stratum in sorted(strata):
        patients = sorted(strata[stratum], key=lambda g: (rank(seed, "group", g), g))
        total = sum(len(by_patient[g]) for g in patients)
        filled = dict.fromkeys(order, 0)
        for g in patients:
            target = max(order, key=lambda p: (targets[p] * total - filled[p], -order.index(p)))
            filled[target] += len(by_patient[g])
            for m in by_patient[g]:
                out[m.slide_id] = target
    return out


def _account_official_test(
    dataset: DatasetManifest,
    records: Mapping[str, BoundRecord],
    derivation: dict[str, str],
    notes: list[str],
) -> None:
    """Record what became of every official test slide, so that a label policy or a filter never
    shrinks the evaluated test set silently. The official membership itself is never changed."""
    members = sorted(s.slide_id for s in dataset.slides if s.official_partition is Partition.TEST)
    fate: Counter[str] = Counter()
    for sid in members:
        r = records.get(sid)
        if r is None:
            fate["filtered_out"] += 1
        elif r.status is LabelStatus.ELIGIBLE:
            fate["evaluated"] += 1
        else:
            fate[(r.reason or "").split(":", 1)[0]] += 1
    derivation["official_test_digest"] = digest(tuple(members))
    derivation["official_test_slides"] = str(len(members))
    for key in ("evaluated", EXCLUDED_VALUE_REASON, "filtered_out", MISSING_LABEL_REASON):
        derivation[f"official_test_{key}"] = str(fate[key])
    if fate["evaluated"] != len(members):
        notes.append(
            f"official test partition: {fate['evaluated']} of {len(members)} slide(s) are "
            f"evaluated in this task ({fate[MISSING_LABEL_REASON]} missing label, "
            f"{fate[EXCLUDED_VALUE_REASON]} excluded value, {fate['filtered_out']} outside the "
            "filters); test metrics describe that subset, not the whole official test partition"
        )


def bind(dataset: DatasetManifest, binding: TaskBinding, split: SplitRequest) -> BoundDataset:
    """Interpret `dataset` for one task and split. Deterministic; nothing is inferred."""
    field = dataset.field(binding.label_field)
    slides = [s for s in dataset.slides if _in_scope(s, binding.filters)]
    if not slides:
        raise DatasetContractError("the filters leave no slide in scope")
    notes = list(dataset.limitations)
    if field.level is LabelLevel.PATIENT:
        counts = Counter(s.patient_id for s in slides)
        multi = sorted(p for p, n in counts.items() if n > 1)
        if multi and binding.inheritance is Inheritance.FORBID:
            raise PatientLabelInheritanceError(
                f"label field {field.name} is patient-level and {len(multi)} patient(s) have "
                f"several slides in scope ({', '.join(multi[:5])}); applying it to each slide "
                "needs patient_label_inheritance: declared"
            )
        if multi:
            notes.append(
                f"patient-level label field {field.name} is applied to each slide of a patient "
                "(declared inheritance)"
            )

    unmapped: Counter[str] = Counter()
    missing: list[str] = []
    records: dict[str, BoundRecord] = {}
    for s in slides:
        raw = s.label(field.name)
        if raw is None:
            if binding.missing_label is MissingLabelPolicy.REFUSE:
                missing.append(s.slide_id)
                continue
            status, label, reason = LabelStatus.UNLABELED, None, MISSING_LABEL_REASON
        elif (cls := binding.classify(raw)) is not None:
            status, label, reason = LabelStatus.ELIGIBLE, cls, None
        elif raw in binding.exclude_values:
            status, label, reason = LabelStatus.UNLABELED, None, f"{EXCLUDED_VALUE_REASON}:{raw}"
        else:
            unmapped[raw] += 1
            continue
        records[s.slide_id] = BoundRecord(
            s.slide_id, s.image_id, s.patient_id, status, label, raw, reason, s.site, None
        )
    if unmapped:
        raise LabelMappingError(
            f"label field {field.name}: raw value(s) neither mapped nor excluded: "
            + ", ".join(f"{v!r} ({n} slide(s))" for v, n in sorted(unmapped.items()))
        )
    if missing:
        raise LabelMappingError(
            f"{len(missing)} slide(s) have no {field.name} label and missing_label is refuse: "
            + ", ".join(missing[:10])
        )

    derivation: dict[str, str] = {
        "filtered_out": str(len(dataset.slides) - len(slides)),
        "metric_unit": METRIC_UNIT,
        "patient_identity": dataset.patient_identity.value,
        "strategy": split.strategy,
    }
    if dataset.patient_identity is PatientIdentity.SLIDE_IS_PATIENT:
        notes.append(SLIDE_LEVEL_METRICS_LIMITATION)
    official = {s.slide_id: s.official_partition for s in slides}
    eligible = sorted(sid for sid, r in records.items() if r.status is LabelStatus.ELIGIBLE)
    assignment: dict[str, Partition] = {}
    if split.strategy == GENERATED_STRATEGY:
        if dataset.official_split and split.ignore_official is None:
            raise SplitError(
                f"dataset {dataset.ref} has an official split; use {EXTERNAL_STRATEGY} or "
                f"{OFFICIAL_TEST_HYBRID}, or state why it is ignored (ignore_official)"
            )
        if not dataset.official_split and split.ignore_official is not None:
            raise SplitError(f"dataset {dataset.ref} has no official split to ignore")
        if split.ignore_official is not None:
            notes.append(f"official split ignored: {split.ignore_official}")
        assert split.seed is not None and split.fractions is not None
        derivation["seed"] = str(split.seed)
    else:
        if not dataset.official_split:
            raise SplitError(f"{split.strategy} needs the dataset's official split")
        derivation["official_assignment_digest"] = digest(
            tuple((sid, official[sid]) for sid in eligible)
        )
        _account_official_test(dataset, records, derivation, notes)
        present = {official[sid] for sid in eligible}
        if split.strategy == EXTERNAL_STRATEGY:
            assignment = {sid: p for sid in eligible if (p := official[sid]) is not None}
        else:
            if Partition.VALIDATION in {s.official_partition for s in dataset.slides}:
                raise SplitError(
                    f"the official split has a validation partition; use {EXTERNAL_STRATEGY}"
                )
            if Partition.TRAIN not in present or Partition.TEST not in present:
                raise SplitError(
                    f"{OFFICIAL_TEST_HYBRID} needs eligible slides in the official train and test "
                    "partitions"
                )
            assert split.seed is not None and split.validation_fraction is not None
            train_ids = [sid for sid in eligible if official[sid] is Partition.TRAIN]
            assignment = _hybrid(records, train_ids, split.seed, split.validation_fraction)
            assignment.update(
                {sid: Partition.TEST for sid in eligible if official[sid] is Partition.TEST}
            )
            derivation["seed"] = str(split.seed)
            derivation["validation_fraction"] = repr(split.validation_fraction)
        for sid, p in assignment.items():
            r = records[sid]
            records[sid] = BoundRecord(
                r.slide_id, r.image_id, r.patient_id, r.status, r.label, r.raw_value,
                r.reason, r.site, p,
            )  # fmt: skip
    return BoundDataset(
        dataset_ref=dataset.ref,
        dataset_digest=dataset.digest,
        binding=binding,
        split=split,
        records=tuple(records[k] for k in sorted(records)),
        derivation=tuple(sorted(derivation.items())),
        limitations=tuple(dict.fromkeys(notes)),
    )
