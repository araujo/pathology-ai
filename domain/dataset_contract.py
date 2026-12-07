"""The canonical, task-agnostic dataset manifest (`pathology-ai.dataset/1`; SPEC-010, ADR-010A).

A dataset manifest records facts only: which slides exist, which patient each belongs to, where
the file is (a named root plus a relative path, bound to a directory at run time), its declared
image format and checksum, tissue metadata, *raw* label values in declared fields, the official
split if one exists, provenance and licence. It never names a class vocabulary or a task: labels
become classes only in a task binding (`domain.task_binding`).

Rules enforced on construction (every one fails closed with a typed error):

* slide ids are unique tokens; image ids are valid, unique `ImageId`s derived by a declared rule;
* patient identity is declared on every slide, or the dataset explicitly declares
  `slide_is_patient`, which carries a fixed limitation. Nothing is inferred;
* paths are relative, normalised and confined to a declared root;
* every slide carries exactly the declared label fields; an empty value is a missing label;
* a patient-level label field has one value per patient;
* the official split is present on every slide or on none, and a patient never spans two
  official partitions (`GROUP_LEAKAGE`; never repaired).

Digests contain no paths bound at run time and no row order, so the same dataset yields the same
digest wherever it is stored.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePosixPath

from domain.cohort import CohortManifest, EligibilityStatus, WSIStatus
from domain.errors import (
    DatasetContractError,
    DatasetFormatError,
    GroupLeakageError,
    InvalidIdentifierError,
    PatientIdentityError,
)
from domain.hashing import digest, short_digest
from domain.ids import DatasetId, ImageId, Version
from domain.mil import Partition

DATASET_SCHEMA = "pathology-ai.dataset/1"
# An image format is declared by a code (e.g. the codes reader adapters report when they probe a
# file). The domain checks only its form; which codes exist and which readers support them is
# configuration outside the core (`infrastructure.format_support`).
_FORMAT = re.compile(r"^[a-z0-9][a-z0-9.-]{0,63}$")
LABEL_KINDS = ("categorical",)
REQUIRED_PROVENANCE = ("access_terms", "license", "source")
SLIDE_IS_PATIENT_LIMITATION = (
    "patient identity not available: each slide is treated as its own patient, so "
    "patient-level leakage between partitions cannot be checked"
)
METADATA_FIELDS = ("site", "specimen", "tissue")
_TOKEN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
NAMESPACED_DOMAIN = "pathology-ai.image-id/namespaced@1"
NAMESPACED_TAG_CHARS = 32  # 128 bits of SHA-256
_NAMESPACED_SLUG_CHARS = 128 - 1 - NAMESPACED_TAG_CHARS  # the ImageId limit is 128 characters


def _token(what: str, value: object, error: type[DatasetContractError]) -> str:
    if not isinstance(value, str) or not _TOKEN.fullmatch(value):
        raise error(
            f"invalid {what} {value!r}: expected [A-Za-z0-9._:-], starting alphanumeric, at most "
            "128 characters"
        )
    return value


def _name(what: str, value: object) -> str:
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise DatasetContractError(
            f"invalid {what} {value!r}: expected [a-z][a-z0-9_], at most 64 characters"
        )
    return value


def _text(what: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise DatasetContractError(f"{what} must be a non-empty string without outer whitespace")
    return value


def _sha256(what: str, value: object) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise DatasetContractError(f"{what} must be a lowercase hex SHA-256, got {value!r}")
    return value


def _unique(what: str, values: Iterable[str]) -> None:
    dupes = sorted(v for v, n in Counter(values).items() if n > 1)
    if dupes:
        raise DatasetContractError(f"duplicate {what}: {', '.join(dupes[:10])}")


def check_relative_path(what: str, value: object) -> str:
    """A normalised relative POSIX path that cannot leave its root."""
    if not isinstance(value, str) or not value or value != value.strip():
        raise DatasetContractError(f"{what} must be a non-empty relative path")
    if "\\" in value or value.startswith("/") or "\x00" in value:
        raise DatasetContractError(f"{what} {value!r} must be a relative POSIX path")
    parts = value.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise DatasetContractError(
            f"{what} {value!r} must be normalised (no empty, '.' or '..' components)"
        )
    if str(PurePosixPath(value)) != value:
        raise DatasetContractError(f"{what} {value!r} is not normalised")
    return value


# --------------------------------------------------------------------------- vocabularies


class PatientIdentity(StrEnum):
    DECLARED = "declared"  # every slide names its patient
    SLIDE_IS_PATIENT = "slide_is_patient"  # declared absence: one slide per patient, limitation


class ImageIdRule(StrEnum):
    NAMESPACED_V1 = "namespaced@1"  # readable slug + digest of (dataset id, exact slide id)
    LOWERCASE_V1 = "lowercase@1"  # image id = lowercased slide id; ':' and collisions refused
    COLUMN = "column"  # the table gives each slide's image id explicitly


class LabelLevel(StrEnum):
    SLIDE = "slide"
    PATIENT = "patient"


def image_id_for(slide_id: str, rule: ImageIdRule, namespace: str | None = None) -> str:
    """The image id a derived rule gives a slide id (validated as an `ImageId`).

    `namespaced@1` (ADR-010A D6): `<slug>-<tag>`, where `tag` is the first 32 hex characters
    (128 bits) of SHA-256 over the UTF-8 bytes of `"pathology-ai.image-id/namespaced@1"`,
    the namespace (the dataset id) and the exact, case-sensitive slide id, joined by `"\\n"`,
    and `slug` is the slide id lowercased with `:` replaced by `-`, cut to 95 characters. Only
    the namespace and the slide id enter it: paths, roots, labels, tasks and the dataset version
    never do. Any change to this definition is a new rule name, never a new meaning of this one.

    `lowercase@1`: the lowercased slide id. Kept for image ids already in use (stores extracted
    before this rule existed, e.g. through the `cohort/1` adapter); it is not namespace-qualified.
    """
    if rule is ImageIdRule.NAMESPACED_V1:
        return _namespaced(slide_id, namespace)
    if rule is not ImageIdRule.LOWERCASE_V1:
        raise DatasetContractError(f"rule {rule.value} does not derive image ids")
    if ":" in slide_id:
        raise DatasetContractError(
            f"slide id {slide_id!r} contains ':', which an image id cannot represent; declare "
            "image_id_rule: column and give the image id explicitly"
        )
    try:
        return ImageId(slide_id.lower()).value
    except InvalidIdentifierError as exc:
        raise DatasetContractError(f"slide id {slide_id!r}: {exc}") from None


def _namespaced(slide_id: str, namespace: str | None) -> str:
    if namespace is None:
        raise DatasetContractError(f"{ImageIdRule.NAMESPACED_V1.value} needs the dataset id")
    try:
        DatasetId(namespace)
    except InvalidIdentifierError as exc:
        raise DatasetContractError(f"image id namespace: {exc}") from None
    _token("slide id", slide_id, DatasetContractError)
    payload = "\n".join((NAMESPACED_DOMAIN, namespace, slide_id)).encode("utf-8")
    tag = hashlib.sha256(payload).hexdigest()[:NAMESPACED_TAG_CHARS]
    slug = slide_id.lower().replace(":", "-")[:_NAMESPACED_SLUG_CHARS]
    return ImageId(f"{slug}-{tag}").value


# --------------------------------------------------------------------------- records


@dataclass(frozen=True, slots=True)
class LabelField:
    name: str
    level: LabelLevel
    kind: str
    description: str

    def __post_init__(self) -> None:
        _name("label field name", self.name)
        if self.kind not in LABEL_KINDS:
            raise DatasetContractError(
                f"label field {self.name}: kind must be one of {list(LABEL_KINDS)}, got "
                f"{self.kind!r}"
            )
        if not isinstance(self.description, str):
            raise DatasetContractError(f"label field {self.name}: description must be text")


@dataclass(frozen=True, slots=True)
class AnnotationRef:
    """A referenced annotation file. Recorded and verifiable; not consumed in SPEC-010 R1."""

    root: str
    path: str
    sha256: str
    format: str

    def __post_init__(self) -> None:
        _name("annotation root", self.root)
        check_relative_path("annotation path", self.path)
        _sha256(f"annotation {self.path} digest", self.sha256)
        _token("annotation format", self.format, DatasetContractError)


@dataclass(frozen=True, slots=True)
class DatasetSlide:
    slide_id: str
    image_id: str
    patient_id: str
    root: str
    path: str
    format: str
    sha256: str | None
    tissue: str | None
    specimen: str | None
    site: str | None
    labels: tuple[tuple[str, str | None], ...]
    official_partition: Partition | None
    annotations: tuple[AnnotationRef, ...] = ()

    def __post_init__(self) -> None:
        _token("slide id", self.slide_id, DatasetContractError)
        try:
            ImageId(self.image_id)
        except InvalidIdentifierError as exc:
            raise DatasetContractError(f"slide {self.slide_id}: {exc}") from None
        _token(f"slide {self.slide_id} patient id", self.patient_id, PatientIdentityError)
        _name(f"slide {self.slide_id} root", self.root)
        check_relative_path(f"slide {self.slide_id} path", self.path)
        if not isinstance(self.format, str) or not _FORMAT.fullmatch(self.format):
            raise DatasetFormatError(
                f"slide {self.slide_id}: invalid image format code {self.format!r}"
            )
        if self.sha256 is not None:
            _sha256(f"slide {self.slide_id} digest", self.sha256)
        for what in METADATA_FIELDS:
            value = getattr(self, what)
            if value is not None:
                _token(f"slide {self.slide_id} {what}", value, DatasetContractError)
        names = [n for n, _ in self.labels]
        if names != sorted(set(names)):
            raise DatasetContractError(
                f"slide {self.slide_id}: label fields must be sorted, unique"
            )
        for name, value in self.labels:
            if value is not None:
                _text(f"slide {self.slide_id} label {name}", value)
        keys = [(a.root, a.path) for a in self.annotations]
        if keys != sorted(set(keys)):
            raise DatasetContractError(
                f"slide {self.slide_id}: annotations must be sorted and unique"
            )

    def label(self, field: str) -> str | None:
        for name, value in self.labels:
            if name == field:
                return value
        raise DatasetContractError(f"slide {self.slide_id} has no label field {field!r}")

    def metadata(self, field: str) -> str | None:
        if field not in METADATA_FIELDS:
            raise DatasetContractError(f"unknown slide metadata field {field!r}")
        value: str | None = getattr(self, field)
        return value


@dataclass(frozen=True, slots=True)
class DatasetManifest:
    """A versioned, task-agnostic, content-addressed dataset (`pathology-ai.dataset/1`)."""

    dataset_id: DatasetId
    version: Version
    display_name: str
    provenance: tuple[tuple[str, str], ...]
    roots: tuple[str, ...]
    label_fields: tuple[LabelField, ...]
    official_split: bool
    patient_identity: PatientIdentity
    image_id_rule: ImageIdRule
    slides: tuple[DatasetSlide, ...]
    limitations: tuple[str, ...] = ()
    schema_version: str = DATASET_SCHEMA

    def __post_init__(self) -> None:
        if self.schema_version != DATASET_SCHEMA:
            raise DatasetContractError(f"unsupported dataset schema {self.schema_version!r}")
        _text("display name", self.display_name)
        self._check_provenance()
        if list(self.roots) != sorted(set(self.roots)) or not self.roots:
            raise DatasetContractError("roots must be non-empty, sorted and unique")
        for r in self.roots:
            _name("root name", r)
        names = [f.name for f in self.label_fields]
        if names != sorted(set(names)):
            raise DatasetContractError("label fields must be sorted by name and unique")
        _unique("limitation", self.limitations)
        for text in self.limitations:
            _text("limitation", text)
        if not self.slides:
            raise DatasetContractError("a dataset needs at least one slide")
        ids = [s.slide_id for s in self.slides]
        if ids != sorted(ids):
            raise DatasetContractError("slides must be sorted by slide id")
        _unique("slide id", ids)
        _unique("image id", [s.image_id for s in self.slides])
        _unique("slide file", [f"{s.root}/{s.path}" for s in self.slides])
        for s in self.slides:
            self._check_slide(s, names)
        self._check_patients()

    def _check_provenance(self) -> None:
        keys = [k for k, _ in self.provenance]
        if keys != sorted(set(keys)):
            raise DatasetContractError("provenance keys must be sorted and unique")
        for k, v in self.provenance:
            _name("provenance key", k)
            _text(f"provenance {k}", v)
        missing = sorted(set(REQUIRED_PROVENANCE) - set(keys))
        if missing:
            raise DatasetContractError(
                f"provenance must record {', '.join(missing)} (recorded, not judged)"
            )

    def _check_slide(self, s: DatasetSlide, fields: list[str]) -> None:
        if s.root not in self.roots:
            raise DatasetContractError(f"slide {s.slide_id}: undeclared root {s.root!r}")
        for a in s.annotations:
            if a.root not in self.roots:
                raise DatasetContractError(
                    f"slide {s.slide_id}: annotation uses undeclared root {a.root!r}"
                )
        if [n for n, _ in s.labels] != fields:
            raise DatasetContractError(
                f"slide {s.slide_id}: label fields {[n for n, _ in s.labels]} differ from the "
                f"declared fields {fields}"
            )
        if self.image_id_rule is not ImageIdRule.COLUMN:
            expected = image_id_for(s.slide_id, self.image_id_rule, self.dataset_id.value)
            if s.image_id != expected:
                raise DatasetContractError(
                    f"slide {s.slide_id}: image id {s.image_id!r} is not {expected!r} "
                    f"({self.image_id_rule.value})"
                )
        if self.patient_identity is PatientIdentity.SLIDE_IS_PATIENT and (
            s.patient_id != s.slide_id
        ):
            raise PatientIdentityError(
                f"slide {s.slide_id}: under slide_is_patient the patient id is the slide id"
            )
        if self.official_split != (s.official_partition is not None):
            raise DatasetContractError(
                f"slide {s.slide_id}: the official partition must be given on every slide when "
                "the dataset declares an official split, and on none otherwise"
            )

    def _check_patients(self) -> None:
        has_limitation = SLIDE_IS_PATIENT_LIMITATION in self.limitations
        if (self.patient_identity is PatientIdentity.SLIDE_IS_PATIENT) != has_limitation:
            raise PatientIdentityError(
                "the slide_is_patient limitation is recorded exactly when patient identity is "
                "declared absent"
            )
        partitions: dict[str, set[Partition]] = defaultdict(set)
        values: dict[tuple[str, str], set[str | None]] = defaultdict(set)
        patient_fields = [f.name for f in self.label_fields if f.level is LabelLevel.PATIENT]
        for s in self.slides:
            if s.official_partition is not None:
                partitions[s.patient_id].add(s.official_partition)
            for name in patient_fields:
                values[(s.patient_id, name)].add(s.label(name))
        leaking = sorted(p for p, parts in partitions.items() if len(parts) > 1)
        if leaking:
            raise GroupLeakageError(
                f"{len(leaking)} patient(s) have slides in several official partitions: "
                f"{', '.join(leaking[:10])}; the official split is never repaired"
            )
        disagreeing = sorted(f"{p}:{f}" for (p, f), v in values.items() if len(v) > 1)
        if disagreeing:
            raise PatientIdentityError(
                "patient-level label fields disagree between slides of one patient: "
                + ", ".join(disagreeing[:10])
            )

    # ------------------------------------------------------------------ views

    @property
    def ref(self) -> str:
        return f"{self.dataset_id}@{self.version}"

    @property
    def digest(self) -> str:
        return digest(self)

    @property
    def manifest_id(self) -> str:
        return short_digest(self, "dataset")

    def field(self, name: str) -> LabelField:
        for f in self.label_fields:
            if f.name == name:
                return f
        known = ", ".join(f.name for f in self.label_fields) or "none"
        raise DatasetContractError(
            f"dataset {self.ref} has no label field {name!r} (declared: {known})"
        )

    def slide(self, slide_id: str) -> DatasetSlide:
        for s in self.slides:
            if s.slide_id == slide_id:
                return s
        raise DatasetContractError(f"slide {slide_id!r} is not in dataset {self.ref}")

    def patients(self) -> tuple[str, ...]:
        return tuple(sorted({s.patient_id for s in self.slides}))

    def official_assignment(self) -> tuple[tuple[str, Partition], ...]:
        return tuple(
            (s.slide_id, s.official_partition)
            for s in self.slides
            if s.official_partition is not None
        )


def build_dataset(
    *,
    dataset_id: DatasetId,
    version: Version,
    display_name: str,
    provenance: Iterable[tuple[str, str]],
    roots: Iterable[str],
    label_fields: Iterable[LabelField],
    official_split: bool,
    patient_identity: PatientIdentity,
    image_id_rule: ImageIdRule,
    slides: Sequence[DatasetSlide],
    limitations: Iterable[str] = (),
) -> DatasetManifest:
    """Sort every collection canonically, add the slide_is_patient limitation when declared, and
    validate. Row order and declaration order never change the digest."""
    notes = list(dict.fromkeys(limitations))
    if patient_identity is PatientIdentity.SLIDE_IS_PATIENT:
        if SLIDE_IS_PATIENT_LIMITATION not in notes:
            notes.append(SLIDE_IS_PATIENT_LIMITATION)
    return DatasetManifest(
        dataset_id=dataset_id,
        version=version,
        display_name=display_name,
        provenance=tuple(sorted(provenance)),
        roots=tuple(sorted(set(roots))),
        label_fields=tuple(sorted(label_fields, key=lambda f: f.name)),
        official_split=official_split,
        patient_identity=patient_identity,
        image_id_rule=image_id_rule,
        slides=tuple(sorted(slides, key=lambda s: s.slide_id)),
        limitations=tuple(notes),
    )


# --------------------------------------------------------------------------- cohort/1 adapter


def from_cohort(
    manifest: CohortManifest,
    *,
    root: str,
    image_format: str,
    license: str,
    access_terms: str,
    dataset_id: DatasetId | None = None,
    version: Version | None = None,
) -> DatasetManifest:
    """A read-only projection of a `cohort/1` manifest's eligible records (ADR-010A D2).

    The reconciled label becomes one raw slide-level field named after the cohort target; the
    imported partitions become the official split; the cohort's group becomes the patient. The
    image format, licence and access terms are not in a cohort manifest, so they are given
    explicitly and never guessed (e.g. from a file extension). Nothing is written.
    """
    if not _FORMAT.fullmatch(image_format):
        raise DatasetFormatError(f"invalid image format code {image_format!r}")
    field = _name("cohort target as label field", manifest.target.name)
    eligible = manifest.eligible()
    if not eligible:
        raise DatasetContractError(f"cohort {manifest.ref} has no eligible record")
    slides = []
    for r in eligible:
        assert r.label is not None and r.partition is not None  # guaranteed for eligible records
        slides.append(
            DatasetSlide(
                slide_id=r.slide_id,
                image_id=image_id_for(r.slide_id, ImageIdRule.LOWERCASE_V1),
                patient_id=r.group_id,
                root=root,
                path=check_relative_path(f"slide {r.slide_id} image file", r.wsi.file_name),
                format=image_format,
                sha256=r.wsi.sha256 if r.wsi.status is WSIStatus.VERIFIED else None,
                tissue=None,
                specimen=None,
                site=r.cohort,
                labels=((field, r.label),),
                official_partition=Partition(r.partition),
            )
        )
    omitted = Counter(
        r.status for r in manifest.records if r.status is not EligibilityStatus.ELIGIBLE
    )
    approved = [d.decision_id for d in manifest.decisions if d.status.value == "approved"]
    notes = [
        f"projected read-only from cohort manifest {manifest.ref} (digest {manifest.digest}); "
        "eligible records only",
        *manifest.limitations,
    ]
    if omitted:
        notes.append(
            "non-eligible cohort records omitted: "
            + ", ".join(f"{s.value}={n}" for s, n in sorted(omitted.items()))
        )
    provisional = sum(r.provisional for r in eligible)
    if provisional:
        notes.append(
            f"{provisional} eligible record(s) are provisional in the cohort (image integrity "
            "gates open); their checksums must be verified before extraction"
        )
    return build_dataset(
        dataset_id=dataset_id or DatasetId(manifest.cohort_id),
        version=version or Version(manifest.version),
        display_name=f"{manifest.ref} (projection of cohort/1)",
        provenance=(
            ("access_terms", access_terms),
            ("approved_decisions", ", ".join(approved) or "none"),
            ("cohort_digest", manifest.digest),
            ("cohort_ref", manifest.ref),
            ("label_authority_decision", manifest.label_authority_decision),
            ("license", license),
            ("source", f"cohort manifest {manifest.ref}"),
        ),
        roots=(root,),
        label_fields=(
            LabelField(
                field,
                LabelLevel.SLIDE,
                "categorical",
                f"reconciled cohort target {manifest.target.name} (classes "
                f"{', '.join(manifest.target.classes)})",
            ),
        ),
        official_split=True,
        patient_identity=PatientIdentity.DECLARED,
        image_id_rule=ImageIdRule.LOWERCASE_V1,
        slides=slides,
        limitations=notes,
    )
