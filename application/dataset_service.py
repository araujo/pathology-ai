"""Dataset onboarding: validate a `dataset/1` manifest, bind it to a task, and generate the inputs
the existing stages consume (SPEC-010 Unit 001).

* `validate`: structural facts (counts, label values, formats with their reader support status),
  and, on request, file checks: every file exists under its bound root without escaping it, its
  content is recognised by a reader as the declared format, and its SHA-256 matches.
* `bind`: `domain.task_binding.bind`.
* `slide_list`: the extraction slide list (`image_id,source,sha256`, SPEC-009 Unit 004).
* `label_table`: the SPEC-007 label table, given the finalized store of each slide.
* `split_table`: the SPEC-007 split table of an imported or hybrid split.

Reader support statuses are injected (`formats`, built outside the core from the capability matrix;
report 010 §7). The core names no image format. A code the table does not know is refused.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from application.imaging_service import ImageBackendRegistry
from domain.dataset_contract import DatasetManifest, DatasetSlide
from domain.errors import DatasetContractError, DatasetFormatError
from domain.mil import LabelStatus
from domain.task_binding import BoundDataset, SplitRequest, TaskBinding, bind
from ports import REAL_FIXTURE_EVIDENCE, SYNTHETIC_EVIDENCE, VARIANT_MARKER


class FormatSupport(StrEnum):
    SUPPORTED = "supported"  # tested against a real fixture in this repository
    UNVERIFIED = "unverified"  # claimed by an adapter, no fixture
    UNSUPPORTED = "unsupported"  # refused by the readers today
    OUT_OF_SCOPE = "out_of_scope"


@dataclass(frozen=True, slots=True)
class FormatStatus:
    support: FormatSupport
    note: str


EXTRACTABLE = (FormatSupport.SUPPORTED, FormatSupport.UNVERIFIED)
# The scientific research path (TASK-010-004 C-F3) accepts supported formats only; `unverified`
# formats remain extractable for engineering projects, whose outputs are labelled engineering.
SCIENTIFIC = (FormatSupport.SUPPORTED,)


@dataclass(frozen=True)
class FileCheck:
    slide_id: str
    exists: bool
    detected_format: str | None
    reader_available: bool | None
    checksum: str  # "verified", "mismatch", "not_recorded" or "not_checked"
    problems: tuple[str, ...]
    variant: str | None = None  # the recognising reader's description of the content variant


def variant_ineligibility(check: FileCheck) -> str | None:
    """Why a checked file's content variant cannot enter the scientific path, or None. A reader
    that names no variant (one tested variant per format) leaves the decision to the format
    status; a named variant must carry the real-fixture evidence class, unqualified."""
    detail = check.variant
    if check.detected_format is None or detail is None or VARIANT_MARKER not in detail:
        return None
    described = detail.split(VARIANT_MARKER, 1)[1]
    evidence = described.split(": ", 1)[1] if ": " in described else ""
    if evidence.startswith(REAL_FIXTURE_EVIDENCE) and SYNTHETIC_EVIDENCE not in evidence:
        return None
    return f"{check.slide_id}: {check.detected_format} {VARIANT_MARKER}{described}"


class DatasetService:
    """`formats` gives each declared format code its reader support status. `backends` is needed
    only for content checks, `hasher` only for checksum checks."""

    def __init__(
        self,
        formats: Mapping[str, FormatStatus],
        backends: ImageBackendRegistry | None = None,
        hasher: Callable[[Path], str] | None = None,
    ) -> None:
        self._formats = formats
        self._backends = backends
        self._hasher = hasher

    def format_status(self, code: str) -> FormatStatus:
        try:
            return self._formats[code]
        except KeyError:
            raise DatasetFormatError(
                f"unknown image format {code!r} (known: {', '.join(sorted(self._formats))})"
            ) from None

    # ------------------------------------------------------------------ facts

    def describe(self, dataset: DatasetManifest) -> dict[str, object]:
        slides = dataset.slides
        per_patient = Counter(s.patient_id for s in slides)
        labels = {
            f.name: dict(sorted(Counter(s.label(f.name) or "<missing>" for s in slides).items()))
            for f in dataset.label_fields
        }
        formats = Counter(s.format for s in slides)
        return {
            "dataset": dataset.ref,
            "manifest_id": dataset.manifest_id,
            "dataset_digest": dataset.digest,
            "slides": len(slides),
            "patients": len(per_patient),
            "slides_per_patient_max": max(per_patient.values()),
            "patient_identity": dataset.patient_identity.value,
            "official_split": dict(
                sorted(Counter(p.value for _, p in dataset.official_assignment()).items())
            ),
            "tissue": dict(sorted(Counter(s.tissue or "<none>" for s in slides).items())),
            "specimen": dict(sorted(Counter(s.specimen or "<none>" for s in slides).items())),
            "site": dict(sorted(Counter(s.site or "<none>" for s in slides).items())),
            "label_fields": {
                f.name: {"level": f.level.value, "values": labels[f.name]}
                for f in dataset.label_fields
            },
            "formats": {
                code: {
                    "slides": n,
                    "support": self.format_status(code).support.value,
                    "note": self.format_status(code).note,
                }
                for code, n in sorted(formats.items())
            },
            "checksums_recorded": sum(s.sha256 is not None for s in slides),
            "annotations": sum(len(s.annotations) for s in slides),
            "limitations": list(dataset.limitations),
        }

    # ------------------------------------------------------------------ files

    @staticmethod
    def source_path(slide: DatasetSlide, roots: Mapping[str, Path]) -> Path:
        """The slide's file under its bound root. A path that resolves outside the root (for
        example through a symbolic link) is refused."""
        if slide.root not in roots:
            raise DatasetContractError(
                f"slide {slide.slide_id}: root {slide.root!r} is not bound (use --root "
                f"{slide.root}=PATH)"
            )
        base = Path(roots[slide.root]).resolve()
        path = (base / slide.path).resolve()
        if not path.is_relative_to(base):
            raise DatasetContractError(
                f"slide {slide.slide_id}: {slide.path} resolves outside root {slide.root!r}"
            )
        return path

    def check_files(
        self,
        dataset: DatasetManifest,
        roots: Mapping[str, Path],
        *,
        verify_checksums: bool = False,
    ) -> tuple[FileCheck, ...]:
        """One `FileCheck` per slide; raises `DatasetFormatError` listing every problem."""
        if self._backends is None:
            raise DatasetContractError("content checks need the image backend registry")
        if verify_checksums and self._hasher is None:
            raise DatasetContractError("checksum verification needs a hasher")
        checks = [self._check(s, roots, verify_checksums) for s in dataset.slides]
        problems = [f"{c.slide_id}: {p}" for c in checks for p in c.problems]
        if problems:
            raise DatasetFormatError(
                f"{len(problems)} file problem(s): " + "; ".join(problems[:20])
            )
        return tuple(checks)

    def _check(self, s: DatasetSlide, roots: Mapping[str, Path], verify: bool) -> FileCheck:
        assert self._backends is not None
        path = self.source_path(s, roots)
        if not path.is_file():
            return FileCheck(s.slide_id, False, None, None, "not_checked", ("file not found",))
        problems: list[str] = []
        probes = [(b, b.probe(path)) for b in self._backends.backends()]
        recognised = [(b, probe) for b, probe in probes if probe.recognised]
        refused = [f"{b.name}: {p.detail}" for b, p in probes if not p.recognised and p.format_code]
        codes = sorted({p.format_code for _, p in recognised if p.format_code})
        status = self.format_status(s.format)
        detected = codes[0] if len(codes) == 1 else None
        available: bool | None = None
        if not codes and refused:
            problems.append(f"the content is in a refused variant ({'; '.join(refused)})")
        elif not codes:
            problems.append(
                f"no reader recognises the content; declared {s.format} is "
                f"{status.support.value} ({status.note})"
            )
        elif len(codes) > 1:
            problems.append(f"several readers recognise the content as {codes}")
        elif detected != s.format:
            problems.append(f"declared format {s.format}, content detected as {detected}")
        else:
            available = any(b.available() for b, p in recognised if p.format_code == detected)
            if not available:
                problems.append(f"{detected} is recognised but its reader extra is not installed")
        checksum = "not_checked"
        if verify:
            assert self._hasher is not None
            if s.sha256 is None:
                checksum = "not_recorded"
            elif self._hasher(path) == s.sha256:
                checksum = "verified"
            else:
                checksum = "mismatch"
                problems.append("SHA-256 differs from the manifest")
        details = [p.detail for _, p in recognised if p.format_code == detected]
        variant = details[0] if detected is not None and len(details) == 1 else None
        return FileCheck(s.slide_id, True, detected, available, checksum, tuple(problems), variant)

    # ------------------------------------------------------------------ binding and generators

    @staticmethod
    def bind(dataset: DatasetManifest, binding: TaskBinding, split: SplitRequest) -> BoundDataset:
        return bind(dataset, binding, split)

    @staticmethod
    def _check_bound(dataset: DatasetManifest, bound: BoundDataset) -> None:
        if (bound.dataset_ref, bound.dataset_digest) != (dataset.ref, dataset.digest):
            raise DatasetContractError(
                f"the bound dataset was made from {bound.dataset_ref} "
                f"({bound.dataset_digest[:16]}…), not {dataset.ref} ({dataset.digest[:16]}…)"
            )

    def slide_list(
        self, dataset: DatasetManifest, bound: BoundDataset, roots: Mapping[str, Path]
    ) -> list[dict[str, str]]:
        """Extraction rows for every eligible slide. Refused for slides without a recorded
        SHA-256 or whose declared format no reader supports."""
        self._check_bound(dataset, bound)
        rows, problems = [], []
        for r in bound.eligible():
            s = dataset.slide(r.slide_id)
            status = self.format_status(s.format)
            if status.support not in EXTRACTABLE:
                problems.append(f"{s.slide_id}: format {s.format} is {status.support.value}")
                continue
            if s.sha256 is None:
                problems.append(f"{s.slide_id}: no recorded SHA-256")
                continue
            rows.append(
                {
                    "image_id": s.image_id,
                    "source": str(self.source_path(s, roots)),
                    "sha256": s.sha256,
                }
            )
        if problems:
            raise DatasetFormatError(
                f"{len(problems)} slide(s) cannot be extracted: " + "; ".join(problems[:20])
            )
        return rows

    @staticmethod
    def label_table(bound: BoundDataset, stores: Mapping[str, str]) -> list[dict[str, str]]:
        """SPEC-007 label rows. `stores` maps image ids to finalized store ids. An eligible slide
        without a store is refused; an unlabeled slide without one is omitted (it stays recorded,
        with its reason, in the bound dataset)."""
        by_slide = {lbl.slide_id: lbl for lbl in bound.slide_labels()}
        rows, missing = [], []
        for r in bound.records:
            store = stores.get(r.image_id)
            if store is None:
                if r.status is LabelStatus.ELIGIBLE:
                    missing.append(r.slide_id)
                continue
            lbl = by_slide[r.slide_id]
            rows.append(
                {
                    "slide_id": r.slide_id,
                    "store_id": store,
                    "label": lbl.value or "",
                    "group_id": lbl.group_id or "",
                    "cohort": "",
                    "site": lbl.site or "",
                    "status": lbl.status.value,
                    "status_reason": lbl.status_reason or "",
                }
            )
        if missing:
            raise DatasetContractError(
                f"{len(missing)} eligible slide(s) have no store: " + ", ".join(missing[:10])
            )
        unknown = sorted(set(stores) - {r.image_id for r in bound.records})
        if unknown:
            raise DatasetContractError(
                f"stores given for image(s) outside the bound dataset: {', '.join(unknown[:10])}"
            )
        return rows

    @staticmethod
    def split_table(bound: BoundDataset) -> list[dict[str, str]]:
        return [
            {"slide_id": sid, "partition": p.value} for sid, p in sorted(bound.assignment().items())
        ]
