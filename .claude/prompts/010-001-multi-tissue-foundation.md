# TASK-010-001 — Multi-Tissue Foundation (SPEC-010 Unit 001)

**Status:** **Implemented** (2026-12-06) and **consolidated** after implementation review (2026-12-07). G10-ARCHITECTURE: approved with conditions. G10-DATASET: **APPROVED** (final, 2026-12-07; SPEC-010 §19). Unit 010-001 COMPLETE; consolidated baseline `c053afe` published. Report: `.claude/reports/010-001-multi-tissue-foundation.md` (§10: review, traceability matrix, evidence). Q-D1 … Q-D6 resolved in §12; deviations in report §4 and their review in §13; conditions C-D1 … C-D5 in §13.
**Note:** the code sketches in §5 are design notes from before implementation (fenced as text); the implementation and the reference `.claude/architecture/010-dataset-contract.md` are normative where they differ.
**Closes:** report 010 missing capabilities M1 (dataset contract), M2 (slide→image id), M3 (task binding), M4 (hybrid split), M5 (stage generators); the SurGen adapter (ADR-010A D2).
**Gate on completion:** G10-DATASET
**Baseline:** `main` at `c8aa285fb1f17e7d5d3d35d0f2a3a5f9036beeb3` (accepted as the current published baseline, 2026-12-06)

## 1. Authoritative documents

Read before starting:

1. `.claude/specs/010-multi-tissue-dataset-onboarding.md` (§4–§6, §9, §11, §14)
2. `.claude/adr/010A-canonical-dataset-contract.md` (D1–D7)
3. `.claude/reports/010-readiness-assessment.md` (§1.1, §5, §6, §11, §12)
4. SPEC-007 / ADR-007 (MIL datasets and splits), SPEC-008 / ADR-008 (cohort manifests, C2 binding), ADR-009C (artifact preservation)
5. `.claude/adr/010B-independent-researcher-instances.md` (context only; nothing in it is implemented here)

If any of them is missing, or contradicts this task, stop and report.

## 2. Objective

A researcher describes a WSI dataset once, in a task-agnostic manifest, and binds it to a binary or multiclass task without writing code. The binding produces the inputs the existing pipeline already consumes:

- the extraction slide list (`image_id,source,sha256`);
- `SlideLabel` records and the SPEC-007 label table;
- a patient-disjoint split assignment that preserves any official split.

SurGen is reachable through a read-only adapter from its `cohort/1` manifest.

## 3. Hard constraints

**Preserve (byte for byte)**
- Every `cohort/1`, `mil-dataset/1`, `mil-split/1`, `mil-checkpoint/1`, `slide-prediction/1`, `embedding-*` format, digest and identity.
- `projects/cohorts/surgen-msi/**`, `c2-binding.json` and the 11 files it lists.
- `tests/fixtures/spec009/goldens-v1.json`, `goldens-v2.json`, `goldens-v2-enforced.json` and the storage goldens.
- Existing test assertions. Allowed: new tests, new markers.

**Do not change**
- The default identity version (1), any SPEC-009 gate condition, any CUDA refusal.
- `domain/cohort.py` semantics. `domain/mil.py` may receive additive functions only; existing types and strategies keep their behaviour and digests.
- Readers and the reader allow-list (Unit 010-003).

**Do not do**
- No downloads (datasets, WSIs, checkpoints). No real-cohort training. No AGDX access. No NVIDIA workload.
- No new runtime dependency. Standard library, `pyyaml` and existing packages only.
- No research project contract, no Makefile, no notebook integration, no GPU-grant change (Units 010-002, 010-004; SPEC-011).
- No change to the hardware-validation harness: F-B7 is a mandatory correction before hardware certification and is out of scope here (SPEC-009 §12 P-3).
- No commit or push. No Co-Authored-By trailers.

## 4. Step 0 — Baseline (before any code change)

1. Confirm HEAD is `c8aa285` and the tree is clean apart from the SPEC-010 documents.
2. Run the full suite in the default environment and, if available, with the SurGen and smoke roots set. Record both counts **with their environment** (005-A recorded 1264/95 default and 1266/93 with SurGen + smoke).
3. Record the SHA-256 of every file listed in `c2-binding.json` and of `c2-binding.json` itself.
4. Confirm the SPEC-009 goldens reproduce.

## 5. Design

### 5.1 Domain: `domain/dataset_contract.py` (new, pure)

```text
DATASET_SCHEMA = "pathology-ai.dataset/1"

class PatientIdentity(StrEnum): DECLARED = "declared"; SLIDE_IS_PATIENT = "slide_is_patient"
class ImageIdRule(StrEnum): LOWERCASE_V1 = "lowercase@1"; COLUMN = "column"
class LabelLevel(StrEnum): SLIDE = "slide"; PATIENT = "patient"

@dataclass(frozen=True, slots=True)
class LabelField: name: str; level: LabelLevel; kind: str; description: str   # kind: "categorical" only

@dataclass(frozen=True, slots=True)
class AnnotationRef: path: str; sha256: str; format: str

@dataclass(frozen=True, slots=True)
class DatasetSlide:
    slide_id: str; image_id: str; patient_id: str; root: str; path: str; format: str
    sha256: str | None; tissue: str | None; specimen: str | None; site: str | None
    labels: tuple[tuple[str, str | None], ...]      # sorted by field; None = missing
    official_partition: str | None                  # canonical partition or None
    annotations: tuple[AnnotationRef, ...]

@dataclass(frozen=True, slots=True)
class DatasetManifest:
    dataset_id: str; version: str; display_name: str
    provenance: tuple[tuple[str, str], ...]         # source, license, access_terms, retrieved_on, ...
    roots: tuple[str, ...]
    label_fields: tuple[LabelField, ...]
    official_split: bool
    patient_identity: PatientIdentity
    image_id_rule: ImageIdRule
    slides: tuple[DatasetSlide, ...]                # sorted by slide_id
    limitations: tuple[str, ...]
    schema_version: str = DATASET_SCHEMA
    # __post_init__ enforces ADR-010A D1, D4, D6, D7 and report §5.3; .digest, .ref
```

Rules (each with a typed error; codes in §5.6):
- tokens via the `domain/mil.py` grammar; unique `slide_id`; `image_id` unique and valid `ImageId`;
- `patient_id` non-empty under `DECLARED`; under `SLIDE_IS_PATIENT` it equals `slide_id` and the fixed limitation text is present exactly once;
- `path` relative, normalised, no `..`, no leading `/`, root declared;
- every slide's label keys equal the declared label fields;
- `official_partition` present on every slide iff `official_split`; a patient never spans two official partitions (`GroupLeakageError`, never repaired);
- a patient-level label field has one value per patient (several slides of one patient disagreeing → refused);
- `format` in a declared vocabulary of format codes (`zeiss-czi`, `aperio-svs`, `generic-tiff`, …). Declaring a code is allowed; whether a reader supports it is checked by the service (§5.4), not here.

`image_id_for(slide_id, rule)` implements `lowercase@1` (lowercase; `:` refused; collisions refused at manifest level).

### 5.2 Domain: `domain/task_binding.py` (new, pure)

```text
class MissingLabelPolicy(StrEnum): REFUSE = "refuse"; EXCLUDE = "exclude"
class Inheritance(StrEnum): FORBID = "forbid"; DECLARED = "declared"
OFFICIAL_TEST_HYBRID = "official-test+group-stratified@1"

@dataclass(frozen=True, slots=True)
class TaskBinding:
    task: MILTask                                   # existing type: binary or multiclass only
    label_field: str
    mapping: tuple[tuple[str, str], ...]            # raw -> class, sorted
    exclude_values: tuple[str, ...]
    missing_label: MissingLabelPolicy
    inheritance: Inheritance
    filters: tuple[tuple[str, tuple[str, ...]], ...]   # tissue / specimen / site allow-lists

@dataclass(frozen=True, slots=True)
class SplitRequest:
    strategy: str                                   # external@1 | group-stratified@1 | OFFICIAL_TEST_HYBRID
    seed: int | None; fractions: SplitFractions | None; validation_fraction: float | None
    ignore_official: str | None                     # justification text, or None

@dataclass(frozen=True, slots=True)
class BoundRecord:
    slide_id: str; image_id: str; patient_id: str; status: LabelStatus
    label: str | None; raw_value: str | None; reason: str | None; site: str | None

@dataclass(frozen=True, slots=True)
class BoundDataset:                                 # "pathology-ai.bound-dataset/1"
    dataset_ref: str; dataset_digest: str; binding: TaskBinding; split: SplitRequest
    records: tuple[BoundRecord, ...]                # every slide of the dataset, after filters
    assignment: tuple[tuple[str, Partition], ...]   # empty for group-stratified@1 (generated later)
    derivation: tuple[tuple[str, str], ...]         # strategy, official digest, seed, fraction
    limitations: tuple[str, ...]
```

`bind(dataset, binding, split) -> BoundDataset`:
- applies filters (recorded); a filtered-out slide is absent, not excluded;
- maps raw values: mapped → `eligible`; in `exclude_values` → `excluded` (reason `excluded_value:<raw>`); empty → refuse or `excluded` (`missing_label`) per policy; anything else → `LabelMappingError` listing every unmapped value;
- a patient-level field with `Inheritance.FORBID` → `PatientLabelInheritanceError`;
- every class of the task appears in the mapping's image; classes without any eligible slide are reported, not invented;
- splits:
  - `external@1`: requires the official split with all three partitions; assignment = official;
  - `group-stratified@1`: requires no official split, or `ignore_official` with text; assignment left to `generate_split` after the MIL dataset exists (existing path);
  - `OFFICIAL_TEST_HYBRID`: requires official train and test; test copied exactly; validation drawn by patient from official train with `rank(seed, patient_id)`, stratified by class like `generate_split`; derivation recorded;
  - anything else → `SplitError`.
- `slide_labels(bound, source, source_version) -> tuple[SlideLabel, ...]` with `group_id = patient_id`, `site = site`.

Helpers shared with `domain/mil.py` (ranking, stratification) are reused by import; if a private helper must be extracted, the extraction is a pure refactor whose output is proven identical by the existing goldens.

### 5.3 Domain: SurGen adapter `domain/dataset_contract.py :: from_cohort`

`from_cohort(manifest: CohortManifest, *, root: str) -> DatasetManifest`:
- eligible records only (others are listed in limitations by count and status);
- `patient_id = group_id`, `site = cohort`, `path = wsi.file_name` under `root`, `sha256 = wsi.sha256` when verified;
- one label field named after `manifest.target.name` (slide level) with the reconciled label as raw value;
- official split = the imported partitions;
- provenance: `cohort_ref`, `cohort_digest`, the decision ids, and the label-authority decision;
- `format = zeiss-czi` taken from a parameter (the cohort does not record formats), never guessed from the file extension.

It reads a manifest; it writes nothing under `projects/cohorts/`.

### 5.4 Application: `application/dataset_service.py` (new)

- `validate(dataset, *, check_files: bool, roots) -> DatasetReport`: structural validation (domain), then, with `check_files`, for each slide: the file exists under its bound root, the content-detected format equals the declared format (reader registry probe; header only, no pixel read), and the reader allow-list status (SUPPORTED / UNVERIFIED / UNSUPPORTED) per format, from a small table in the service mirroring the capability matrix. SHA-256 verification reuses the WSI inventory path when requested.
- `bind(...)` → `BoundDataset`.
- `slide_list(bound, roots) -> rows` (`image_id,source,sha256`); refuses slides without a SHA-256.
- `label_table(bound, stores: Mapping[image_id, store_id]) -> rows` in the `mil_config` `LABEL_COLUMNS` format.
- `split_table(bound) -> rows` (`slide_id,partition`).

### 5.5 Infrastructure and CLI

- `infrastructure/dataset_sources.py`: `load_dataset(dir) -> DatasetManifest` (YAML + CSV, unknown keys/columns refused, `slides_sha256` verified before parsing), `load_binding(path)`, `write_dataset(dir, manifest)` and `write_bound(dir, bound)` via `write_once`.
- `cli.py :: dataset_main` → `pathology-ai-dataset`:
  - `validate --dataset DIR [--root NAME=PATH]… [--check-files] [--verify-checksums]`
  - `describe --dataset DIR` (counts by patient, partition, tissue, raw label value)
  - `bind --dataset DIR --binding FILE --out DIR`
  - `from-cohort --manifest FILE --root NAME --format CODE --out DIR`
  - `slide-list --bound DIR --root NAME=PATH… --out FILE`
  - JSON on stdout; non-zero exit with the error code on refusal.
- `pyproject.toml`: one new `[project.scripts]` entry.

### 5.6 Errors (`domain/errors.py`, additive)

`DatasetContractError` (`DATASET_CONTRACT`), `LabelMappingError` (`LABEL_MAPPING`), `PatientIdentityError` (`PATIENT_IDENTITY`), `PatientLabelInheritanceError` (`PATIENT_LABEL_INHERITANCE`), `DatasetFormatError` (`DATASET_FORMAT`). Leakage reuses `GroupLeakageError`; split errors reuse `SplitError`.

## 6. Tests

All fixtures synthetic, generated in `tmp_path`, or the existing opt-in real fixtures.

| File | Covers |
|---|---|
| `tests/unit/test_dataset_contract.py` | Every rule of §5.1; `lowercase@1` collisions and `:`; path traversal; patient spanning official partitions; patient-level field disagreement; `slide_is_patient` limitation; digest independent of root paths and row order |
| `tests/unit/test_task_binding.py` | Mapping, exclusions, missing-label policies, filters, inheritance; unmapped values listed; binary and multiclass; two bindings over one dataset give different, deterministic digests |
| `tests/unit/test_hybrid_split.py` | Official test byte-identical; validation patient-disjoint and stratified; deterministic across runs; refused without official train/test; `external@1` and `group-stratified@1` paths unchanged |
| `tests/contract/test_dataset_documents.py` | Write-once; edited document refused; pinned `slides_sha256` mismatch refused before parsing; unknown keys and columns refused |
| `tests/integration/test_dataset_onboarding.py` | Synthetic dataset (several slides per patient, two tissues, official train/test) → bind (binary and multiclass) → synthetic stores (`tests/mil_support`) → `MILDatasetService.build` → `import_split` / `generate_split` → CPU v1 training of a tiny model → evaluation. Two projects' outputs in separate directories do not interfere |
| `tests/integration/test_dataset_formats.py` | `validate --check-files` on Gen-CZI (always) and F-CZI-01 / F-SVS-01 (opt-in); declared/detected mismatch refused; an unsupported vendor reported with its status |
| `tests/integration/test_surgen_dataset_adapter.py` | Adapter over the committed SurGen manifest v1 (read-only): eligible counts and official split equal the manifest's; then the C2-bound files hash exactly as at Step 0 |

## 7. Documentation

- `.claude/architecture/010-dataset-contract.md`: field reference, examples (binary, multiclass, `slide_is_patient`, hybrid split), error codes.
- `.claude/reports/010-001-multi-tissue-foundation.md`: implementation report with Step 0 and final counts, goldens, C2 hashes, deviations.

## 8. Acceptance criteria (G10-DATASET)

| ID | Criterion |
|---|---|
| A1 | A synthetic dataset with several slides per patient is validated, bound to a binary and to a multiclass task, and trained/evaluated on CPU (v1) with no code change between the two |
| A2 | No patient appears in two partitions under any strategy; a leaking official split is refused, not repaired |
| A3 | The official test partition is preserved exactly by `external@1` and `official-test+group-stratified@1` |
| A4 | Missing labels, unmapped raw values, undeclared label fields, missing patient ids, patient-level inheritance without declaration and unsupported formats each fail with their typed error |
| A5 | Dataset, bound-dataset and resulting MIL dataset/split digests are deterministic and independent of root paths |
| A6 | The SurGen adapter reproduces the eligible records and split of manifest v1; every C2-bound file is byte-identical to Step 0 |
| A7 | SPEC-009 goldens reproduce; existing assertions unchanged; default identity version 1; dependency rules pass |
| A8 | Full-suite counts recorded with environment; every new test passes; no new runtime dependency |

## 9. Deliverables

Code: `domain/dataset_contract.py`, `domain/task_binding.py`, `application/dataset_service.py`, `infrastructure/dataset_sources.py`, additive changes to `domain/errors.py`, `cli.py`, `pyproject.toml`. Tests (§6). Documents (§7).

## 10. Stop conditions

Stop and report, without working around it, if:
- an existing golden, digest or C2-bound byte changes;
- a requirement can only be met by changing `cohort/1`, `mil-split/1` or another existing schema;
- the hybrid split cannot be expressed through `import_split` without losing the derivation record.

## 11. Open questions (answer before implementation)

| ID | Question | Recommendation |
|---|---|---|
| Q-D1 | Descriptor format: YAML + CSV (report D-2)? | Yes |
| Q-D2 | Hybrid split: derivation in `bound-dataset/1` + `import_split` (`external@1`), or a new `mil-split/2` naming the strategy? | Bound-dataset record + `external@1`; no new split schema in this unit |
| Q-D3 | Allow `slide_is_patient` (report D-3)? | Yes, declared only, with the fixed limitation |
| Q-D4 | Should `validate --check-files` probe file content (header read through the reader registry), or only check existence? | Probe content; it is cheap and catches mislabelled formats |
| Q-D5 | Format code vocabulary: fixed in the domain, or the registry's codes plus `generic-tiff` declared ahead of 010-003? | Domain vocabulary listing the matrix codes; support status comes from the service |
| Q-D6 | Should the SurGen adapter be exercised against the committed manifest v1 in the default suite (read-only), or opt-in? | Default suite: the manifest is committed and the test is read-only |

## 12. Resolutions (2026-12-06, from the approved architecture decisions)

| ID | Resolution | Basis |
|---|---|---|
| Q-D1 | YAML descriptor + CSV table | D-2 (approved as recommended) |
| Q-D2 | Hybrid derivation recorded in `bound-dataset/1`; assignment enters SPEC-007 through `import_split` (`external@1`); no `mil-split/2` | ADR-010A D5; ADR-009C D1 (existing split digests unchanged) |
| Q-D3 | `slide_is_patient` allowed only when declared, with the fixed limitation | D-3 |
| Q-D4 | `validate --check-files` probes content through the reader registry (header-level probe; no pixel decoded) | Recommendation; no conflicting decision |
| Q-D5 | **Changed from the recommendation:** the format vocabulary and support statuses live in `infrastructure/format_support.py` and are injected; the domain checks only the form of a code. The existing architecture rule `test_core_has_no_hardcoded_dataset_vendor_model_or_target` forbids format and vendor names in `domain`, `ports` and `application` | Existing architecture rule (ADR-002 / SPEC-002) |
| Q-D6 | The SurGen adapter test runs in the default suite, read-only, against the committed manifest v1 | Recommendation; manifest is committed |

## 13. Implementation review (2026-12-07)

**Deviations.**

| # | Decision | Conditions |
|---|---|---|
| I-1 Format vocabulary in `infrastructure/format_support.py`, injected | **Approved** | Format and vendor knowledge stays in infrastructure; dependency rules unchanged |
| I-2 Slides without a class bind as SPEC-007 `unlabeled` | **Approved with conditions** | SPEC-007 semantics preserved. Missing raw labels, explicit task exclusions, valid labels withheld from training and unmapped/unrecognised values stay distinct and survive serialization (reference §2); unknown values fail closed. Met: the bound record keeps the reason and raw value; `excluded` is never produced by a binding and is refused in a bound document; official-test slides that lose their class are counted per reason |

**Conditions C-D1 … C-D5** (issued with G10-ARCHITECTURE; recorded 2026-12-07; full text SPEC-010 §18):

| ID | Scope in this unit | Result |
|---|---|---|
| C-D1 Execution and release boundaries | CPU only; no CUDA path, inventory or grant change; F-B7, F-10-1 untouched | Met |
| C-D2 Slide identity | `namespaced@1` added (ADR-010A D6); `lowercase@1` kept for SurGen; `ImageId` grammar unchanged | Met after correction |
| C-D3 Dataset and task independence | Two distinct bindings over identical encoder inputs give the same slide batch and reuse the same verified stores | Met; tests added |
| C-D4 Researcher isolation | Nothing centralized introduced; requirements for 010-002 / 010-004 recorded (ADR-010B D9) | Met (recorded) |
| C-D5 Scientific integrity | `patient_identity` and `metric_unit` in the bound derivation; both `slide_is_patient` limitations mandatory in `bound-dataset/1`; SPEC-007 labels point at it | Met within the unit; propagation into experiments and reports assigned to 010-002 |

**Minimum corrections made in this unit:** `ImageIdRule.NAMESPACED_V1` and `image_id_for(…, namespace)` (`domain/dataset_contract.py`, loader in `infrastructure/dataset_sources.py`); official-test accounting, `metric_unit`, `patient_identity` and the mandatory `slide_is_patient` limitations (`domain/task_binding.py`). No existing schema, digest or identity changed; the default identity version is 1.

**STOP after the report for review at G10-DATASET.**
