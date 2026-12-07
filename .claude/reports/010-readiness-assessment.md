# Report: SPEC-010 Readiness Assessment — Multi-Tissue Dataset Onboarding and Generic Training

**Date:** 2026-12-06
**Baseline:** `main` at `c8aa285fb1f17e7d5d3d35d0f2a3a5f9036beeb3` (clean tree), **accepted as the current published baseline** (review 2026-12-06, SPEC-009 §12 P-1)
**Scope:** architecture assessment and planning only. No production code changed. No dataset, checkpoint or WSI downloaded. No AGDX inventory, deployment or hardware validation. No NVIDIA workload. No SurGen retraining. Nothing committed or pushed.
**State carried forward:** SPEC-009 Units 001–004 approved; Unit 005-A approved and published; Units 005-B and 005-C **deferred until the researcher deployment phase** (AGDX inventory is not a prerequisite for SPEC-010/011); F-B7 a mandatory correction before hardware certification; **G9-GPU-VALIDATION: PENDING**; C2 paused (2/5 pinned); Phase D unstarted; default identity version 1.
**Related:** `.claude/specs/010-multi-tissue-dataset-onboarding.md`, `.claude/prompts/010-001-multi-tissue-foundation.md`, `.claude/adr/010A-canonical-dataset-contract.md`, `.claude/adr/010B-independent-researcher-instances.md`

> Deferring hardware certification does not certify NVIDIA execution. Every statement about AGDX in this report is **UNVERIFIED** unless it cites code in this repository.

---

## 0. Summary

1. **The core is already largely generic.** Cohort reconciliation, MIL datasets, group-aware splits, embedding compatibility, MIL architectures, binary and multiclass training, metrics, storage safety, identities and orchestration contain no SurGen knowledge. SurGen lives in configuration (`projects/cohorts/surgen-msi/`), one blocked UNI preprocessing profile, and the C2 operator scripts.
2. **What is missing is the researcher-facing layer between "a folder of WSIs plus a table" and the existing contracts.** No canonical, task-agnostic dataset manifest exists. Labels are bound to a task too early (cohort manifest = one target). There is no split strategy that preserves an official test set while generating validation. The slide-id → image-id mapping is unspecified. There is no project contract that composes dataset, task, pipeline, encoder, MIL and resources.
3. **Format coverage is the largest onboarding gap.** Only Zeiss CZI and one small single-level Aperio SVS are tested. CAMELYON16/17 and PANDA (generic pyramidal TIFF) are refused by the reader allow-list today. TCGA and CPTAC SVS (multi-level, partly JPEG 2000) are claimed by detection but untested.
4. **Task coverage.** Binary and multiclass are implemented end to end. Multilabel exists only as a `TaskType` enum member and is refused by `MILTask`. Ordinal classification does not exist.
5. **The decisive constraint is not in SPEC-010.** Production CUDA is prohibited (SPEC-009 N-6). New v1 CUDA execution is refused (Q-N6). v2 is engineering-only (N-5). Orchestrated extraction requires v2. So **today the only scientific execution path is identity v1 on CPU (plus v1 MPS embedding, which AGDX does not have)**. A researcher on an AGDX NVIDIA notebook can validate datasets and train MIL on precomputed embeddings on CPU, but cannot produce scientific foundation-model embeddings at cohort scale. SPEC-010 can and should be built now. **A GPU researcher release depends on G9-GPU-VALIDATION and a separate scientific-CUDA authorization** (§12, D-1).
6. **Notebook execution conflicts with two SPEC-009 deployment assumptions:** the operator-provisioned shared lock namespace (O-G2) and local POSIX storage for ledgers, stores and locks. ADR-010B proposes the "independent researcher instance" model that needs neither, and lists what it cannot protect against.

---

## 1. Existing architecture assessment

The layering of ADR-001/002 holds: `domain` (pure contracts) ← `ports` ← `application` ← `infrastructure` / `plugins` ← `bootstrap` / `cli` / `presentation`, enforced by `tests/architecture/test_dependency_rules.py`. Configuration is declarative YAML with strict unknown-key refusal (`infrastructure/config.py`, `mil_config.py`, `cohort_sources.py`). Every durable artifact is write-once, content-addressed and verified on read.

Three parallel "dataset" notions exist. Each was designed for a different stage:

| Notion | Location | Purpose | Fit for researcher onboarding |
|---|---|---|---|
| `DatasetDefinition` / `DatasetVersion` / `Label` | `domain/dataset.py`, in-memory registries | SPEC-001 Analysis API demonstration | No: in-memory, single label value, no patient |
| `CohortManifest` (`pathology-ai.cohort/1`) | `domain/cohort.py`, `infrastructure/cohort_sources.py` | SPEC-008 multi-source label reconciliation with an owner decision ledger | Partly: generic and auditable, but bound to one target, external split only, CSV-only sources, identity by one regex |
| `MILDatasetManifest` (`pathology-ai.mil-dataset/1`) | `domain/mil.py`, `application/mil_dataset.py` | SPEC-007 labelled bags over verified embedding stores | Yes for training, but it starts after embeddings exist and expects a hand-written `labels.csv` with `store_id` |

Two "project" notions exist:

| Notion | Location | Fit |
|---|---|---|
| `ProjectDefinition` | `domain/project.py`, `application/project_service.py`, `projects/patologia/**/project.yaml` | SPEC-001 binding of dataset/task/pipeline/models for the synthetic Analysis API. It does not reach MIL training, cohorts or orchestration |
| MIL experiment config | `infrastructure/mil_config.py` (`mil-experiment-config/1`, `/2`) | One experiment: task, label table, split, model, training. It does not describe the dataset, the extraction or resources |

**Conclusion:** the contracts a researcher needs exist as separate stages connected by manual glue (hand-written label tables, store ids, slide lists). SPEC-010 adds the missing canonical dataset contract and the project contract that connects the stages. It does not replace them.

### 1.1 Capability matrix

"Keep" means the component already satisfies the requirement and is not redesigned.

| Area | Existing capability | Location | Current limitations | Required changes | Unit | Acceptance criteria |
|---|---|---|---|---|---|---|
| Domain models | Typed, frozen contracts; layered packages | `domain/` | Three dataset notions, two project notions (§1) | Add `dataset/1` and `research-project/1`; keep the others | 010-001, 010-002 | Dependency rules pass; no existing type changed |
| Dataset contracts | `cohort/1` (reconciliation), `mil-dataset/1` (bags) | `domain/cohort.py`, `domain/mil.py` | No task-agnostic dataset; cohort bound to one target and external split | `dataset/1` + task binding; `cohort/1` → `dataset/1` adapter | 010-001 | SurGen v1 manifest byte-identical; adapter output deterministic |
| WSI readers | Reader port, content detection, capability gate; CZI, single-level SVS | `plugins/imaging/**`, `application/imaging_service.py` | `generic-tiff` refused; multi-level / JPEG 2000 SVS untested | Allow-list per tested fixture; conformance rows | 010-003 | Conformance suite passes on each new fixture; matrix updated |
| Dataset manifests | Write-once `{"body","digest"}` documents | `infrastructure/mil_artifacts.py` | No researcher manifest | `dataset/1` loader + builder reusing `write_once` | 010-001 | Edited document fails digest; paths absent from digests |
| Label management | Label status, source, version; reconciliation; raw→class `vocabulary` per source | `domain/mil.py` `SlideLabel`, `cohort_sources.py` | Single label value per slide; mapping only inside `cohort/1` | Several raw label fields in `dataset/1`; mapping, exclusions, missing-label policy in the task binding | 010-001 | Unmapped value, empty cell and undeclared field each refused with a typed error |
| Patient identifiers | `group_id` required for supervised records | `domain/mil.py` | Never derived from a researcher table; no explicit "no patient id" mode | `patient_id` column; `slide_is_patient` declared mode with limitation | 010-001 | Missing patient id refused; limitation present in every downstream document |
| Dataset splits | `group-stratified@1`, `external@1`, `GROUP_LEAKAGE` | `domain/mil.py` | No official-test-preserving hybrid | `official-test+group-stratified@1` | 010-001 | Official test byte-identical; patient disjointness; deterministic digest |
| Preprocessing | Tissue detection, validity policy, declared pipelines with overrides | `plugins/preprocessing/**`, `pipelines/*.yaml` | Parameters only via pipeline files and CLI overrides | Project declares pipeline ref + overrides; recorded in identities (existing) | 010-002 | Override changes the plan digest; unknown key refused |
| Patch extraction | Target spacing, tolerance, budgets, fail-closed selection | `domain/patching.py` | Spacing metadata per format unverified | Per-format spacing conformance | 010-003 | Missing spacing refused, never defaulted |
| Encoder plugins | UNI, fixture, reference; declared input contracts; local checkpoints only | `plugins/models/**` | Only UNI is a real encoder | None for R1 (new encoders are plugins, out of scope) | — | Keep |
| Embedding stores | Content-addressed, resumable, single writer | `infrastructure/embedding_store.py` | Local POSIX only | Project-scoped store roots; read-only cache root | 010-002 | Reuse only by verified compatibility key |
| MIL architectures | `mean-pooling@1`, `attention-mil@1` | `plugins/mil/` | — | Keep | — | Keep |
| Classification heads | Derived from `MILTask.num_outputs` | `domain/mil.py` | Binary and multiclass only | Multilabel later | 010-005 | — |
| Loss functions | `loss_for(task)`: BCE / CE; optional class weighting | `domain/mil_training.py` | No multilabel or ordinal loss | Later units | 010-005/006 | — |
| Evaluation metrics | Binary and multiclass reports; undefined values explicit | `domain/metrics.py` | No QWK, no per-label metrics, no patient-level metrics | Later units | 010-005/006 | — |
| Experiment configurations | `mil-experiment-config/1`, `/2`; strict keys | `infrastructure/mil_config.py` | Expects a hand-written label table and a path to it | Generated label/split tables from the project; config referenced or embedded by the project | 010-002 | Project-generated config loads through the existing loader unchanged |
| Artifact identities | v1 default, v2 domain-separated, experiment identity, checkpoint ids | `domain/embedding.py`, `domain/mil_training.py`, `domain/execution.py` | Image id grammar stricter than slide ids | Explicit slide→image id rule | 010-001 | Collision refused; goldens reproduce |
| Orchestration | Local supervisor, ledgers, device locks, admission | `infrastructure/supervisor.py` and others | v2 only; shared namespace assumed for multi-user (O-G2); local filesystem required | Independent-instance defaults; preflight | 010-004 | Private namespace inside the instance; refusals on network work roots |
| CLI entry points | `pathology-ai-{preprocess,embed,mil,cohort,orchestrate}` | `cli.py` | Stage-by-stage; manual glue | `pathology-ai-dataset`, `pathology-ai-project` | 010-001, 010-002 | JSON output; non-zero exit on refusal |
| Dependency boundaries | Optional extras (`czi`, `openslide`, `embedding`); base install imports none | `pyproject.toml` | `tifffile` absent (D-5) | Possibly a dev-only dependency | 010-003 | Base wheel still imports no backend |

---

## 2. SurGen-specific coupling

Searched: `surgen`, `SR386`, `SR1482`, `MSI`, `msi` across `domain`, `ports`, `application`, `infrastructure`, `plugins`, `bootstrap.py`, `cli.py`.

| Coupling | Location | Severity | Action |
|---|---|---|---|
| SurGen cohort config, manifests, inventory, pilot, C2 binding and scripts | `projects/cohorts/surgen-msi/**` | None (configuration, outside the core) | Keep. **C2-bound; do not modify** (11 files in `c2-binding.json`) |
| `uni-legacy-surgen@1` preprocessing profile (BLOCKED) | `plugins/models/uni.py:116` | Low: a named, blocked compatibility profile | Keep. Not offered to researchers |
| SurGen-shaped slide policy (`included_slide_indices`) | `domain/cohort.py:194` | Low: generic in code, but presumes a "slide index" field in every identifier grammar | Do not change `cohort/1`. The new dataset contract does not need a slide index |
| Identity grammar requires a slide field and a regex | `infrastructure/cohort_sources.py:112` | Medium for researchers: a regex per dataset is a barrier | The dataset contract takes explicit `slide_id` and `patient_id` columns instead |
| Cohort split is imported only (`external@1`); a record without a partition is `pending_review` | `domain/cohort.py:208`, `:894` | High for unsplit datasets (TCGA, CPTAC, custom) | Not changed. Splits move to the task binding (§5.4) |
| Cohort target is single, binary-oriented (`positive_class`) | `domain/cohort.py:163` | Medium: one manifest per task | Keep for SPEC-008. The dataset contract is task-agnostic |
| Real-WSI fixtures F-CZI-01 (a SurGen-archive slide, Q-V18) and F-SVS-01 | tests, env vars | Low | Keep. New formats need their own fixtures (D-5) |

**No SurGen knowledge in `domain`, `application`, `infrastructure` or `plugins` logic** apart from the blocked profile. The SPEC-008 claim "the generic reconciliation code knows nothing about SurGen" holds.

---

## 3. Generic capabilities already implemented

| Capability | Location | Evidence |
|---|---|---|
| Format-agnostic reader port, content detection, capability gate | `ports`, `application/imaging_service.py`, `plugins/imaging/**` | SPEC-003 conformance suite |
| Tissue detection, patch planning by target spacing, bounded extraction | `domain/patching.py`, `plugins/preprocessing/**`, `pipelines/wsi-tissue-patch-extraction.v1.yaml` | SPEC-004; parameters are pipeline config with per-run overrides |
| Encoder plugins with declared input contracts and transform chains | `domain/embedding.py`, `plugins/models/{uni,fixture,checkpoints}.py` | SPEC-005/006; mismatches fail closed (`RESOLUTION_MISMATCH`, `CHANNEL_ORDER_MISMATCH`) |
| Durable, resumable, single-writer embedding stores, content-addressed store ids | `infrastructure/embedding_store.py`, `domain/embedding.py:836` | SPEC-005, SPEC-009 Unit 001 |
| Embedding compatibility policies (`exact@1`, `exact-any-device@1`, `exact@2`) | `domain/mil.py` | Equal dimensions never imply compatibility |
| Labelled MIL datasets with label status (eligible / excluded / unlabeled) and group ids | `domain/mil.py` | `SlideLabel`, `MILDatasetManifest` |
| Group-disjoint splits: generated (`group-stratified@1`) or imported (`external@1`), `GROUP_LEAKAGE` | `domain/mil.py:630–` | Deterministic SHA-256 ranks |
| Multi-source label reconciliation with decision ledger, conflicts, duplicates, missing WSI | `domain/cohort.py` | SPEC-008 |
| WSI inventory with full-file SHA-256 | `domain/wsi_inventory.py`, `infrastructure/wsi_inventory.py` | SPEC-008 |
| MIL architectures `mean-pooling@1`, `attention-mil@1`, any feature dimension | `plugins/mil/` | Registry via `MILModelFactory` |
| Binary (BCE, one logit) and multiclass (CE, one logit per class) heads and losses, derived from the task | `domain/mil_training.py:163` (`loss_for`), `MILTask.num_outputs` | Recorded in the experiment identity |
| Slide metrics: confusion, accuracy, balanced accuracy, P/R/F1, AUROC, AUPRC; undefined values explicit | `domain/metrics.py` | SPEC-007 §9 |
| Validation-only model selection, early stopping, write-once checkpoints and predictions | `application/mil_training.py`, `infrastructure/mil_artifacts.py` | SPEC-007, SPEC-009 Unit 001 |
| v2 identities, strict FP32 numerics, execution profiles | `domain/execution.py`, `plugins/models/numerics.py` | SPEC-009 Units 002–003 (engineering-only, N-5) |
| Local multi-worker orchestration, `CUDA_VISIBLE_DEVICES` honoured, device locks, disk admission | `infrastructure/{supervisor,gpu_inventory,storage_pools}.py` | SPEC-009 Unit 004 (v2 only) |
| Generic slide list for extraction (`image_id,source,sha256[,scene,max_patches]`) | `domain/orchestration.py:517` | No cohort-specific column |

---

## 4. Missing capabilities

| # | Missing capability | Why it matters |
|---|---|---|
| M1 | A canonical, task-agnostic **dataset manifest** (slides, patients, files, formats, tissue, several raw label fields, official split, provenance, checksums, annotations) | Researchers have one table, not reconciliation sources. One dataset serves several tasks |
| M2 | An explicit, injective **slide_id → image_id** rule | `ImageId` is lowercase `[a-z0-9._-]`; slide ids allow upper case and `:` (`domain/ids.py:16` vs `domain/mil.py:65`). Today the mapping is implicit per script |
| M3 | A **task binding**: target field, raw-value → class mapping, explicit exclusions, label inheritance across slides of a patient | Prevents silent label inference. Today `cohort/1` handles this only for one target with regex identities |
| M4 | A **hybrid split**: preserve the official test partition, generate validation inside the official training partition, group-disjoint | CAMELYON16 has train/test only; the framework needs a validation partition (`SplitFractions` requires validation > 0) |
| M5 | **Dataset → stage generators**: orchestration slide list, MIL label table with store ids, split table | Removes the manual glue between stages |
| M6 | A **research project contract** (`research-project/1`) composing dataset, task, pipeline + overrides, encoder, MIL, training, metrics, resources and an artifact root | Required by SPEC-011 `make` targets |
| M7 | **Project artifact isolation**: per-project roots, project-qualified experiment names, refusal to write outside the root | Projects must not overwrite each other |
| M8 | **Format coverage**: generic pyramidal TIFF (OpenSlide `generic-tiff`), multi-level and JPEG 2000 Aperio SVS | CAMELYON, PANDA, TCGA, CPTAC |
| M9 | **Notebook execution profile**: private per-instance lock namespace, local-storage preflight, no reliance on `/var/tmp` defaults | ADR-010B |
| M10 | **Multilabel** MIL (task, sigmoid head, per-label BCE, per-label metrics, label table with several values) | Requested; not needed for any listed dataset's primary endpoint |
| M11 | **Ordinal** classification (ISUP) with ordinal metrics (quadratic weighted kappa) | PANDA's primary endpoint |
| M12 | **Patient-level aggregation** of slide predictions | CAMELYON17 pN stage, patient-level TCGA labels |
| M13 | A **Makefile** | SPEC-011 (not now) |
| M14 | Annotation references (stored, not consumed) | CAMELYON XML, PANDA masks; future localisation work |

---

## 5. Proposed canonical dataset contract

Detail: ADR-010A. Summary:

### 5.1 Layering

```text
dataset/1 (facts, task-agnostic)  ──task binding (project)──▶  labels + split  ──▶ mil-dataset/1, mil-split/1
     ▲                                                                ▲
cohort/1 ──adapter (read-only)──┘                               slide list ──▶ extraction (stores)
```

- **`pathology-ai.dataset/1`** records facts: what slides exist, which patient each belongs to, where the file is (by named root), its declared format and checksum, tissue metadata, *raw* label values in named fields, the official split if any, provenance and licence. It never names a class vocabulary or a task.
- **The task binding** (in the project) interprets those facts for one task. It is the only place where a raw value becomes a class.
- **`cohort/1` is not changed** and stays the SPEC-008 reconciliation format. A read-only adapter converts an eligible-only view of a cohort manifest into `dataset/1`, so SurGen is supported without rebuilding or altering any SurGen artifact.

### 5.2 Files

A dataset is a directory with a descriptor and a table:

```yaml
# dataset.yaml
schema: pathology-ai.dataset/1
dataset_id: camelyon16           # token
version: "1"
display_name: CAMELYON16 (researcher copy)
provenance:
  source: "<where the copy came from>"
  license: "<licence identifier or text reference>"
  access_terms: "<data use agreement reference>"
  retrieved_on: 2026-12-01
roots: [wsi]                     # named roots; bound to paths at run time, never stored
slides: slides.csv
slides_sha256: <sha256 of slides.csv>
label_fields:
  tumor_status: {kind: categorical, level: slide, description: "metastasis present"}
official_split:
  present: true
  partitions: {train: train, test: test}   # source name -> canonical partition
patient_identity: declared        # declared | slide_is_patient (explicit, with limitation)
image_id_rule: lowercase@1        # injective; collisions fail
limitations: []
```

```text
slides.csv
slide_id,patient_id,root,path,format,sha256,tissue,specimen,site,label.tumor_status,official_partition,annotation.path,annotation.sha256,annotation.format
```

### 5.3 Rules (enforced at load)

| Rule | Behaviour |
|---|---|
| `slide_id` unique, token grammar of `domain/mil.py` | Duplicate or invalid: refused |
| `patient_id` required when `patient_identity: declared` | Missing: refused. **Never inferred** from file names or slide ids |
| `patient_identity: slide_is_patient` | Allowed only when declared. It sets `patient_id = slide_id` and adds a fixed limitation ("patient-level leakage cannot be checked") to every downstream manifest and report |
| Several slides per patient | Supported. Leakage checks group by `patient_id` |
| `path` is relative to a declared root; no `..`, no absolute paths | Refused otherwise. Paths never enter a digest |
| `format` is declared and checked against content detection | Mismatch or unknown format: refused with the reader capability matrix status (§7) |
| `sha256` is optional at authoring and required before extraction | Verified by the existing WSI inventory (full-file SHA-256). A mismatch refuses the slide |
| Label cells: empty = missing (never a class); values are raw strings | `label.<field>` columns must match `label_fields` exactly |
| Official partition | Must be one of the declared source names. A patient with slides in two official partitions is refused (`GROUP_LEAKAGE`); the official split is never repaired |
| Annotation references | Path + SHA-256 + declared format. Stored, verified on request, not consumed in R1 |
| The manifest document | Built write-once as `{"body", "digest"}` like other documents; dataset digest independent of root paths |

### 5.4 Task binding and splits

```yaml
task:
  id: camelyon16-tumor
  version: "1"
  type: binary_classification
  label_field: tumor_status
  classes: [normal, tumor]
  positive_class: tumor
  mapping: {Normal: normal, Tumor: tumor}      # raw -> class; every raw value must be mapped or excluded
  exclude_values: []                           # explicit; an unmapped, unexcluded value fails
  missing_label: refuse                        # refuse | exclude (explicit; never imputed)
  patient_label_inheritance: forbid            # forbid | declared (for patient-level label fields)
split:
  strategy: official-test+group-stratified@1   # or external@1 / group-stratified@1
  seed: 7
  validation_fraction: 0.2                     # drawn from official train, by patient
```

| Strategy | When | Behaviour |
|---|---|---|
| `external@1` (existing) | Official train/validation/test exist | Imported unchanged; leakage refused |
| `group-stratified@1` (existing) | No official split | Generated by patient, stratified by class |
| `official-test+group-stratified@1` (new) | Official train/test only | Official test preserved exactly; validation generated by patient inside official train. The bound-dataset document records the official assignment digest, seed and fraction; the assignment enters SPEC-007 through `import_split` (`external@1`), so `mil-split/1` and its digests are unchanged |

A task whose split strategy contradicts the dataset (for example `group-stratified@1` on a dataset with an official test, without `official_split: ignore` declared and justified) is refused. **Official splits are never silently discarded.**

---

## 6. Proposed scientific-task contract

### 6.1 Support today

| Task type | Domain enum | MIL support | Head / loss | Metrics | Status |
|---|---|---|---|---|---|
| Binary | yes | yes (`MILTask`) | 1 logit, BCE with logits | P/R/F1/AUROC/AUPRC of the positive class, accuracy, balanced accuracy | **Implemented** |
| Multiclass | yes | yes | K logits, cross-entropy | Macro P/R/F1, one-vs-rest AUROC, accuracy, balanced accuracy; AUPRC explicitly undefined | **Implemented** |
| Multilabel | yes (`TaskType`) | **refused** (`domain/mil.py` `MILTask.__post_init__`) | none | none | **Missing** (M10) |
| Ordinal | no | no | none | none | **Missing** (M11) |
| Regression, survival | `REGRESSION` enum only | no | none | none | Out of scope |

### 6.2 What the task determines

The existing derivations are kept and made explicit in the project contract and reports:

| Determined | Binary | Multiclass | Where |
|---|---|---|---|
| Target labels | `label_field` of the dataset | same | task binding (new) |
| Class mapping | `mapping` + `exclude_values` | same | task binding (new) |
| Head | `num_outputs = 1` | `num_outputs = K` | `MILTask.num_outputs` (existing) |
| Loss | `bce-with-logits` | `cross-entropy` | `loss_for` (existing), recorded in the experiment identity |
| Prediction format | `slide-prediction/1`, sigmoid score of the positive class | softmax over K classes | existing |
| Metrics | binary report | macro report | `classification_report` (existing) |

### 6.3 No silent substitution

- A task declares exactly one type. The framework never converts multilabel to several binary tasks, ordinal to multiclass, or multiclass to binary.
- An **ordinal grading endpoint declared as `multiclass_classification` is accepted only as written**: the report states that the task was trained and evaluated as unordered multiclass and that ordinal metrics (e.g. quadratic weighted kappa) were not computed. Requesting `ordinal_classification` in R1 fails with `UNSUPPORTED_TASK`.
- A requested metric that does not exist for the task type is refused (`SELECTABLE_METRICS` already refuses unknown names).

### 6.4 Minimum scope for the first researcher release (R1)

**R1: slide-level binary and multiclass MIL** over `mean-pooling@1` and `attention-mil@1`, with the existing metrics. Multilabel (Unit 010-005) and ordinal (Unit 010-006, needs its own ADR) follow R1. Patient-level aggregation (M12) is an open decision (D-9).

---

## 7. Dataset and image-format compatibility matrix

**Labels:** SUPPORTED (tested here), UNVERIFIED (claimed by an adapter, no fixture), UNSUPPORTED (refused by code today), OUT OF SCOPE. Dataset facts come from public documentation as known to the planner; **none was verified against data in this repository**, and each must be confirmed with the dataset's own documentation before onboarding.

### 7.1 Formats

| Format | Reader today | Status | Needed |
|---|---|---|---|
| Zeiss CZI (JPEG XR, BGR24, single plane) | `czi-pylibczirw` | **SUPPORTED** (F-CZI-01, Gen-CZI) | — |
| Aperio SVS, single level, JPEG | `openslide` (vendor `aperio`) | **SUPPORTED** (F-SVS-01, 2220×2967) | — |
| Aperio SVS, multi-level | `openslide` (claimed) | **UNVERIFIED** (no fixture; 003 matrix §3) | Authorized multi-level fixture (D-5) |
| Aperio SVS, JPEG 2000 (33003/33005) | `openslide` (claimed) | **UNVERIFIED** | Authorized fixture |
| Generic pyramidal TIFF (OpenSlide `generic-tiff`) | refused: vendor not allow-listed (`plugins/imaging/openslide/reader.py:54`) | **UNSUPPORTED** | Allow-list `generic-tiff` with a tested fixture (Unit 010-003) |
| OME-TIFF, tiled non-pyramidal TIFF | none | **UNSUPPORTED** | Only if a target dataset needs it |
| Hamamatsu NDPI, MIRAX, Philips TIFF, Leica SCN | `openslide` detects, adapter refuses | **UNSUPPORTED** | Only with a justified dataset and fixture |
| DICOM WSI | none | **OUT OF SCOPE** (SPEC-003 §13) | A separate decision (CPTAC via IDC) |
| CZI with several C/Z/T planes, non-BGR24 | refused by design | **UNSUPPORTED** | — |

### 7.2 Datasets

| Dataset | Documented format | Reader status | Label shape (documented) | Patient identity | Official split | Onboarding status |
|---|---|---|---|---|---|---|
| **SurGen** (baseline) | CZI | SUPPORTED | Binary MSI/dMMR (`cohort/1`) | Case (`surgen:<cohort>:T<n>`) | Yes, imported (D-5) | **SUPPORTED** via the `cohort/1` → `dataset/1` adapter. Not retrained |
| CAMELYON16 | Generic pyramidal TIFF | UNSUPPORTED | Binary slide-level (tumor / normal) | One slide per patient (to confirm) | Train / test (no validation) | Blocked on Unit 010-003; needs the hybrid split |
| CAMELYON17 | Generic pyramidal TIFF | UNSUPPORTED | Slide-level 4 classes (negative, ITC, micro, macro); patient-level pN stage (5 classes) | Patient = 5 slides (one per lymph node), 5 centres | Train / test; availability of test labels to confirm | Slide-level multiclass after 010-003; pN stage needs patient-level aggregation (D-9) |
| PANDA | Multi-level TIFF | UNSUPPORTED | ISUP grade 0–5 (ordinal), Gleason score; two providers | **No patient id published** | Public training set only | After 010-003, as `slide_is_patient` with its limitation (D-3); ISUP as ordinal needs 010-006, or explicit multiclass (§6.3) |
| TCGA-LUAD / TCGA-LUSC | Aperio SVS (FFPE `DX` and frozen `TS` slides) | UNVERIFIED | Binary subtype from project membership | Patient barcode (first 12 characters of the slide barcode) | None | After multi-level SVS conformance; tissue preparation (FFPE vs frozen) must be a declared field and filter; site-aware splitting is open (D-10) |
| TCGA-KIRC / KIRP / KICH | Aperio SVS | UNVERIFIED | Multiclass subtype (3) | As above | None | As above |
| CPTAC (e.g. LUAD, LSCC, CCRCC) | Aperio SVS (TCIA); DICOM (IDC) | SVS UNVERIFIED; DICOM OUT OF SCOPE | Per-slide tissue type (tumour / normal adjacent) and study endpoints | Case id; several slides per case | None | As TCGA; slide-level tissue type must not be confused with a patient label |
| Custom researcher datasets | Any supported format | Per format | Binary / multiclass in R1 | Declared, or `slide_is_patient` | Optional | Supported when they satisfy `dataset/1` and a SUPPORTED format |

**Spacing metadata.** Patch planning by `target_spacing_um` fails closed when spacing is missing (`MissingSpatialMetadataError`). Whether each dataset's files carry microns-per-pixel metadata readable by the adapter is **UNVERIFIED** and is part of each format's conformance.

**Licences.** Each public dataset has its own terms (several are non-commercial or require a data use agreement). SPEC-008's rule stands: a licence and data-permission record exists before any download. `dataset/1` makes `provenance.license` and `provenance.access_terms` mandatory fields; the framework records them and does not judge them.

---

## 8. Researcher project isolation requirements

Detail: ADR-010B.

| Requirement | Mechanism | Existing / new |
|---|---|---|
| Independent configuration per project | `research-project/1` YAML in the project directory | New (010-002) |
| Project identity | `project_id` token; experiment names, ledgers and reports qualified by it | New |
| Artifact root per project | `<project>/artifacts/{datasets,splits,stores,checkpoints,predictions,runs,reports}` | New layout, existing writers |
| No overwrite of another project's artifacts | Every writer is already write-once and refuses existing content; the project runner additionally refuses an output path outside its own root (resolved, symlinks followed) | Existing + new check |
| Compatible embedding reuse | Store ids are content-addressed (`domain/embedding.py:836`). A project may **read** stores from a declared read-only `embedding_cache` root; reuse is verified by `MILDatasetService.verify` and the compatibility key, never by name | Existing verification; new declaration |
| Several datasets / tissues / tasks at once | Separate projects; nothing global except the optional cache | New layout |
| GPU allocation | Only devices the notebook environment grants: `CUDA_VISIBLE_DEVICES` (existing restriction, `infrastructure/gpu_inventory.py:104`) or an instance-local grant file; otherwise zero GPUs, never all host GPUs (F-10-1). The project declares a device kind and count, never a physical index | Existing restriction; new explicit-grant rule (010-004) |
| Concurrency inside one instance | Existing single-writer locks, ledger and storage admission | Existing |
| Concurrency between researchers | **Not coordinated by the framework** in the independent-instance model. Exclusivity of GPUs and storage quota must come from the notebook environment | Documented limitation |

---

## 9. Notebook execution constraints

AGDX access is through notebooks with a terminal; no SSH. **Every AGDX fact below is UNVERIFIED** (005-B inventory deferred).

| Constraint | Effect on the framework | Proposal |
|---|---|---|
| No administrator privileges | Cannot provision `/var/tmp/pathology-ai/device-locks` as a shared group namespace (O-C4 `shared` mode), cannot install system libraries | Use `private` mode with a per-instance namespace inside the researcher's writable area (`PATHOLOGY_AI_DEVICE_LOCK_DIR=<instance>/locks`). OpenSlide comes from `openslide-bin` wheels; no system package needed |
| No operator-managed lock directory | Cross-researcher GPU and storage-pool coordination (O-G2) is unavailable | Independent instances do not coordinate with each other. Supported only when the notebook environment grants GPUs exclusively, or the researcher accepts sharing without protection (unsupported) |
| Home / data directories may be network or cluster filesystems | Ledgers (SQLite WAL), `flock` locks and embedding stores are refused on NFS, Lustre, GPFS, BeeGFS, CephFS etc. (`infrastructure/filesystems.py:17`) | A project needs a **local** work root (ext4 / XFS). WSI sources must also be local (Q-V16; D-13). If no local work root exists, the configuration is unsupported |
| `overlay` / `tmpfs` / unknown FUSE are accepted by the denylist (finding F-B1) | Container scratch may be ephemeral or memory-backed | `validate` warns on `tmpfs` and `overlay` work roots and requires an explicit acknowledgement; stores on ephemeral storage are lost with the container |
| Notebook sessions may end or be culled | Long extraction and training processes die with the session | Extraction resumes chunk-wise from stores (existing). Interrupted MIL training restarts from the beginning (N-8). Whether background processes survive a notebook disconnect is UNVERIFIED |
| GPUs granted by the environment | Only granted devices may be used; the framework never assumes access to every physical GPU. Today, with `CUDA_VISIBLE_DEVICES` unset, `build_slots(gpus="all")` takes every GPU `nvidia-smi` lists (finding **F-10-1**, §13) | Explicit grant only (`CUDA_VISIBLE_DEVICES` or an instance-local grant file); otherwise zero GPUs (ADR-010B D3, Unit 010-004). **CUDA scientific execution remains prohibited (N-6) until G9-GPU-VALIDATION** |
| MIG / vGPU / container execution | MIG-form `CUDA_VISIBLE_DEVICES` entries are refused by the inventory; MIG, vGPU and containers are outside Unit 005 certification (Q-V12) | UNVERIFIED whether AGDX notebooks are containers or use MIG. If so, the certification scope must be extended when 005-B/005-C resume (D-14) |
| WSI sources on network storage | SPEC-009 Q-V16: sources must be on supported local filesystems; remote sources "revisited in SPEC-010" | Refused by `validate` until D-13 is decided |
| Python and driver stack | Locked torch 2.14.1 Linux wheel needs a CUDA 13 driver (R580+) and compute capability ≥ 7.5 (005-B report) | UNVERIFIED for AGDX. Relevant only once GPU execution is authorized |
| Protected source namespace (`PATHOLOGY_AI_PROTECTED_SOURCES=required`) needs sources owned by another account | A researcher who owns their own data copy cannot satisfy it | In the independent-instance model the researcher is the only writer of their sources; `required` is not set. Source binding still detects in-place writes (Linux `/proc/self/fd`) |

**Execution modes available today, by identity version and device:**

| Mode | Embedding extraction | MIL training | Scientific use |
|---|---|---|---|
| v1, CPU | allowed | allowed | **yes** (the only scientific mode) |
| v1, MPS | allowed | refused (F-1) | not on AGDX |
| v1, CUDA | refused (Q-N6) | refused (Q-N6) | no |
| v2, CPU / MPS | allowed | allowed (`mil-experiment-config/2`) | **engineering-only (N-5)** |
| v2, CUDA | refused without an engineering hardware-validation authorization (I-6) | refused (`V2_DEVICES = cpu, mps`) | **no (N-6)** |
| Orchestrated extraction | v2 only (`cli.py` `_orchestrate_submit`) | v2 MIL jobs | engineering-only |

**Consequence.** On AGDX today, a researcher can onboard and validate a dataset, plan extraction, and train/evaluate MIL **on CPU** from existing v1 stores. Cohort-scale foundation-model extraction on CPU is impractical. **The practical researcher release on AGDX needs G9-GPU-VALIDATION and a scientific-CUDA authorization.** SPEC-010 does not change this; it records it as the release gate G10-RELEASE-GPU.

---

## 10. Proposed implementation units

| Unit | Title | Scope | Depends on | Gate |
|---|---|---|---|---|
| **010-001** | Multi-tissue foundation | `dataset/1` domain contract, loader and validator; slide→image id rule; task binding (mapping, exclusions, missing-label policy, inheritance); split strategy `official-test+group-stratified@1`; generators for slide list, label table and split table; `cohort/1` → `dataset/1` adapter (read-only); CLI `pathology-ai-dataset {validate,describe,bind}`. Synthetic fixtures only | — | G10-DATASET |
| **010-002** | Research project contract | `research-project/1` schema composing dataset, task binding, pipeline + overrides, encoder, MIL experiment, metrics, resources, artifact root, optional embedding cache; project layout and isolation checks; CLI `pathology-ai-project {init,validate,plan,extract,train,evaluate,report}` as the contract SPEC-011 wraps (no Makefile) | 010-001 | G10-PROJECT |
| **010-003** | Format conformance extension | OpenSlide `generic-tiff` allow-listed with a tested fixture; multi-level and JPEG 2000 SVS conformance; spacing-metadata checks; capability matrix updated | Fixture decision D-5 | G10-FORMATS |
| **010-004** | Independent instance execution | Per-instance lock namespace default; work-root and source filesystem preflight (local required; `tmpfs`/`overlay` acknowledged); **explicit GPU grant (F-10-1): no `all` fallback, requested count ≤ granted set**; unsupported-configuration refusals; notebook prerequisites document. Does **not** touch the hardware harness (F-B7) | 010-002 | G10-INSTANCE |
| **010-005** | Multilabel MIL (post-R1) | `MILTask` multilabel, sigmoid head, per-label BCE, label table with several values, per-label and macro metrics, prediction schema version | 010-001 | G10-MULTILABEL |
| **010-006** | Ordinal classification (post-R1) | ADR first (ordinal head and loss choice, QWK and ordinal metrics); then implementation | ADR | G10-ORDINAL |

R1 = 010-001 … 010-004. Recommended order: 010-001 → 010-002 → 010-004, with 010-003 in parallel once D-5 is decided.

---

## 11. Acceptance criteria and architecture gates

### 11.1 Gates

| Gate | Opens when | Status |
|---|---|---|
| **G10-ARCHITECTURE** | This report, SPEC-010, ADR-010A/B reviewed; D-1 … D-15 decided | **PENDING** |
| G10-DATASET | 010-001 accepted | PENDING |
| G10-PROJECT | 010-002 accepted | PENDING |
| G10-FORMATS | 010-003 accepted, per format | PENDING |
| G10-INSTANCE | 010-004 accepted | PENDING |
| **G10-RELEASE-CPU** | G10-DATASET, -PROJECT, -INSTANCE; at least one non-CZI format SUPPORTED | PENDING |
| **G10-RELEASE-GPU** | G10-RELEASE-CPU **and** F-B7 corrected **and** 005-B/005-C completed in the researcher deployment phase (with a certification scope covering the notebook environment, D-14) **and** G9-GPU-VALIDATION **and** a scientific-CUDA authorization (N-6) | PENDING; outside SPEC-010's control |

### 11.2 Cross-cutting acceptance (every unit)

- SurGen regression: the `cohort/1` v1 manifest rebuild (opt-in), split, reconciliation table and every C2-bound file are byte-identical (`c2-binding.json`, 11 files).
- `tests/fixtures/spec009/goldens-v1.json`, `goldens-v2.json`, `goldens-v2-enforced.json` reproduce; storage goldens unchanged.
- Default identity version stays 1. No SPEC-008 protocol value changes.
- Full suite count recorded with its environment, against the 005-A baseline (default 1264 passed / 95 skipped; the count at `c8aa285` is re-measured at Step 0 of 010-001).
- No new runtime dependency without a decision.
- Dependency rules unchanged (`tests/architecture/test_dependency_rules.py`).

### 11.3 Test strategy

All fixtures synthetic or existing authorized local fixtures. No real-cohort training.

| Area | Tests |
|---|---|
| Multiple independent projects | Two projects on one synthetic dataset with different tasks; two projects on different datasets; outputs disjoint; a project pointed at another project's root is refused |
| Different tissue configurations | Synthetic datasets with different `tissue` / `specimen` values and filters; filters are explicit and recorded in the bound dataset digest |
| Different label mappings | Same dataset, two mappings (binary vs multiclass; merged classes); different identities; unmapped raw value refused; explicit exclusion recorded |
| Different WSI formats | Gen-CZI and F-CZI-01/F-SVS-01 (opt-in) through `dataset validate`; format mismatch with declared format refused; an unsupported vendor refused with its matrix status |
| Patient-level split integrity | Generated and hybrid splits never place one patient in two partitions; a crafted leaking official split is refused, not repaired |
| Official split preservation | `external@1` and `official-test+…` keep every official test slide in test, byte-identical assignment digest across runs |
| Missing or invalid labels | Empty cell, unknown raw value, label for an unknown slide, label field not declared: each a typed refusal |
| Unsupported image formats | Declared `ndpi` / unknown extension refused before extraction |
| Binary and multiclass | Synthetic end-to-end through the project CLI on CPU (v1) and v2 CPU engineering mode |
| Artifact isolation | Write-once collisions across projects refused; symlinked artifact root escaping the project refused |
| Reproducibility | Same inputs → identical dataset digest, bound digest, split digest, experiment identity, checkpoint id |
| Compatible embedding reuse | Project B reuses project A's stores read-only when compatibility keys match; a store with a different encoder or input contract is refused; a modified store is detected by `verify` |
| GPU allocation respected | Fake `nvidia-smi` (existing `PATHOLOGY_AI_NVIDIA_SMI`) listing 8 GPUs: with `CUDA_VISIBLE_DEVICES` naming 2, the instance sees 2; with nothing set and no grant file, it sees 0 and a GPU request is refused; a request for more GPUs than granted is refused; a project naming a physical index or UUID is refused. No CUDA is initialised |
| Concurrent independent experiments | Two project runs in separate processes on CPU with separate instance namespaces complete independently; two runs writing the same store id: one writer, the other refused (existing lock) |
| SurGen regression | §11.2 |

---

## 12. Open decisions and recommendations

| ID | Decision | Options | Recommendation |
|---|---|---|---|
| **D-1** | Researcher release on AGDX while G9-GPU-VALIDATION is pending | (a) R1 = CPU scientific only, GPU later; (b) re-prioritise 005-B/005-C as the R1 gate; (c) a researcher "engineering mode" on GPU whose outputs carry the engineering-only limitation | **(a) + plan (b):** build and accept R1 on CPU (G10-RELEASE-CPU), state plainly that cohort-scale extraction needs G10-RELEASE-GPU, and schedule 005-B/005-C as its prerequisite. (c) only as explicitly labelled engineering output, never scientific |
| D-2 | Dataset descriptor format | YAML + CSV; single JSON; Parquet | **YAML descriptor + CSV table** (matches existing loaders; no new dependency) |
| D-3 | Datasets without patient identity (PANDA) | Refuse; allow `slide_is_patient` with limitation | **Allow only when declared**, with a fixed limitation in every manifest and report |
| D-4 | Hybrid split strategy | Add `official-test+group-stratified@1`; require researchers to pre-split | **Add it** (deterministic, records the official assignment digest) |
| D-5 | Fixtures for generic TIFF and multi-level / JPEG 2000 SVS without downloads | Operator-provided authorized local fixtures (env vars, like F-SVS-01); synthetic pyramidal TIFF written at test time (needs `tifffile` as a dev dependency) | **Both:** synthetic generic-TIFF via a dev-only `tifffile` (decision: new dev dependency) for CI, plus authorized real fixtures opt-in. A format is SUPPORTED only with a real fixture |
| D-6 | Multilabel and ordinal in R1 | Include; defer | **Defer both after R1**; ordinal needs ADR first |
| D-7 | Cross-project embedding reuse | None; within one researcher instance; across researchers | **Within one instance**, read-only, verified. Across researchers unsupported in R1 |
| D-8 | Identity version for research projects | v1 default (N-4); v2 opt-in | **v1 default unchanged**; v2 allowed only with its engineering-only limitation |
| D-9 | Patient-level aggregation (CAMELYON17 pN, TCGA patient labels) | R1; later unit | **Later unit**; R1 refuses patient-level label fields in a slide-level task unless `patient_label_inheritance: declared` |
| D-10 | Site / centre-aware splitting (TCGA TSS, CAMELYON17 centres) | Group by patient only; optional site grouping | **Patient grouping mandatory; site-held-out as an optional declared strategy after R1** |
| D-11 | Source namespace protection in independent instances | Require protected sources; detect only | **Detect only** (`required` unset); documented threat model |
| D-12 | `ProjectDefinition` (SPEC-001) vs `research-project/1` | Extend SPEC-001 type; new contract | **New contract**; SPEC-001 type stays for the Analysis API |
| D-13 | Remote (network-filesystem) WSI sources, deferred to SPEC-010 by Q-V16 | Keep local-only; support read-only remote sources with tested source binding | **Keep local-only for R1.** Revisit with evidence from the researcher deployment phase |
| D-14 | Certification scope vs notebook environment (containers, possibly MIG; Q-V12 excludes both) | Certify bare-metal only; extend 005-B/005-C scope to the notebook environment | **Extend the scope when 005-B/005-C resume**, otherwise G9-GPU-VALIDATION would not cover the environment researchers actually use |
| D-15 | Instance GPU grant when `CUDA_VISIBLE_DEVICES` is unset (F-10-1) | Zero GPUs; instance-local grant file; trust `nvidia-smi` | **Zero GPUs unless an explicit grant exists** (environment variable or instance-local file). Never all host GPUs |

---

## 13. Review decisions (2026-12-06) and their effect

| Decision | Effect on SPEC-010 |
|---|---|
| `c8aa285` accepted as the published baseline | All SPEC-010 documents and TASK-010-001 Step 0 measure against it |
| 005-B and 005-C deferred until the researcher deployment phase | No unit of SPEC-010 depends on AGDX facts. They remain UNVERIFIED and are listed as deployment prerequisites, not development prerequisites |
| AGDX inventory is not a prerequisite for SPEC-010 / SPEC-011 development | Every R1 unit is developed and accepted with synthetic fixtures and fake `nvidia-smi` inventories on the engineering host |
| F-B7 is a mandatory correction before hardware certification | Added to G10-RELEASE-GPU (§11.1) and SPEC-009 §12 P-3 |
| F-B7 not resolved in SPEC-010 unless it blocks a framework contract | **Assessed: it does not.** F-B7 is in the hardware-validation harness (`tests/hardware_support.pick`), which researchers never run. The production inventory already honours `CUDA_VISIBLE_DEVICES`. F-B7 stays open |
| Respect the notebook's GPU allocation; never assume all physical GPUs | The production path has one gap, **F-10-1**: `build_slots(gpus="all")` without `CUDA_VISIBLE_DEVICES` selects every GPU on the host. This *is* a SPEC-010 contract (ADR-010B D3) and is fixed in Unit 010-004 for the instance profile only; the operator-deployment behaviour of SPEC-009 is unchanged. It is a separate finding from F-B7, not its resolution |
| Prioritize multi-tissue support, dataset independence and project isolation | Order unchanged: 010-001 → 010-002 → 010-004, 010-003 in parallel |
| G9-GPU-VALIDATION remains PENDING | No change to N-4, N-5, N-6, Q-N6 or I-6 |

Two existing SPEC-009 decisions, re-read for this review, constrain notebooks and are now reflected in ADR-010B:
- **Q-V16:** WSI sources on supported local filesystems; remote sources deferred to SPEC-010 → D-13.
- **Q-V12:** MIG, vGPU and container execution outside Unit 005 certification → D-14.

**STOP for architecture review.**
