# 011 — Researcher Interface Inventory (prepared for SPEC-011)

**Status:** Reconciled inventory of the **implemented** researcher interfaces. Drafted by SPEC-010 Unit 010-004 (TASK-010-004 §10, 2026-12-09); reviewed and reconciled against the code by TASK-010-004-C (C-I5, 2026-12-09). Delivered for the SPEC-011 architecture review and **accepted** (TASK-011-000, 2026-12-10: A20 and C-I5 accepted); reconciled once more by the SPEC-010 documentation closure (TASK-011-000 §2 items 8–11; §13 below). **Not** the implementation of SPEC-011: no Makefile, no student documentation, no new command, no new configuration key.
**Ground truth:** the Unit 010-004 consolidation tree (baseline `bd4a938` + Unit 010-004 + TASK-010-004-C). Every key, enum, default, argument, exit code and refusal code below was read from the code (file named in each section) or observed in an executed test or command; §12 records what was checked and what was corrected relative to the first draft. Where something was **not** executed it says so.
**Audience:** whoever writes SPEC-011 (Makefile targets, `QUICKSTART.md`, `HOWTO.md`, `CONFIGURATION.md`, templates, troubleshooting, notebook instructions; student-facing documents in Portuguese).
**Rule for SPEC-011:** anything listed in §11 ("does not exist") must not be documented to students as existing.

Sources of truth: `infrastructure/research_project_sources.py` (project file), `infrastructure/dataset_sources.py` (dataset descriptor, slide table, task binding, split request), `infrastructure/mil_config.py` (training block), `plugins/mil/__init__.py` (architectures), `pipelines/*.yaml` (stage configuration), `cli.py` (commands, exit codes), `bootstrap.py` (definitions root, checkpoint binding), `infrastructure/project_workspace.py` (layout, ownership, locks, cache), `infrastructure/research_project_service.py` (commands, prerequisites, reuse), `infrastructure/instance.py` and `infrastructure/gpu_grant.py` (instances), `domain/research_project.py` (identities, status), `domain/errors.py` (refusal codes), `infrastructure/format_support.py` (formats).

---

## 1. Repository structure

| Area | Location | Responsibility |
|---|---|---|
| Domain | `domain/` | Pure contracts and rules: identifiers (`ids.py`), geometry and reading (`geometry.py`, `reading.py`), tissue and patching (`tissue.py`, `patching.py`), manifests (`manifest.py`), embeddings and store identities (`embedding.py`), MIL tasks, datasets, splits, compatibility (`mil.py`), training (`mil_training.py`), metrics (`metrics.py`), dataset contract (`dataset_contract.py`), task binding and splits (`task_binding.py`), research projects, identities, status, reports (`research_project.py`), orchestration values incl. `StorageReserve` (`orchestration.py`), errors with codes (`errors.py`), plus earlier SPEC-001…008 modules (`pipeline.py`, `cohort.py`, `wsi_inventory.py`, …). No I/O, no format or vendor names (architecture test) |
| Ports | `ports/__init__.py` | Protocols between layers (image backends and `SourceProbe`, readers, encoders, embedding stores, MIL model factory, …) and the variant-evidence vocabulary (Unit 010-003, F-7) |
| Application services | `application/` | Use cases over ports: `imaging_service.py`, `preprocessing_service.py`, `embedding_service.py`, `dataset_service.py` (validation, file checks, variant eligibility, label/split tables), `mil_dataset.py`, `mil_training.py`, `runner.py` (pipeline runner), and earlier services (`cohort_service.py`, `wsi_inventory_service.py`, `project_service.py` = SPEC-001 projects, `analysis_service.py`, `model_operations.py`, `registries.py`, `version.py`) |
| Infrastructure | `infrastructure/` | Files, YAML, locks, stores: `config.py` (pipelines), `dataset_sources.py`, `research_project_sources.py`, `research_project_service.py` (project commands), `project_workspace.py` (layout, ownership, locks, cache provider, extraction-index store check), `embedding_store.py`, `mil_config.py`, `mil_artifacts.py`, `format_support.py`, `source_binding.py`, `instance.py` (instance root, storage preflight), `gpu_grant.py` (instance GPU grants), SPEC-009 orchestration (`supervisor.py`, `worker*.py`, `gpu_inventory.py`, `filesystems.py`, `storage_pools.py`, `reconciliation.py`, …) |
| Imaging plugins | `plugins/imaging/czi/` (`zeiss-czi`), `plugins/imaging/openslide/` (`aperio-svs`, `generic-tiff`; `tiff_structure.py` gate), `plugins/imaging/common.py` | Reader adapters; untested variants are refused |
| Preprocessing plugins | `plugins/preprocessing/` (`detection.py`, `operations.py`, `arrays.py`) | Tissue detection (`saturation_otsu`), patch planning and extraction operations |
| Encoder plugins | `plugins/models/` (`uni.py`, `fixture.py`/`fixture_net.py` = `torch-fixture`, `checkpoints.py`, `torch_runtime.py`, `numerics.py`, …), `plugins/embedding/` (embedding operation, streaming into stores, transforms) | Encoders with declared input contracts; local, digest-verified checkpoints only |
| MIL plugins | `plugins/mil/` | `mean-pooling@1`, `attention-mil@1` (PyTorch) |
| Synthetic plugins | `plugins/synthetic/` | Synthetic images, encoders and MIL bags for tests and demonstrations (engineering only) |
| Pipeline definitions | `pipelines/` | Research-project relevant: `wsi-patch-embedding-fixture.v1.yaml` (synthetic `torch-fixture` encoder; engineering), `wsi-patch-embedding-uni.v1.yaml` (UNI, identity v1), `wsi-patch-embedding-uni.v2.yaml` (identity v2; refused by research projects). Others (`wsi-patch-embedding.v1`, `wsi-tissue-patch-extraction.v1`, `wsi-patch-embed-aggregate.v1`, `wsi-direct-segmentation.v1`, `volume-segmentation-3d.v1`) belong to SPEC-001…006 |
| CLI entry points | `cli.py`, `pyproject.toml` `[project.scripts]` | Researcher path: `pathology-ai-dataset`, `pathology-ai-project`. Stage-level and operator tools: `pathology-ai-preprocess`, `-embed`, `-mil`, `-cohort`, `-orchestrate`, `-imaging-smoke`, `-demo` |
| Composition root | `bootstrap.py` | Definitions root (`--root` / `$PATHOLOGY_AI_ROOT` / source checkout), checkpoint binding (`$PATHOLOGY_AI_CHECKPOINTS`), platform, services, research project service. Imports the SPEC-009 supervisor and worker modules at module level (§6.4) |
| Projects directory | `projects/` | `research-examples/synthetic-{binary,multiclass}/research-project.yaml` (the only research-project examples; inputs generated by `python -m tests.project_support <example> <dir>`), `cohorts/surgen-msi/` (SurGen baseline, C2-bound; not a template), and SPEC-001…009 material (`patologia/`, `experiments/`, `examples/`, `smoke-e2e/`, `spec009/`) |
| Tests | `tests/{unit,contract,integration,architecture}/`, helpers `tests/*_support.py` | Default suite; opt-in real fixtures through environment variables (§3.8) |
| Architecture documentation | `.claude/specs/`, `.claude/adr/`, `.claude/architecture/`, `.claude/prompts/`, `.claude/reports/` (+ `evidence/`) | Normative and historical records |

## 2. Researcher project structure

### 2.1 Layout (as implemented; ADR-010B D1 with the D10 amendment)

The project file is `research-project.yaml` (not `project.yaml`: the SPEC-001 loader reads every `projects/**/project.yaml`). `--project` accepts the project directory or the file itself (`.yaml`/`.yml`). Paths inside the file are relative to the file's directory or exactly `${NAME}` (the whole value; an environment variable that must be set, never defaulted; `~` is expanded in the variable's value). Literal absolute paths and `~` in the file are refused (`PROJECT_CONTRACT`).

```text
<instance root>/                       $PATHOLOGY_AI_INSTANCE_ROOT (optional; §6)
  locks/                               private lock namespace (0700); created by the supervisor's instance profile
  gpu-grant.yaml                       optional GPU grant (supervisor instance profile only)
<project dir>/                         any location; placing it under the instance root is a convention, not enforced
  research-project.yaml                pathology-ai.research-project/1
  <dataset dir>/                       dataset.path (relative or ${NAME}); may be shared by several projects
    dataset.yaml                       pathology-ai.dataset/1
    slides.csv                         slide table (any file name next to dataset.yaml), pinned by SHA-256
  <WSI roots>                          dataset.roots.<name> (relative or ${NAME}); read only
  <checkpoint file>                    extraction.encoder.checkpoint.path (relative or ${NAME}); read only
  <artifacts root>/                    artifacts.root: relative, resolving strictly inside the project dir
```

Isolation (application level, not OS security; `project_workspace.py`): the artifact root and every input (dataset dir, WSI roots, embedding cache) are disjoint; a project directory inside another project directory is refused; the artifact root is claimed once by one project id; symlink escapes are refused (`PROJECT_ISOLATION`).

### 2.2 Generated artifacts and their locations (below `<artifacts root>/`)

| Path | Written by | Content | Reuse rule |
|---|---|---|---|
| `.project/owner.json` | `init` | ownership marker `pathology-ai.project-owner/1` (project id) | another id: refused, never adopted |
| `.locks/project.lock` | every mutating command | project lock (fail fast, exit 5) | — |
| `runs/configs/<config_id>.json`, `runs/configs/<science_id>.json` | every mutating command | effective configuration; scientific configuration | write-once |
| `runs/attempts/<attempt>.started.json`, `.finished.json` | every mutating command | operational attempt record (command, outcome, refusal code and message) | operational only, never digested |
| `runs/attempts/<attempt>/` | `extract`, and index verification (train/evaluate/report) | temporary workspace (bound source views); removed when empty | — |
| `datasets/<manifest_id>.json`, `datasets/<bound_id>.json` | `extract` | `dataset/1` manifest and bound dataset | write-once |
| `stores/<store_id>/` | `extract` | embedding stores (header, chunks, finalized manifest); `stores/.locks/` writer locks | reused only when a run derives exactly its header and it is finalized and intact; partial stores resume chunk-wise |
| `runs/extractions/<extraction_id>-<slides>.json` | `extract` | extraction index `pathology-ai.project-extraction/1` (store per eligible slide) | reused only after verification against the current reader (§5.2) |
| `datasets/labels-<sha16>.csv`, `splits/split-<sha16>.csv` | `train` | SPEC-007 label table; split table (imported / hybrid splits) | byte-identical or refused |
| `runs/configs/experiment-<sha16>.yaml` | `train` | generated `mil-experiment-config/1` | byte-identical or refused |
| `datasets/mil-<digest32>.json`, `splits/<split_id>.json` | `train` | MIL dataset and split manifests | write-once |
| `checkpoints/…` | `train` | published MIL checkpoint (SPEC-007 directory store, by experiment identity) | a published checkpoint of the same experiment is reused |
| `runs/experiments/<experiment>/<science_id>.json` | `train` | experiment record `pathology-ai.project-experiment/1` (C-D5 facts, limitations) | write-once; verified by evaluate/report |
| `predictions/<experiment>/<partition>.json` | `evaluate` | slide-level predictions | write-once |
| `runs/experiments/<experiment>/<science_id>-evaluation.json` | `evaluate` | evaluation record | reused when present (verified) |
| `reports/<experiment>/<config_id>.json`, `.md` | `report` | report facts and Markdown | write-once |

Nothing is ever written outside the artifact root by `pathology-ai-project` (inputs, caches and the instance root are read only; the supervisor's instance profile writes `<instance root>/locks/`).

## 3. Configuration inventory

Legend — **Identity:** `S` enters the scientific identity (`science_id`); `X` also enters the `extraction_id` (locates the project's extraction index); `O` operational (enters `config_id` only, or nothing); `—` never digested. *Reconciled (TASK-011-000, §3.9):* these marks say which **configuration digest** a key enters, not whether it can change a result. `science_id` and `extraction_id` digest the whole `ExtractionSpec` (every override, operational ones such as batch sizes included) and the digest of the whole pipeline definition. Embedding **reuse** is decided by the store's run identity, which excludes batch sizes, memory budgets and paths. Unknown keys are refused everywhere; required keys are never defaulted.

### 3.1 `research-project.yaml` (`pathology-ai.research-project/1`; `research_project_sources.load_project`)

Top-level keys: `schema`, `project`, `dataset`, `task`, `labels`, `split`, `extraction`, `mil`, `evaluation`, `resources`, `artifacts`, `provenance` (required); `filters` (optional). Unknown or missing keys: `PROJECT_CONTRACT`.

| Key | Type | Req. | Default | Allowed / constraints | Significance | Identity | Refusal |
|---|---|---|---|---|---|---|---|
| `schema` | str | yes | — | `pathology-ai.research-project/1` | contract version | — | `PROJECT_CONTRACT` |
| `project.id` | str | yes | — | non-empty | qualifies records, locks, ownership | O | ownership mismatch: `PROJECT_ISOLATION` |
| `project.version` | str | yes | — | non-empty string (quote numbers) | | O | `PROJECT_CONTRACT` |
| `project.display_name` | str | yes | — | | reports | O | |
| `project.intended_use` | enum | yes | — | `research`, `engineering` | `research` applies the scientific input gate (§10); `engineering` labels every output engineering | O (recorded in reports) | research + ineligible input: `PROJECT_CONTRACT` at extract/train |
| `dataset.path` | path | yes | — | relative or `${NAME}`; disjoint from the artifact root | dataset directory | — (dataset digest is S) | overlap: `PROJECT_ISOLATION` |
| `dataset.roots.<name>` | path | yes | — | exactly the root names the dataset declares; local filesystem (§7) | where image files live | — (root names O) | name mismatch: `PROJECT_CONTRACT`; remote/unsupported FS: `INSTANCE_PREFLIGHT` |
| `task.id`, `task.version` | str | yes | — | | task identity | S | |
| `task.type` | enum | yes | — | `binary_classification`, `multiclass_classification` | head and loss (BCE / CE) | S | other types (multilabel, ordinal): `UNSUPPORTED_TASK` |
| `task.classes` | list[str] | yes | — | ≥ 2, unique | class vocabulary | S | |
| `task.positive_class` | str | binary only | — | one of `classes` | positive-class metrics | S | |
| `labels.field` | str | yes | — | a `label_fields` name of the dataset | which raw label column | S | `DATASET_CONTRACT` |
| `labels.mapping` | map str→str | yes | — | quoted raw values → classes | the only place a raw value becomes a class | S | unquoted keys/values: `DATASET_CONTRACT`; unmapped and not excluded value: `LABEL_MAPPING` |
| `labels.exclude_values` | list[str] | no | `[]` | quoted raw values | explicit exclusions (bound as `unlabeled`) | S | |
| `labels.missing_label` | enum | no | `refuse` | `refuse`, `exclude` | empty label cells | S | |
| `labels.patient_label_inheritance` | enum | no | `forbid` | `forbid`, `declared` | patient-level fields on slides | S | `PATIENT_LABEL_INHERITANCE` |
| `filters.{tissue,specimen,site}` | list[str] | no | none | quoted values of those slide-table columns | cohort selection (filtered-out slides are absent, not excluded) | S | unknown field / no slide left: `DATASET_CONTRACT` |
| `split.strategy` | str | yes | — | `external@1`, `group-stratified@1`, `official-test+group-stratified@1` | split; an official test partition is never repaired | S | `INVALID_SPLIT`, `GROUP_LEAKAGE` |
| `split.seed` | int | per strategy | — | | generated partitions | S | `INVALID_SPLIT` |
| `split.fractions.{train,validation,test}` | float | exactly for `group-stratified@1` | — | sum 1 | | S | `INVALID_SPLIT` |
| `split.validation_fraction` | float | hybrid | — | (0, 1) | validation drawn from official train by patient | S | `INVALID_SPLIT` |
| `split.ignore_official` | str | no | — | justification text; `group-stratified@1` only | the only way to discard an official split | S | `INVALID_SPLIT` |
| `extraction.pipeline` | `id@version` | yes | — | a pipeline under `<definitions root>/pipelines/` with exactly one `embed.patches` stage named `embed`, declaring identity version 1 | preprocessing + encoder chain | X | v2 pipeline or wrong shape: `PROJECT_CONTRACT` |
| `extraction.encoder.name` | str | yes | — | the encoder the pipeline declares (`torch-fixture`, `uni`) | never substituted | X | `PROJECT_CONTRACT` |
| `extraction.encoder.checkpoint` | `{path, sha256}` | **conditional** (§3.7) | — | required when the pipeline's `embed` stage declares `checkpoint_sha256` (fixture pipeline); optional for `uni` (adapter-pinned) | weights location and digest | `sha256`: X; `path`: — | absent where required: `PROJECT_CONTRACT`; file missing: `PROJECT_PREREQUISITE` at extract; digest differs: `PROJECT_CONTRACT` at extract |
| `extraction.identity_version` | int | yes | — | `1` only | embedding identity scheme | X | `2`: `PROJECT_CONTRACT` |
| `extraction.overrides[]` | list of `{stage, key, value}` | no | `[]` | an existing key of an existing stage, same scalar type, each `(stage, key)` once; project-set keys (`embed.encoder`, `embed.device`, `embed.checkpoint_sha256`, `embed.identity_version`/`numerics`) cannot be overridden | tissue, patch, embedding parameters (§3.4) | X | `PROJECT_CONTRACT` |
| `mil.architecture` | str | yes | — | `mean-pooling`, `attention-mil` | | S | |
| `mil.hyperparameters` | map | no | architecture defaults | `mean-pooling`: `dropout` (0.0); `attention-mil`: `attention_dim` (128), `dropout` (0.0), `gated` (true), `hidden_dim` (128); same types as the defaults | | S | `MODEL_INPUT_CONTRACT` |
| `mil.compatibility_policy` | str | yes | — | `exact@1`, `exact-any-device@1` | which stores may be mixed | S | `PROJECT_CONTRACT` |
| `mil.training` | map | yes | — | §3.5 (the `mil-experiment-config/1` training block without `device`) | | S | `INVALID_CONFIGURATION`; `device` present: `PROJECT_CONTRACT` |
| `evaluation.partitions` | list | yes | — | `validation`, `test` | partitions evaluated | S | empty partition at evaluate: `PROJECT_CONTRACT` |
| `evaluation.metrics` | list | yes | — | `accuracy`, `balanced_accuracy`, `precision`, `recall`, `f1`, `auroc`, `auprc` | reported metrics | S | unknown: `PROJECT_CONTRACT` |
| `resources.device` | str | yes | — | `cpu` only | MIL and embedding device | O | `cuda`: refused (N-6, no CPU fallback); `mps`: refused (F-1): `PROJECT_CONTRACT` |
| `resources.gpus` | int | yes | — | `0` only | research projects never acquire a GPU | O | `PROJECT_CONTRACT` |
| `artifacts.root` | path | yes | — | relative, strictly inside the project directory | writable root | — | `PROJECT_ISOLATION` |
| `artifacts.embedding_cache` | path | no | none | relative or `${NAME}`; an existing directory of stores (typically another project's `artifacts/stores`), disjoint from the artifact root; read only | verified store reuse | O (declared or not) | `PROJECT_ISOLATION`; remote FS: `INSTANCE_PREFLIGHT` |
| `artifacts.ephemeral_storage_acknowledged` | bool | no | `false` | `true` / `false` | accepts tmpfs / overlay on Linux for **engineering execution only** (Unit 010-004; §7: the policy is stated by a preflight warning, not enforced on `execution_status`) | — | without it on tmpfs/overlay: `INSTANCE_PREFLIGHT` |
| `provenance.description` | str | yes | — | | | O | |
| `provenance.limitations` | list[str] | no | `[]` | | carried into every record and report | S | |
| `provenance.references` | list[str] | no | `[]` | | | — | |

### 3.2 Dataset descriptor `dataset.yaml` (`pathology-ai.dataset/1`; `dataset_sources.load_dataset`)

| Key | Type | Req. | Allowed / constraints | Significance | Identity |
|---|---|---|---|---|---|
| `schema` | str | yes | `pathology-ai.dataset/1` | | — |
| `dataset_id`, `version` | str | yes | identifier grammar | dataset reference (`id@version`); part of `namespaced@1` image ids | S (dataset digest) |
| `display_name` | str | yes | | | S |
| `description` | str | no | | | S |
| `provenance` | map str→str | yes | must contain `source`, `license`, `access_terms`; other keys free | recorded, never judged | S |
| `roots` | list[str] | yes | root names (bound to paths only in the project / `--root NAME=PATH`) | | S (names) |
| `slides` | str | yes | file name next to `dataset.yaml` (no `/`) | | — |
| `slides_sha256` | 64 hex | yes | SHA-256 of the slide table, verified before any row is parsed | | S |
| `label_fields.<name>.{kind, level, description}` | map | yes (`kind`, `level`) | `level`: `slide` or `patient` | raw label columns `label.<name>` | S |
| `patient_identity` | enum | yes | `declared`, `slide_is_patient` (adds a fixed limitation to every downstream document) | leakage checks group by patient | S |
| `image_id_rule` | enum | yes, **no default** | `namespaced@1` (**use for new datasets**: slug + 32-hex SHA-256 of dataset id and exact slide id), `column` (explicit `image_id` column), `lowercase@1` (kept for SurGen compatibility; refuses `:` and collisions; not for new datasets) | store and slide identity | S |
| `official_split.partitions` | map source→canonical | no | non-empty; canonical: `train`, `validation`, `test` | official assignment; never repaired | S |
| `limitations` | list[str] | no | | propagated to every downstream document | S |

Refusals: `DATASET_CONTRACT` (malformed, unknown key, table digest mismatch), `PATIENT_IDENTITY`, `DATASET_FORMAT`.

**Slide table** (CSV, UTF-8, header required; unknown columns refused):

| Column | Required | Meaning |
|---|---|---|
| `slide_id`, `root`, `path`, `format` | yes | exact slide id; root name; path relative to that root (no `..`, not absolute); declared format code (§3.3) |
| `patient_id` | unless `slide_is_patient` | declared patient identity (never derived from file names) |
| `image_id` | exactly when `image_id_rule: column` | explicit image id |
| `sha256` | no (but required before `extract`) | file SHA-256; `validate --verify-checksums` checks it |
| `tissue`, `specimen`, `site` | no | metadata usable by `filters` |
| `official_partition` | exactly when `official_split` is declared | source partition name |
| `label.<field>` | one per declared label field, no other | raw label value (empty = missing, never a class) |
| `annotation.root`, `annotation.path`, `annotation.sha256`, `annotation.format` | no; all four together, cells all given or all empty | one annotation reference per slide (recorded; not consumed by any research-project stage) |

Cells are stripped; an empty cell is an absent value. Example (generated by the test helper): `BR-00-0,P00,wsi,BR-00-0.czi,zeiss-czi,<sha256>,breast,neg,tr`.

### 3.3 Image formats (declared per slide; `infrastructure/format_support.py`)

| Code | Status | Research projects | Engineering projects |
|---|---|---|---|
| `zeiss-czi` | supported | eligible | yes |
| `aperio-svs` | supported | eligible for real-fixture variants (JPEG/RGB single- and multi-level, JPEG 2000 33003/33005 multi-level); single-level JPEG 2000 and other variants refused | yes (variants the reader accepts) |
| `generic-tiff` | **unverified** | **refused** (scientifically ineligible) | yes (target-spacing plans need valid spatial metadata) |
| `hamamatsu-ndpi`, `leica-scn`, `mirax`, `ome-tiff`, `philips-tiff`, `ventana-bif` | unsupported | refused | refused |
| `dicom-wsi` | out of scope | refused | refused |

Details and evidence: `010-format-compatibility.md`. `pathology-ai-project validate --check-files` and `pathology-ai-dataset validate --check-files` report each file's variant and its evidence class. Format support says nothing about any specific dataset: no dataset is onboarded or certified (§10).

### 3.4 Preprocessing, patch and embedding parameters (overridable through `extraction.overrides`)

Every override enters `science_id` and `extraction_id` (X). Whether it also enters the embedding-store run identity (and so decides store reuse) is in §3.9.

Values of `wsi-patch-embedding-uni@1.0.0`; the fixture pipeline (`wsi-patch-embedding-fixture@1.0.0`) differs only where bracketed. Verified by diffing the two YAML files.

| Stage.key | Type | Default | Meaning / constraint | Typical refusal |
|---|---|---|---|---|
| `tissue.detector` | str | `saturation_otsu` | tissue detector | |
| `tissue.validity_policy` | str | `require_reported` | acquisition-validity handling | |
| `tissue.mask_level` | int | `-1` (automatic) | pyramid level of the mask | |
| `tissue.max_mask_pixels`, `max_decoded_pixels`, `tile_px` | int | 1048576, 67108864, 2048 | bounds | `REGION_LIMIT_EXCEEDED` |
| `tissue.min_threshold`, `open_radius`, `close_radius` | int | 8, 0, 0 | detector parameters | |
| `plan.units` | str | `pixels` | `pixels` or `micrometers` | |
| `plan.width`, `plan.height` | num | 224 [256] | patch size | |
| `plan.stride_x`, `stride_y` | float | 0.0 (= patch size) | | |
| `plan.level` | int | -1 (unset) | explicit level (exclusive with target spacing) | |
| `plan.target_spacing_um` | float | 0.5 | target µm/px; needs file spacing | missing spacing: `MISSING_SPATIAL_METADATA` (never defaulted) |
| `plan.spacing_tolerance` | float | 0.15 | relative; no resampling | `UNSUPPORTED_RESOLUTION` |
| `plan.grid_origin_x`, `grid_origin_y` | int | 0, 0 | grid origin | |
| `plan.edge_policy` | str | `inside_only` | | |
| `plan.min_tissue_fraction`, `min_acquired_fraction` | float | 0.5, 0.9 | patch acceptance | `NO_PATCHES_SELECTED` |
| `plan.validity_policy` | str | `require_reported` | | |
| `plan.selection` | str | `fail_closed` | budget behaviour | `PATCH_BUDGET_EXCEEDED` |
| `plan.max_patches`, `max_candidates` | int | 100000, 1000000 | budgets | |
| `extract.materialize_pixels` | bool | false | the patch manifest is built without decoding pixels | |
| `extract.batch_size`, `max_patches`, `max_batch_bytes`, `max_output_bytes` | int | 32, 100000, 64 MiB, 256 MiB | bounded extraction | `PREPROCESSING_BUDGET_EXCEEDED` |
| `embed.profile` | str | `uni-official@1` [`fixture`] | encoder preprocessing profile (`uni-legacy-surgen@1` is blocked) | `PREPROCESSING_PROFILE_UNAVAILABLE` |
| `embed.model_spacing_um`, `model_spacing_tolerance` | float | 0.5, 0.15 [absent] | UNI input contract | `RESOLUTION_MISMATCH` |
| `embed.input_px`, `embedding_dim` | int | [fixture only: 256, 32] | synthetic encoder geometry | |
| `embed.channel_conversions`, `resample` | str | `bgr->rgb,rgba->rgb`, `none` | declared conversions only | `CHANNEL_ORDER_MISMATCH` |
| `embed.batch_size` | int | 16 [32] | **not** part of the embedding-store run identity; as an override it still changes `extraction_id` and `science_id` (§3.9) | |
| `embed.max_input_batch_bytes`, `max_output_batch_bytes`, `memory_budget_bytes`, `max_in_flight_batches`, `prefetch` | | 32 MiB, 1 MiB, 512 MiB [128 MiB], 1, `none` | memory bounds | `EMBEDDING_BUDGET_EXCEEDED` |
| `embed.precision` | str | `fp32` | | |
| `embed.max_patches` | int | 100000 | | |
| `embed.recovery` | str | `resume_verified` | chunk-level resume | |
| project-set (not overridable) | | | `embed.encoder`, `embed.device` (= `resources.device`), `embed.checkpoint_sha256` (= `extraction.encoder.checkpoint.sha256`, where the stage declares it), `embed.identity_version` (1) | `PROJECT_CONTRACT` |

### 3.5 MIL training block (`mil.training`; all S; `infrastructure/mil_config.py`)

| Key | Type | Req. | Notes |
|---|---|---|---|
| `seed`, `epochs`, `batch_slides` | int | yes | |
| `optimizer.name` | enum | yes | `adam`, `adamw`, `sgd` |
| `optimizer.learning_rate` | float | yes | |
| `optimizer.weight_decay`, `optimizer.momentum` | float | no | default 0.0 |
| `early_stopping.metric` | str | yes | `validation_loss` or a §3.1 metric (selection on validation only) |
| `early_stopping.mode` | enum | yes | `min`, `max` |
| `early_stopping.patience` | int | yes | |
| `early_stopping.min_delta` | float | no | default 0.0 |
| `gradient_clip_norm` | float | no | none |
| `class_weighting` | bool | no | default false |
| `bags.train`, `bags.eval` | `{max_instances, seed, max_batch_bytes}` | yes, all three keys | `max_instances: null` = all instances |
| `device` | — | **refused here** | set from `resources.device` |

### 3.6 Resource and storage configuration

| Name | Where | Meaning | Refusal |
|---|---|---|---|
| `resources.device`, `resources.gpus` | project file | `cpu`, `0` only (§3.1) | `PROJECT_CONTRACT` |
| `artifacts.ephemeral_storage_acknowledged` | project file | tmpfs/overlay accepted for engineering use | `INSTANCE_PREFLIGHT` without it |
| `$PATHOLOGY_AI_STORAGE_RESERVE_BYTES` | environment | exact reserve in bytes (ASCII digits only; no sign, unit, spaces; `0` disables the margin); replaces the default max(10 GiB, 5 % of filesystem capacity) | invalid value: `INSTANCE_PREFLIGHT`; free space at or below the reserve: `INSTANCE_PREFLIGHT` |
| `--reserve`, `--reserve-fraction` | `pathology-ai-orchestrate run|reconcile` | SPEC-009 supervisor admission reserve (defaults 10 GiB, 0.05); separate from the preflight reserve | `STORAGE_CAPACITY` |

Semantics of capacity, free space and quotas: §7.

### 3.7 Encoder configuration and checkpoint requirements

| Encoder | Pipeline (identity v1) | Checkpoint pin | How the file is supplied | Checks | Status |
|---|---|---|---|---|---|
| `torch-fixture` | `wsi-patch-embedding-fixture@1.0.0` | none in the adapter; the stage declares `checkpoint_sha256` (placeholder), so the project **must** declare `extraction.encoder.checkpoint {path, sha256}` | the project's `path` | `extract`: file exists (else `PROJECT_PREREQUISITE`), SHA-256 equals the declared one (else `PROJECT_CONTRACT`); the encoder loads only weights matching the digest | synthetic, random weights: every output `engineering` |
| `uni` | `wsi-patch-embedding-uni@1.0.0` | adapter-pinned: SHA-256 `56ef09b4…fb40`, 1,213,527,781 bytes, `torch-state-dict` (MahmoodLab/UNI; licence CC-BY-NC-ND-4.0, gated) | the project's `extraction.encoder.checkpoint.path`, or, when the project declares none, `$PATHOLOGY_AI_CHECKPOINTS` (`uni=/path/…`, `:`-separated entries) | declared `sha256` must equal the file (extract) and the pin (`CHECKPOINT_INTEGRITY`); absent file: `CHECKPOINT_MISSING` at extract | **not executed** by any research-project test; a UNI project without a declared checkpoint passes `validate` and `plan` with no blocker and fails only at `extract` (observed 2026-12-09, §12) |

Weights are never downloaded by any command. Identity version 2 pipelines (`wsi-patch-embedding-uni@2.0.0`) are refused by research projects.

### 3.8 Environment variables

| Variable | Used by | Meaning | When missing |
|---|---|---|---|
| `PATHOLOGY_AI_INSTANCE_ROOT` | `pathology-ai-project` (all preflighted commands), `pathology-ai-orchestrate run|reconcile` | activates the independent-instance profile (§6) | project: preflight of the project's own roots only; orchestrate: SPEC-009 operator behaviour |
| `PATHOLOGY_AI_STORAGE_RESERVE_BYTES` | preflight | §3.6 | default reserve |
| `PATHOLOGY_AI_ROOT` | every CLI (`bootstrap.resolve_definitions_root`) | directory holding `pipelines/` and `projects/` (also `--root`) | the source checkout; an explicitly configured location without them is an error (exit 2) |
| `PATHOLOGY_AI_CHECKPOINTS` | encoder loading | `NAME=PATH` entries, `:`-separated; the project's checkpoint path overrides it | `CHECKPOINT_MISSING` when an encoder needs weights |
| `${NAME}` in the project file | project loader | machine-specific paths (WSI roots, dataset, checkpoint, cache) | `PROJECT_CONTRACT` |
| `CUDA_VISIBLE_DEVICES` | supervisor (both profiles) | notebook GPU allocation; empty or `-1` = none | instance profile: no environment grant |
| `PATHOLOGY_AI_DEVICE_LOCK_DIR`, `PATHOLOGY_AI_DEVICE_LOCK_MODE` | supervisor | operator lock namespace and mode; in an instance: unset or `<instance>/locks` / `private` | conflicting values: `INSTANCE_PREFLIGHT` |
| `PATHOLOGY_AI_NVIDIA_SMI`, `PATHOLOGY_AI_WSI_FIXTURE_*`, `PATHOLOGY_AI_SURGEN_*`, `PATHOLOGY_AI_SMOKE_E2E_*` | tests | fake GPU inventories, opt-in real fixtures, historical-artifact checks | **not researcher interfaces** |

### 3.9 Identity layers (reconciled by TASK-011-000; read from the code, not changed)

Three digests are involved; only the third decides whether embeddings are reused.

| Digest | Built in | Covers | Does **not** cover |
|---|---|---|---|
| `science_id` (`ScientificConfig`) | `domain/research_project.py` | dataset ref and digest, task binding, split request, the whole `ExtractionSpec` (pipeline ref, encoder name, **every** override, declared checkpoint digest, identity version), `pipeline_digest`, MIL spec, evaluation request, declared limitations | paths, root bindings, environment, project identity, timestamps |
| `extraction_id` | `ScientificConfig.extraction_id` | dataset ref and digest, the whole `ExtractionSpec`, `pipeline_digest` | task, mapping, split, MIL, evaluation (two tasks share it, C-D3) |
| `pipeline_digest` | `domain/orchestration.pipeline_digest` | the whole pipeline definition as declared (every default value, operational keys included) | the project's overrides (they are in `ExtractionSpec`) |
| store id = `EmbeddingRunIdentity` (v1) | `domain/embedding.py`, built in `plugins/embedding/operations.py` | image id, source SHA-256, scene, `plan_digest`, `patch_manifest_digest`, records digest, encoder identity (incl. checkpoint digest), model input spec, transform chain, precision, device | batch sizes, memory and byte budgets, in-flight batches, prefetch, paths, timestamps (class docstring; `BatchPolicy` fields other than precision and device are not copied in) |

How the §3.4 keys reach the store id:

| Keys | Reaches the store id? | Path |
|---|---|---|
| every `tissue.*` key (detector parameters **and** its bounds `max_mask_pixels`, `max_decoded_pixels`, `tile_px`) | yes | the tissue operation records its whole stage configuration as the mask's `parameters`, which the patch manifest carries as `detector_parameters` |
| every `plan.*` key, including `selection`, `max_patches`, `max_candidates` | yes | `PatchSpec` is part of the patch plan (`plan_digest`) and the manifest (`plan_spec`) |
| `extract.materialize_pixels` | yes | manifest `pixel_storage` |
| `extract.batch_size`, `max_patches`, `max_batch_bytes`, `max_output_bytes` | not found in the run identity or manifest fields | extraction bounds; not traced further |
| `embed.profile`, `model_spacing_um`, `model_spacing_tolerance`, `channel_conversions`, `resample`, `input_px` | yes | model input spec and transform chain |
| `embed.precision`, `embed.device` | yes | run identity fields |
| `embed.batch_size`, `max_input_batch_bytes`, `max_output_batch_bytes`, `memory_budget_bytes`, `max_in_flight_batches`, `prefetch` | no | `BatchPolicy` operational fields |
| `embed.max_patches`, `embed.recovery` | not traced | — |

Consequences a researcher sees: (1) changing an operational override (for example `embed.batch_size`) gives a new `science_id` and `extraction_id`, so `plan` shows no index for the new configuration, but `extract` finds the finalized stores (same run identity) and reuses them without re-encoding; (2) the statement "budgets never enter an identity" is wrong for tissue and plan budgets: changing `plan.max_patches` or `tissue.tile_px` creates new stores. Not changed by this reconciliation; any change of these contracts needs architecture approval.

## 4. Command inventory

All commands print JSON on stdout; refusals print `<program>: <CODE>: <message>` on stderr. An unexpected non-domain failure (a bug, an unhandled OS error) ends with a Python traceback and exit 1; it is not a refusal.

### 4.1 Environment installation (exists)

```bash
uv sync --frozen --extra czi --extra openslide --extra embedding   # runtime extras used by research projects
uv sync --frozen --all-extras                                        # what the test environment uses
```
Prerequisites: Python per `pyproject.toml`, `uv`. OpenSlide comes from the `openslide-bin` wheel (no system package). No checkpoint or dataset is downloaded by any command.

### 4.2 `pathology-ai-project` (exit 0 ok, 1 unexpected failure, 2 usage / definitions root, 3 refused, 4 prerequisite missing, 5 busy)

Global option: `--root DIR` (definitions root, §3.8). Every subcommand takes `--project DIR_OR_FILE` (required).

| Command | Syntax | Prerequisites | Preflight (§7) | Writes | Notes |
|---|---|---|---|---|---|
| init | `pathology-ai-project [--root DIR] init --project P` | none | yes (when a project file exists) | no file: a template `research-project.yaml` (never overwrites); otherwise owner marker and artifact directories | idempotent; template project id = directory name (or `my-project`) |
| validate | `… validate --project P [--check-files] [--verify-checksums]` | `init` (ownership) | reported in `preflight.refusals` / `warnings` (exit 0); only an invalid instance root refuses (exit 3) | nothing | reports identities, bound counts, `execution_status` and reasons, `extraction_blockers`, `file_checks`, `file_variants`, `preflight` (filesystems, storage, instance, refusals, warnings) |
| plan | `… plan --project P` | none (an artifact root owned by another project is refused) | no | nothing | stages `done` / `reusable` / `missing` / `blocked`, `next`, `missing_prerequisites`; reads the extraction index without verifying it (§5.2) |
| extract | `… extract --project P` | `init`; recorded SHA-256 for every eligible slide; checkpoint file; research: eligible formats and variants | yes (refuses) | dataset and bound documents, stores, extraction index | reuses a verified index or finalized stores; resumes partial stores |
| train | `… train --project P` | `extract` (index) | yes | label/split tables, generated experiment config, MIL dataset/split, checkpoint, experiment record | verifies the index first; reuses a published checkpoint; never evaluates |
| evaluate | `… evaluate --project P` | `train` (checkpoint and experiment record) | yes | predictions, evaluation record | verifies the index first; never trains |
| report | `… report --project P` | `evaluate` | yes | report JSON and Markdown | verifies the index first; never evaluates |

Exit-code mapping (`cli.project_main`): `PROJECT_PREREQUISITE` → 4; `PROJECT_BUSY`, `EMBEDDING_STORE_BUSY`, `EXPERIMENT_BUSY` → 5; every other domain refusal → 3; definitions root missing → 2; argparse usage → 2.

Observed ordering: `validate` on a project that was never initialized reports the missing `init` (exit 4) before the preflight.

### 4.3 `pathology-ai-dataset` (exit 0 ok, 2 usage, 3 refused)

| Command | Syntax | Prerequisites | Output |
|---|---|---|---|
| validate | `pathology-ai-dataset validate --dataset DIR_OR_MANIFEST [--root NAME=PATH]… [--check-files] [--verify-checksums] [--out DIR]` | dataset directory (or a written manifest) | counts, formats with status, `files.{checked,checksums,detected_formats,variants}`; `--out` writes `dataset-manifest.json` once |
| describe | `pathology-ai-dataset describe --dataset DIR_OR_MANIFEST` | | counts by patient, partition, tissue, label value |
| bind | `pathology-ai-dataset bind --dataset DIR_OR_MANIFEST --binding FILE [--out DIR]` | binding YAML (`pathology-ai.task-binding/1`: `task`, `label_field`, `mapping`, `split`; optional `exclude_values`, `missing_label`, `patient_label_inheritance`, `filters`) | bound dataset and split (write-once) |
| from-cohort | `pathology-ai-dataset from-cohort --manifest FILE --root NAME --format CODE --license TEXT --access-terms TEXT [--out DIR]` | a `cohort/1` manifest | read-only `dataset/1` projection |
| slide-list | `pathology-ai-dataset slide-list --dataset DIR_OR_MANIFEST --bound FILE [--root NAME=PATH]… --out FILE` | dataset and bound documents | extraction slide list |
| label-table | `pathology-ai-dataset label-table --bound FILE --stores CSV --out FILE` | `image_id,store_id` CSV of finalized stores | SPEC-007 label table |
| split-table | `pathology-ai-dataset split-table --bound FILE --out FILE` | imported / hybrid split | SPEC-007 split table |

The research-project path does not need these commands (the project performs binding and table generation itself); they serve dataset preparation, inspection and the stage-level tools.

### 4.4 `pathology-ai-orchestrate` instance profile (exists; engineering only, identity v2)

`PATHOLOGY_AI_INSTANCE_ROOT=<root> pathology-ai-orchestrate run|reconcile --run DIR --gpus none|all|N [--cpu-slots N] [--mps] [--device-lock-dir <root>/locks] …` — slots from the explicit grant only; private namespace `<root>/locks`; shared lock mode refused; preflight of the run directory and instance root. Refusals `GPU_GRANT`, `INSTANCE_PREFLIGHT`, `DEVICE_LOCK_NAMESPACE`. Without the variable: SPEC-009 operator behaviour, unchanged (§6.3). Not a scientific path (N-5, N-6); it is not part of the researcher workflow.

### 4.5 Refusal reasons a researcher meets (code → exit → cause → action)

| Code | Exit | Typical cause | Action |
|---|---|---|---|
| `PROJECT_CONTRACT` | 3 | malformed project file, unknown key, unsupported value (CUDA, MPS, identity v2, wrong encoder), research project with ineligible format or variant, checkpoint digest mismatch | fix the project file; or declare `intended_use: engineering` for engineering evidence |
| `PROJECT_ISOLATION` | 3 | artifact root outside the project, overlapping roots, nested projects, root owned by another project id, symlink escape | choose a disjoint, project-local `artifacts.root` |
| `PROJECT_PREREQUISITE` | 4 | earlier stage absent (`init`, `extract`, `train`, `evaluate`), checkpoint file missing | run the named earlier command |
| `PROJECT_BUSY` / `EMBEDDING_STORE_BUSY` / `EXPERIMENT_BUSY` | 5 | another command of the project (or a store / experiment) is running | wait for it; never run two commands of one project at once |
| `PROJECT_PROVENANCE` | 3 | a record contradicts its inputs; an extraction index that the current reader no longer derives (§5.2) | follow the message: move the stale index aside and re-extract, or use a new `artifacts.root` |
| `INSTANCE_PREFLIGHT` | 3 | unsupported or remote filesystem, unacknowledged tmpfs/overlay, unwritable or foreign-owned root, free space at or below the reserve, invalid `$PATHOLOGY_AI_STORAGE_RESERVE_BYTES`, invalid instance root | follow the message (it names the root, the cause and the remedy) |
| `DATASET_CONTRACT`, `LABEL_MAPPING`, `PATIENT_IDENTITY`, `PATIENT_LABEL_INHERITANCE`, `UNSUPPORTED_TASK`, `DATASET_FORMAT` | 3 | dataset descriptor, slide table or task binding problem | fix the dataset or the `task`/`labels`/`split` sections |
| `INVALID_SPLIT`, `GROUP_LEAKAGE` | 3 | split request cannot be honoured | fix the split request; official tests are never repaired |
| `INVALID_CONFIGURATION`, `MODEL_INPUT_CONTRACT` | 3 | MIL training block or hyperparameters | fix `mil` |
| `CHECKPOINT_MISSING`, `CHECKPOINT_INTEGRITY`, `CHECKPOINT_INCOMPATIBLE` | 3 | encoder weights absent, wrong digest or unreadable | supply the pinned local file |
| reader codes (`UNSUPPORTED_IMAGE_FORMAT`, `CORRUPT_IMAGE`, `MISSING_SPATIAL_METADATA`, `UNSUPPORTED_RESOLUTION`, …), budget codes (`PATCH_BUDGET_EXCEEDED`, `NO_PATCHES_SELECTED`, …) | 3 | slide content or extraction parameters | inspect with `validate --check-files`; adjust overrides |
| `STORAGE_IO` | 3 | OS error while writing (ENOSPC, EIO, EROFS, EACCES) | free space / fix permissions; re-run (§5) |
| `EMBEDDING_STORE_CORRUPT`, `_INCOMPLETE`, `_INCOMPATIBLE` | 3 | a store fails verification | never repaired: move the store aside and re-extract |

## 5. Recovery behaviour

### 5.1 Re-running a command

The recovery action is always to re-run the same command; nothing earlier runs implicitly.

| Situation | Behaviour | Evidence |
|---|---|---|
| Extraction interrupted (SIGKILL) | finalized stores are reused, a partial store resumes from its verified chunks, the rest is created; no index is written until every slide is finalized | `test_independent_instances::test_contention_and_an_interrupted_extraction_recover_safely` |
| Training interrupted | nothing is published; the re-run trains from epoch 0 (no optimizer-state continuation) and publishes the checkpoint an uninterrupted run publishes | `test_an_interrupted_training_restarts_from_the_beginning` |
| Two commands on one project | the second fails fast (exit 5) | same test; `test_a_busy_project_fails_fast` |
| Finished stage re-run | finalized outputs are verified and reused, never recomputed | `test_research_projects` |
| Out of space during extraction | **not tested** (no ENOSPC run); by construction the command fails with `STORAGE_IO`, finalized stores and committed chunks are kept, and the same command resumes once space is freed | design (SPEC-005, SPEC-009 stores) |

### 5.2 Extraction index verification (C-I1, TASK-010-004-C)

The extraction index is located by the extraction id and the eligible slides; neither names reader semantics (`ADAPTER_VERSION` was not changed by the Unit 010-003 reader correction). Therefore every command that **reuses** an index — `extract` (when the index exists), `train`, `evaluate`, `report` — first re-derives each slide's store identity with the current reader, tissue mask, patch plan and patch manifest (no patch is encoded) and accepts the index only if every slide derives exactly the store it names, already finalized and intact, and the derived index equals the stored one. The store is then reused through the verified reuse path. Otherwise the command refuses (`PROJECT_PROVENANCE`, exit 3) with: which slide, which store it now derives, that nothing was reused, deleted or rewritten, and the remedy (move the index out of the project, keep it as historical evidence, re-run `extract`; or use a new `artifacts.root`). `plan` reads the index without verifying it (it may report `reusable` for an index that `extract` will refuse). Cost: each reusing command re-runs tissue detection and patch planning for every eligible slide and re-reads every store. Evidence: `tests/integration/test_extraction_index_compatibility.py`.

## 6. Instance profile activation (C-I3)

### 6.1 Role of `PATHOLOGY_AI_INSTANCE_ROOT`

It names the instance root: an existing absolute directory, owned by the current user and not writable by group or others. It holds `locks/` (the private lock namespace) and, optionally, `gpu-grant.yaml`. It is application-level configuration, not OS security: one instance root belongs to one researcher.

### 6.2 Activation

The profile is active exactly when the variable is **set** (any value, including empty). A set value that is empty, blank, relative, missing, not a directory, owned by another account or writable by others is refused (`INSTANCE_PREFLIGHT`): a set variable is never read as "unset", so a broken researcher profile never falls back to the operator profile. In the supervisor the instance root is validated before any GPU is listed. Evidence: `tests/integration/test_researcher_profile_activation.py`, `tests/contract/test_gpu_grants.py::test_the_instance_root_itself_is_checked`.

### 6.3 Behaviour when the variable is missing

| Entry point | With the variable | Without it |
|---|---|---|
| `pathology-ai-project` (researcher) | preflight also checks the instance root and its lock namespace; `validate` reports `instance.profile: independent instance` | preflight of the project's own roots only; `instance.profile: none`. GPUs are never listed in either case (§6.4) |
| `pathology-ai-orchestrate run|reconcile` (operator / engineering) | slots from the explicit grant only (`CUDA_VISIBLE_DEVICES` ∩ grant file; zero without either); `--gpus none|all|N`; private locks | SPEC-009 operator behaviour, unchanged: `--gpus all` = every GPU `nvidia-smi` lists, restricted by `CUDA_VISIBLE_DEVICES` |

### 6.4 Direct operator commands versus researcher commands

- **Researcher commands** (`pathology-ai-project`, `pathology-ai-dataset`) are CPU-only and contain no GPU selection. Verified at run time in a fresh interpreter with a fake host of eight GPUs, `CUDA_VISIBLE_DEVICES` unset, with and without an instance root: a full `init → validate → plan → extract → train` never runs `nvidia-smi`, never calls `query_gpus`, `build_slots` or `restrict_to_visible`, never imports `infrastructure.gpu_grant`, and never initializes CUDA. **Correction (TASK-010-004-C):** the GPU inventory, supervisor and worker *modules* are nevertheless loaded in that process, because the composition root `bootstrap.py` imports the SPEC-009 supervisor at module level; the earlier statement that "the project path imports no GPU inventory" holds for the project modules' own imports (static test) but not for the process. The guarantee is about calls, not loaded modules.
- **Operator commands** (`pathology-ai-orchestrate`, `pathology-ai-embed`, `pathology-ai-mil`, …) keep SPEC-009 semantics and are not researcher interfaces. Without an instance root, `pathology-ai-orchestrate --gpus all` takes every listed GPU (F-10-1); a researcher must never run it without the instance profile.

### 6.5 Requirements SPEC-011 wrappers must enforce (not implemented)

1. Every researcher-facing Makefile target and convenience command activates the instance profile **explicitly** (sets or requires `PATHOLOGY_AI_INSTANCE_ROOT`) and **fails closed** when the variable or a required instance file is missing — it must not silently run without the profile.
2. Wrappers call only `pathology-ai-project` and `pathology-ai-dataset` (and `uv sync`); they never call `pathology-ai-orchestrate` without the profile and never pass GPU identifiers.
3. Wrappers never set `resources.device` to anything but `cpu`, never enable CUDA, never pass `--root` to a directory outside the installed definitions, and never download weights or data.
4. A **direct runner** (a script or Python entry point the wrapper executes) returns the child's exit code unchanged (0, 2, 3, 4, 5; 1 = unexpected failure) and leaves the child's stderr refusal visible. *Corrected (TASK-011-000):* **GNU Make does not propagate a recipe's exit code**: when a recipe fails, `make` prints `make: *** [target] Error N` and exits with its own failure status (2 for GNU Make). Makefile targets therefore preserve the refusal text and the child's code in Make's message, not as `make`'s exit status; documentation must say so, and scripts that need the code must call the runner directly.
5. Wrappers do not delete, move or rewrite artifacts; recovery remains "re-run the command" plus the documented manual steps (§5.2).
6. Wrappers set no default for `PATHOLOGY_AI_STORAGE_RESERVE_BYTES`; a notebook-specific value must be a documented, explicit choice.

## 7. Storage semantics (C-I2)

| Quantity | Source | Meaning |
|---|---|---|
| Filesystem capacity | `statvfs` `f_blocks × f_frsize` | total size of the filesystem holding the artifact root |
| Free space (all users) | `f_bfree` | includes blocks reserved for root — **not used** |
| User-available space | `f_bavail × f_frsize` | what unprivileged writers may allocate — **this is the "free space" the preflight compares** |
| External notebook quota | the notebook platform | per-user / per-project / per-volume limits that `statvfs` **does not see**; not checked, not certified |

Rules: refused when user-available space ≤ reserve; accepted one byte above. Default reserve max(10 GiB, 5 % of capacity) = 10 GiB up to a 200 GiB filesystem, 5 % above. On a filesystem smaller than the reserve the refusal says so and names the override. The override is exact bytes (no units). The reserve is a threshold checked when a command starts, **not a reservation**: nothing is set aside, and other writers can consume space while the command runs. The extraction estimate (`validate` → `preflight.storage.extraction_estimate_bytes`) is an upper bound (every slide at its patch budget), a warning only, and unavailable for pipelines that declare no `embedding_dim` (UNI). Real notebook quotas and ENOSPC behaviour are **not** certified. Evidence: `tests/contract/test_instance_preflight.py` (boundary, small/large volumes, invalid values, wording).

**Ephemeral acknowledgement (clarified, TASK-011-000).** `artifacts.ephemeral_storage_acknowledged: true` permits **engineering execution only**. It does not certify the storage, promise persistence or make a run scientific. As implemented, the acknowledgement turns the tmpfs/overlay refusal into the preflight warning "acknowledged as ephemeral: engineering use only …"; it does **not** change `execution_status` and does not refuse `intended_use: research`. This gap is recorded for SPEC-011 (finding R-11-6); until it is closed, a run on acknowledged ephemeral storage must not be presented as research evidence, whatever its status field says.

Filesystem policy (Linux): artifact, instance and read roots on ext4 / XFS; tmpfs / overlay only with `artifacts.ephemeral_storage_acknowledged: true` (engineering only, above); network, cluster, FUSE and unknown types refused (remote WSI sources refused in R1, D-13). macOS APFS / HFS+ accepted as the engineering host with a warning. Other systems refused.

## 8. Engineering versus scientific execution restrictions

| Aspect | Scientific (`execution_status: research`) | Engineering |
|---|---|---|
| Trigger | `intended_use: research`, a non-synthetic encoder, and every eligible slide in an eligible format and variant | `intended_use: engineering` or a synthetic encoder (`torch-fixture`); with `intended_use: engineering`, ineligible formats add a reason to the status |
| Research project with an ineligible format or variant | **refused** at `extract` and `train` (`PROJECT_CONTRACT`, "the scientific research path refuses inputs without real-fixture evidence … declare project.intended_use: engineering"); **never downgraded** to engineering. `validate` and `plan` (exit 0) already show `execution_status: engineering` with the format reason as a preview of that refusal, and list no extraction blocker for an extractable format (`generic-tiff`); a variant without real-fixture evidence is detected only when `extract`/`train` probe the files (`validate --check-files` lists variants but does not judge eligibility) | not gated: the status says engineering |
| Formats | `zeiss-czi`; `aperio-svs` real-fixture variants | additionally `generic-tiff` and accepted Aperio variants without real-fixture evidence |
| Device | CPU, identity version 1 | CPU for research projects; identity-v2 orchestration (GPU, instance profile) is engineering only |
| CUDA | refused (N-6); no CPU fallback | `pathology-ai-orchestrate` engineering runs only; G9-GPU-VALIDATION PENDING |
| Tasks | binary, multiclass | same (multilabel, ordinal refused: outside R1) |
| Outputs | records carry limitations, metric unit, patient identity; neither status means clinically or scientifically validated | every record labelled engineering with reasons |

## 9. Existing commands versus SPEC-011 wrappers

| Need | Exists today | SPEC-011 wrapper to design (does not exist) |
|---|---|---|
| install | `uv sync` (§4.1) | `make install` |
| new project | `pathology-ai-project init` (template) | `make init PROJECT=…` + tested templates |
| dataset checks | `pathology-ai-dataset validate/describe`; `pathology-ai-project validate --check-files --verify-checksums` | `make check` |
| full run | the six project commands in order | `make run` (explicit full pipeline), per-stage targets (SPEC-011) |
| status | `pathology-ai-project plan` | `make status` |
| recovery | re-run the failed command; §5.2 manual step | documented in HOWTO / troubleshooting |
| example inputs | `python -m tests.project_support <example> <dir>` (test helper) | a documented generator or shipped template inputs |

## 10. Readiness distinctions (state at this inventory)

| Dimension | State |
|---|---|
| Framework implementation completeness | Units 010-001…010-004 implemented; binary/multiclass research projects run end to end on CPU (synthetic) |
| CPU scientific eligibility | identity v1 on CPU with eligible formats/variants and a non-synthetic encoder; **no research-status project has been executed end to end** (UNI not executed; no checkpoint configured) |
| Synthetic engineering validation | complete for the six commands, recovery, isolation, instances, grants (fake GPUs) |
| Real-format conformance | CZI, Aperio variants with real fixtures; `generic-tiff` unverified and ineligible |
| Dataset-specific onboarding | **none** certified (SurGen remains the C2-bound baseline, not re-onboarded) |
| Actual notebook compatibility | **UNVERIFIED** (no AGDX access; filesystem types, quotas, persistence, GPU allocation unknown) |
| GPU scientific authorization | **none** (N-6; G9-GPU-VALIDATION PENDING; G10-RELEASE-GPU PENDING) |

## 11. Functionality that does not exist (must not be documented as existing)

- Makefile and any `make` target; `QUICKSTART.md`, `HOWTO.md`, `CONFIGURATION.md`, student documentation, Portuguese text.
- A student-facing input or template generator (only the test helper `python -m tests.project_support`).
- Tested dataset templates (official split / no split / `slide_is_patient`) and a UNI project template.
- Any end-to-end research-status (non-engineering) project run; any UNI research-project execution.
- `validate` detection of a missing UNI checkpoint when the project declares none (§3.7).
- GPU use by research projects; scientific CUDA; GPU grants in research projects (`resources.gpus` > 0).
- A researcher-facing wrapper that activates the instance profile or fails closed without it (§6.5).
- Remote WSI sources (S3, HTTP, network filesystems), automatic copying of WSIs.
- Downloads of weights or datasets by any command.
- Multilabel and ordinal tasks (Units 010-005/010-006, outside R1).
- Optimizer-state continuation of interrupted MIL training.
- Automatic migration, repair or deletion of stale artifacts (indexes, stores, checkpoints); `plan`-time verification of an extraction index.
- Detection of external notebook quotas; any storage reservation; certified ENOSPC behaviour.
- Cross-researcher coordination (GPU exclusivity, shared locks, a central service).
- Certification of any specific dataset or of the AGDX notebook environment; an operational AGDX release.

## 12. Verification record (C-I5)

Checked against the code on 2026-12-09: every key of §3.1 against `load_project` and `parse_binding`/`_split`; §3.2 against `load_dataset` and `REQUIRED_PROVENANCE`; §3.4 by diffing both v1 pipeline YAML files; §3.5 against `mil_config` and `plugins/mil/__init__.py`; metrics against `SELECTABLE_METRICS`; split strategies against `SPLIT_STRATEGIES`; commands and arguments against the `argparse` definitions in `cli.py`; exit codes against `PROJECT_EXIT_*` and `dataset_main`; refusal codes against `domain/errors.py`; the layout against `project_workspace.py` and the service's output paths; the UNI checkpoint chain against `plugins/models/uni.py`, `checkpoints.py` and `bootstrap.py`. One command was executed for this inventory: `init`/`validate`/`plan` of a UNI variant of the synthetic binary example without a checkpoint (no weights loaded, nothing downloaded) — exit 0 with no extraction blocker.

Corrections relative to the Unit 010-004 draft:

| # | Draft said | Actual |
|---|---|---|
| 1 | `extraction.encoder.checkpoint.{path,sha256}` required | optional in the loader; required only where the pipeline's embed stage declares `checkpoint_sha256` (fixture); UNI is adapter-pinned and can be bound by `$PATHOLOGY_AI_CHECKPOINTS` |
| 2 | dataset `provenance`: `license`, `access_terms` mandatory | `source`, `license`, `access_terms` mandatory |
| 3 | `pathology-ai-project` options: `--project` only | also the global `--root DIR`; exit 1 for unexpected failures |
| 4 | "UNI research projects validate" (implied tested) | not covered by any test; observed once manually; a missing checkpoint is not reported by `validate` |
| 5 | ports variant-evidence vocabulary from Unit 010-004 | Unit 010-003 (F-7) |
| 6 | project path imports no GPU inventory | true for the project modules' own imports; the process loads GPU modules via `bootstrap` (no GPU is listed, §6.4) |
| 7 | environment table without `PATHOLOGY_AI_ROOT`, `PATHOLOGY_AI_CHECKPOINTS`, `PATHOLOGY_AI_DEVICE_LOCK_MODE` | added (§3.8) |
| 8 | `extract.materialize_pixels`, `plan.grid_origin_*`, `plan.validity_policy` missing from §3.4 | added |
| 9 | `--dataset FILE` for `slide-list` | `DIR_OR_MANIFEST` (as for every dataset command) |
| 10 | no generated-artifact table, refusal table, recovery, profile activation, storage semantics, restrictions, non-existing functionality | added (§2.2, §4.5, §5–§8, §11) |

## 13. Closure reconciliation (TASK-011-000, 2026-12-10)

Documentation only; no code, test or identity changed. Checked against the code of `5fd3cd1`.

| # | Item (TASK-011-000 §2) | Inventory said | Actual / corrected |
|---|---|---|---|
| 11 | ephemeral acknowledgement (item 8) | "engineering use" | engineering execution **only**; stated by a preflight warning, not enforced on `execution_status` or `intended_use` (§7; gap R-11-6) |
| 12 | engineering status of ineligible formats (item 9) | "status is forced to engineering" | research projects are **refused** at `extract`/`train`; `validate`/`plan` preview `execution_status: engineering`; no silent downgrade (§8) |
| 13 | wrapper exit codes (item 10) | "wrappers propagate exit codes unchanged" | direct runners do; GNU Make exits with its own failure status (2) and reports the recipe's code in its message (§6.5 item 4) |
| 14 | identity annotations (item 11) | "`X` decides embedding reuse"; "batch sizes, budgets and paths never are [part of the run identity]" | `X` locates the extraction index; reuse is decided by the store run identity; operational overrides still change `science_id`/`extraction_id`; tissue and plan budgets do enter the store identity (§3.9) |

