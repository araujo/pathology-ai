# 010 — Research Project Contract and `pathology-ai-project` (reference)

**Status:** Implemented by SPEC-010 Unit 002 (2026-12-07). G10-PROJECT: **PENDING** implementation review.
**Related:** `../specs/010-multi-tissue-dataset-onboarding.md` (§7, §18), `../adr/010A-canonical-dataset-contract.md`, `../adr/010B-independent-researcher-instances.md`, `./010-dataset-contract.md`, `../prompts/010-002-research-project-contract.md`, `../reports/010-002-implementation-report.md`
**Code:** `domain/research_project.py`, `infrastructure/research_project_sources.py`, `infrastructure/project_workspace.py`, `infrastructure/research_project_service.py`, `bootstrap.build_research_projects`, `cli.project_main`, `pipelines/wsi-patch-embedding-fixture.v1.yaml`
**Examples:** `projects/research-examples/synthetic-binary/`, `projects/research-examples/synthetic-multiclass/` (SYNTHETIC, engineering only)

A research project is one YAML file. It composes a `dataset/1` dataset, a task binding, a split, an existing extraction pipeline, the MIL model and training, the evaluation request, execution resources and an artifact root. Researchers configure experiments by editing that file; they never edit framework code, intermediate label tables or split tables.

## 1. Project directory

```text
<project dir>/
  research-project.yaml   pathology-ai.research-project/1 (this contract)
  artifacts/              the artifact root (any relative path strictly inside the project dir)
```

The file is `research-project.yaml`, not `project.yaml`: the platform loads every `projects/**/project.yaml` as a SPEC-001 `ProjectDefinition`, whose contract is unchanged (P-1, **approved** at G10-PROJECT 2026-12-08: `research-project.yaml` is the canonical researcher project file name; SPEC-001 discovery unchanged; SPEC-011 uses this name). Datasets, WSI roots and checkpoints may live outside the project directory; nothing is copied to initialize a project.

## 2. Schema (`pathology-ai.research-project/1`)

Every mapping is strict: an unknown key, a missing key or an unsupported value is a typed refusal. Nothing that can change a result has a silent default.

```yaml
schema: pathology-ai.research-project/1
project:
  id: synthetic-binary              # [a-z0-9][a-z0-9._-]{0,63}; operational
  version: "1"                      # quoted token; operational
  display_name: Synthetic binary example
  intended_use: engineering         # research | engineering
dataset:
  path: dataset                     # directory holding dataset.yaml (dataset/1)
  roots: {wsi: "${WSI_ROOT}"}       # every root the dataset declares, bound exactly once
task:                               # SPEC-007 task: id, version, type, classes, positive_class
  id: synthetic-marker-status
  version: "1"
  type: binary_classification       # binary_classification | multiclass_classification (R1)
  classes: [negative, positive]
  positive_class: positive
labels:                             # task-binding/1 label rules (ADR-010A D3)
  field: her2
  mapping: {"neg": negative, "pos": positive}   # raw values quoted
  exclude_values: ["equivocal"]
  missing_label: exclude            # refuse (default of the binding) | exclude
  patient_label_inheritance: forbid # forbid | declared
filters: {tissue: [breast]}         # optional: tissue | specimen | site allow-lists
split: {strategy: official-test+group-stratified@1, seed: 7, validation_fraction: 0.3}
extraction:
  pipeline: wsi-patch-embedding-fixture@1.0.0   # an existing pipeline definition
  encoder:
    name: torch-fixture             # must equal the encoder the pipeline declares
    checkpoint: {path: fixture/torch-fixture.pt, sha256: "<64 hex>"}   # local file; never downloaded
  identity_version: 1               # only 1 (version 2 is engineering-only)
  overrides:                        # existing stage keys only, same type (runner semantics)
    - {stage: plan, key: width, value: 64}
mil:
  architecture: attention-mil       # attention-mil | mean-pooling
  hyperparameters: {attention_dim: 16, dropout: 0.0, gated: true, hidden_dim: 32}
  compatibility_policy: exact@1     # exact@1 | exact-any-device@1
  training: {...}                   # mil-experiment-config/1 training block WITHOUT device
evaluation: {partitions: [validation, test], metrics: [auroc, balanced_accuracy]}
resources: {device: cpu, gpus: 0}
artifacts: {root: artifacts, embedding_cache: ../other/artifacts/stores}   # cache optional, read-only
provenance:
  description: what the project studies
  limitations: ["scientific limitations, carried into every record and report"]
  references: []                    # optional
```

### 2.1 Paths

A path is relative to the directory holding the file, or exactly `${NAME}` (an environment variable holding a path, for machine-specific locations: WSI roots, checkpoints, caches). A literal absolute path (or `~`) is refused, so a project file moves between machines unchanged. A partial substitution (`${NAME}/x`) is refused. An unset variable is refused, never defaulted. No path and no variable name enters a digest.

### 2.2 Precedence: one value, one place

| Value | Declared in | Never also in |
|---|---|---|
| Stage defaults (tissue, plan, extract, embed) | the pipeline definition | — |
| Patch extraction parameters | `extraction.overrides` (existing keys, same type) | — |
| `embed.encoder` | the pipeline definition; `extraction.encoder.name` restates it | an override (refused) |
| `embed.checkpoint_sha256` (stages that take it) | `extraction.encoder.checkpoint.sha256` | an override (refused) |
| `embed.device`, MIL `training.device` | `resources.device` | an override, `mil.training.device` (refused) |
| `embed.identity_version`, `embed.numerics` | `extraction.identity_version` (1) | an override (refused) |
| Task, classes, label rules, filters, split | `task`, `labels`, `filters`, `split` | — |
| MIL model, training, compatibility policy | `mil` | — |

Effective extraction configuration = definition, then researcher overrides, then project-set keys. The two override sets are disjoint by construction, so the result does not depend on order; it is recorded sorted. A researcher override naming an unknown stage or key, or changing a value's type, is refused at `validate` (the runner's rule).

### 2.3 Refusals

| Cause | Code | Exit |
|---|---|---|
| Unknown, missing, malformed or conflicting field; unsupported value; literal absolute path; unset variable; encoder not declared by the pipeline; identity version 2; `exact@2`; `device: cuda` (C-D1) or `mps` (F-1); `gpus` ≠ 0 (F-10-1 belongs to Unit 010-004) | `PROJECT_CONTRACT` | 3 |
| `mil.training` keys refused by the existing experiment-configuration loader | `INVALID_CONFIGURATION` | 3 |
| Task-binding rules (unmapped value, missing label under `refuse`, undeclared inheritance, unsupported task type, leakage) | existing codes (`LABEL_MAPPING`, `UNSUPPORTED_TASK`, …) | 3 |
| Path escape, overlapping roots, root owned by another project, unreadable owner marker, unclaimed non-empty root, cache overlapping the root | `PROJECT_ISOLATION` | 3 |
| A record that lost or contradicts a scientific fact; generated inputs or documents that differ from the configuration | `PROJECT_PROVENANCE` | 3 |
| An earlier stage has not run | `PROJECT_PREREQUISITE` | 4 |
| Another command of the project, a store or an experiment is busy | `PROJECT_BUSY`, `EMBEDDING_STORE_BUSY`, `EXPERIMENT_BUSY` | 5 |

## 3. CLI (`pathology-ai-project`)

`pathology-ai-project [--root DEFINITIONS] <command> --project <dir | research-project.yaml>`. Output: one JSON object on stdout (exit 0). Refusal: `pathology-ai-project: <CODE>: <message>` on stderr, exit 3, 4 or 5; exit 2 for bad arguments or missing pipeline definitions. Local command over local files: no server, daemon, registry or shared state.

| Command | Reads | Writes (below the artifact root only) | Never |
|---|---|---|---|
| `init` | project file | no file → a template (never over an existing file); a file → ownership marker and artifact directories (idempotent) | adopts a foreign root |
| `validate [--check-files] [--verify-checksums]` | project, dataset, binding, pipeline, (files, checksums) | nothing | runs a stage |
| `plan` | the same, plus existing artifacts (stores read only) | nothing | runs a stage |
| `extract` | dataset, WSI sources, checkpoint, cache | dataset and bound documents, stores, extraction index | trains |
| `train` | extraction index, stores | label and split tables, generated experiment configuration, MIL dataset and split, checkpoint, experiment record | extracts, evaluates |
| `evaluate` | checkpoint, stores, records | predictions, evaluation record | trains |
| `report` | records, predictions | report facts (`.json`, `.md`) | evaluates |

`validate` and `plan` need an initialized root (`init` first; exit 4 otherwise). `plan` lists each stage as `done`, `reusable`, `missing` or `blocked`, the extraction blockers (slides without a recorded SHA-256, unsupported formats, a missing checkpoint), the number of cache candidates and `next`, the first stage to run. SPEC-011's Makefile wraps these commands one-to-one and passes only the project path.

```text
pathology-ai-project init     --project projects/my-study      # template, then edit it
pathology-ai-project init     --project projects/my-study      # claim and lay out artifacts/
pathology-ai-project validate --project projects/my-study --check-files --verify-checksums
pathology-ai-project plan     --project projects/my-study
pathology-ai-project extract  --project projects/my-study
pathology-ai-project train    --project projects/my-study
pathology-ai-project evaluate --project projects/my-study
pathology-ai-project report   --project projects/my-study
```

### 3.1 Retry and restart

| Interrupted or failed | Published | Re-running the same command |
|---|---|---|
| `extract`, at any slide | finalized stores of earlier slides; no extraction index | reuses finalized stores (no re-encoding), resumes a partial store from its verified chunks (SPEC-005), extracts the rest, then writes the index |
| `extract`, source bytes differ from the pinned SHA-256 | nothing for that slide (`JOB_INPUT_INTEGRITY`); stops | after the input is restored |
| `train` | nothing: the checkpoint is staged privately and renamed into place (SPEC-009); no experiment record | **restarts training from the beginning** (N-8); MIL training is never resumed. A published checkpoint of the same experiment is reused |
| `evaluate`, `report` | predictions are write-once and deterministic on CPU; the record is written last | recomputes and accepts identical outputs; an existing evaluation record is verified and reused |

Every mutating command holds the project lock (`artifacts/.locks/project.lock`, fail fast) and writes `runs/attempts/<attempt>.started.json` and `.finished.json` (`succeeded`, `refused` with its code, or `failed`/`INTERRUPTED`).

## 4. Identities

| Identity | Binds | Does not bind |
|---|---|---|
| Project (`project.id@version`) | the project's name | anything scientific |
| `config_id` (`pai-projcfg-…`, `pathology-ai.project-config/1`) | the complete effective configuration: scientific + operational (project identity, resources, names of bound roots, whether a cache is declared, description) | paths, variable names, timestamps |
| `science_id` (`pai-science-…`) | dataset ref and digest, task binding and split request, extraction (pipeline, definition digest, effective overrides, encoder, checkpoint SHA-256, identity version), MIL model, effective training (defaults applied), compatibility policy, evaluation request, declared limitations | project name, researcher, artifact root, paths |
| `extraction_id` (`pai-extract-…`) | dataset ref and digest, extraction section, pipeline definition digest | task, classes, mapping, filters, split, MIL, evaluation |
| Dataset `manifest_id`, `bound_id`, store ids, SPEC-007 dataset and split digests, experiment identity, checkpoint id | unchanged existing definitions | — |
| Attempt (`pai-attempt-…`) | random; operational only | — |

The generated `mil-experiment-config/1` is named after the task id (`experiment_name`), because the existing experiment identity binds its `name`; a project name therefore never reaches it.

| Change | `config_id` | `science_id` | `extraction_id` | Stores | Experiment |
|---|---|---|---|---|---|
| Artifact root, relocation, root rebinding (paths, `${NAME}` values) | — | — | — | reused | same |
| Project name, display name, description | changes | — | — | reused | same |
| Training seed or hyperparameter, split seed, MIL model | changes | changes | — | reused | new |
| Task, classes, label mapping, filters | changes | changes | — | reused (C-D3) | new |
| Patch extraction parameter, encoder checkpoint, pipeline | changes | changes | changes | new | new |

(Verified by `test_identity_consequences_of_each_change`, `test_a_new_encoder_checkpoint_changes_the_extraction` and `test_relocation_reproduces_every_scientific_identity`.)

## 5. Artifact layout and records

```text
artifacts/
  .project/owner.json           pathology-ai.project-owner/1 {project_id}; claimed once with link()
  .locks/project.lock
  datasets/<manifest_id>.json   dataset/1          datasets/<bound_id>.json   bound-dataset/1
  datasets/labels-<sha16>.csv   SPEC-007 label table (generated)
  datasets/mil-<digest32>.json  SPEC-007 MIL dataset
  splits/split-<sha16>.csv      SPEC-007 split table (imported / hybrid splits)
  splits/<split_id>.json        SPEC-007 split manifest
  stores/<store_id>/            embedding stores written by this project
  checkpoints/<experiment>/     SPEC-007 checkpoints
  predictions/<experiment>/<partition>.json
  runs/configs/<config_id>.json, <science_id>.json, experiment-<sha16>.yaml (generated)
  runs/extractions/<extraction_id>-<slides16>.json      pathology-ai.project-extraction/1
  runs/experiments/<experiment>/<science_id>.json       pathology-ai.project-experiment/1
  runs/experiments/<experiment>/<science_id>-evaluation.json   pathology-ai.project-evaluation/1
  runs/attempts/<attempt>.{started,finished}.json
  reports/<experiment>/<config_id>.{json,md}            pathology-ai.project-report/1
```

Every file is write-once (`write_once`, `link`-based publication): an identical rewrite is accepted, different content at an existing name is refused. Names are content-addressed or identity-addressed, so a configuration change creates new files and never rewrites old ones.

- **Extraction index** binds each eligible slide to `(image_id, sha256, store_id, run_identity, content_digest, rows)` and records whether the encoder is synthetic (from the store manifests, not from a name).
- **Experiment record** (C-D5 companion of the checkpoint): checkpoint id and digest, `science_id`, dataset/bound/MIL dataset/split digests, extraction index digest, SHA-256 of the generated configuration, label and split tables, `patient_identity`, `metric_unit: slide`, the official test accounting (`official_test_*`), the evaluated test membership (count and digest), execution status with reasons, and every limitation (bound dataset + project + "generated test" when applicable). It refuses to exist without them.
- **Evaluation record**: per evaluated partition, the predictions' content digest, slide count and membership digest, loss and the full slide-level report; the test membership must equal the experiment record's.

## 6. Isolation (application level; not operating-system security)

- The artifact root resolves (symlinks followed) strictly inside the project directory; each artifact directory resolves inside the root. Traversal (`..`), absolute roots, symlinked roots or directories pointing outside are refused before work.
- The artifact root and every input (dataset directory, WSI roots, cache) are disjoint. A project directory inside another project is refused.
- The root is claimed once by one project id; another id, a corrupt or symlinked marker, or a non-empty unclaimed root is refused, never adopted.
- One mutating command per project at a time (fail fast). Locks are private to the instance: no cross-researcher coordination of GPUs or storage (C-D4).
- Research projects run identity version 1 on CPU in-process, one slide at a time; they import no GPU inventory, supervisor or worker and never acquire a GPU. Explicit GPU grants are Unit 010-004 (F-10-1). The SPEC-009 operator-managed mode is unchanged.
- WSI sources are bound and verified per slide (`source_binding.bind_source`: SHA-256 over the bound view; re-checked before every chunk commit and before finalization). Instances leave `PATHOLOGY_AI_PROTECTED_SOURCES` unset (ADR-010B D6).

## 7. Embedding reuse (within one researcher instance)

`artifacts.embedding_cache` names a read-only directory of stores, typically another project's `artifacts/stores`. During `extract`, each slide's run identity is derived as usual; the store is then looked up:

1. in the project's own store root (existing behaviour: a finalized store is reused, a partial one resumes);
2. otherwise in the cache, where it is used only if its header equals the run's header exactly (run identity, layout, patch records), it is finalized and every chunk verifies; the embedding operation then re-verifies the content and requires the finalized manifest to equal the one it derives;
3. otherwise it is created in the project's store root.

A corrupt, incomplete, incompatible or ambiguous cached store is refused; the cache is opened read-only (no lock, no file) and is never modified. A store is never matched by slide file name, slide id, dataset name, feature dimension or directory name; `plan` only counts *candidates* by image id. MIL training reads both roots (`NumpyBagSource` refuses a store id present in both). Cross-researcher sharing is not implemented.

## 8. Scientific limitations in reports (C-D5)

Reports are built only from the experiment and evaluation records after re-verifying the bound dataset, the predictions and their digests. They state: execution status (`engineering` when the encoder is synthetic or `intended_use: engineering`; never "validated"), the metric unit (`slide`; no patient-level prediction or metric), the patient-identity mode, the split strategy and whether the test partition is official or generated, the official test population (size, membership digest, slides not evaluated by reason) next to the evaluated subset, model selection on validation only (test never used for selection, early stopping, tuning or thresholds; fixed decision rule), every limitation, and the isolation statement.

## 9. Examples

`projects/research-examples/synthetic-{binary,multiclass}/research-project.yaml` are checked-in engineering examples. Their inputs are generated, never checked in:

```text
uv run python -m tests.project_support projects/research-examples/synthetic-binary /tmp/demo
pathology-ai-project init --project /tmp/demo   # then validate, plan, extract, train, evaluate, report
```

The generator writes `dataset/` (dataset/1, pinned table), `wsi/` (small generated CZI slides whose colour carries the class) and `fixture/torch-fixture.pt` (seeded random weights), and substitutes the generated checkpoint digest for `@FIXTURE_SHA256@` (no generated intermediate artifact is edited by hand). The binary example has an official train/test split filtered to one tissue, one missing label and one excluded value in the official test partition (4 of 6 official test slides evaluated). The multiclass example has no patient identifiers (`slide_is_patient`) and no official split.

## 10. Responsibility boundaries and the fixture encoder (G10-PROJECT conditions, 2026-12-08)

| Layer | Owns | Does not own |
|---|---|---|
| `domain/research_project.py` | Contract values; `ScientificConfig` / `OperationalConfig` / `EffectiveConfig` and the three ids; override rule; `execution_status`; record invariants (`ExtractionIndex`, `ExperimentRecord`, `EvaluationRecord`, `check_evaluation`); report facts | Files, locks, YAML, stores |
| existing domain and application modules | Task binding and split (`domain/task_binding.py`), embedding run identity and stores (`EmbeddingService`), MIL dataset, split, training, selection and evaluation (`MILDatasetService`, `MILTrainingService`), checkpoints | Anything project-specific |
| `infrastructure/research_project_*`, `project_workspace.py` | YAML loading, path confinement, layout, ownership marker, project lock, attempt records, generated stage inputs, read-only cache composition, calling the services above in order | Scientific rules: it never selects models, computes metrics, splits slides, builds bags or derives identities itself |

The service generates the `mil-experiment-config/1` document and parses it with the existing loader, so training defaults and refusals are the loader's; training reads train and validation bags only (`_PartitionGuard`); selection uses the validation partition (SPEC-007). The dependency rules (`tests/architecture/test_dependency_rules.py`) are unchanged.

**Fixture encoder.** `wsi-patch-embedding-fixture@1.0.0` and `torch-fixture` exist for synthetic engineering validation:

- The pipeline's placeholder `checkpoint_sha256: set-by-research-project` is not a digest: the encoder refuses it (`checkpoint sha256 must be 64 lowercase hex`), and so does the project loader for any non-digest value, including the unsubstituted example token.
- `extract` hashes the declared checkpoint file and refuses a mismatch before any store is written; the digest is part of the effective `embed` overrides, so it enters `extraction_id`, every store's run identity and the extraction index (`checkpoint_sha256`).
- The encoder descriptor is `synthetic`; stores record it, the extraction index records `encoder_synthetic`, and `execution_status` is `engineering` whenever it is true, whatever `intended_use` says. Reports state the reason. A `torch-fixture` store can never satisfy a UNI run identity (different encoder, checkpoint and pipeline digest).
- **Checkpoint bytes.** `write_fixture_checkpoint` is seeded, so the weights are identical on every write. `torch.save` writes a ZIP archive whose member names are prefixed with the file's stem (`torch-fixture/data.pkl`), so the same weights saved under another file name have different bytes and a different SHA-256; serialization may also differ between PyTorch versions. Under one file name and one PyTorch version the bytes are identical (verified with PyTorch 2.14.1: two independent materializations, SHA-256 `e8bfa6be8b576191…`, equal ids). No identity contract requires byte-identical checkpoint generation: the examples record whatever digest was generated.

