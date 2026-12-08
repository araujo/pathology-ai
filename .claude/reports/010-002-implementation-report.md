# Report: TASK-010-002 — Research Project Contract and Pipeline Integration (SPEC-010 Unit 002)

**Date:** 2026-12-07
**Baseline:** `main` at `c053afec1ebd0fd73720ddcb554c5d4be1b7e221` (consolidated Unit 010-001; published in this task, §1)
**Authorization:** G10-ARCHITECTURE approved with conditions; G10-DATASET **APPROVED** (final); Unit 010-001 COMPLETE; Unit 010-002 AUTHORIZED (TASK-010-002, 2026-12-07)
**Gate:** G10-PROJECT — **APPROVED WITH CONDITIONS** (2026-12-08; consolidation §17)
**Scope kept:** no Unit 010-003 … 010-006, no SPEC-011 or Makefile, no AGDX, no NVIDIA workload, no scientific CUDA, no download, no real-cohort training, no SurGen retraining, no SPEC-008 or C2-bound change, default identity version 1, F-10-1 untouched. Unit 010-002 was uncommitted until its consolidation (§17.4). C2 paused; Phase D unstarted; G9-GPU-VALIDATION PENDING.

> Engineering evidence only. Every dataset, slide, label and model in this unit's tests and examples is SYNTHETIC: generated CZI slides, invented labels and the random-weight `torch-fixture` encoder. Nothing here is real-encoder (UNI) or cohort-scale validation, and no metric has scientific or clinical meaning.

---

## 1. Publication of the approved baseline (`c053afe`)

| Check | Result |
|---|---|
| Local commit | `c053afe` "SPEC-010: implement canonical multi-tissue dataset foundation"; working tree clean |
| `origin/main` after `git fetch` | `a1e05ae` |
| `a1e05ae` ancestor of `c053afe` | yes (`git merge-base --is-ancestor`) |
| Divergence | none: `origin/main...c053afe` = 0 behind / 1 ahead |
| Diff `a1e05ae..c053afe` | 9 files, text only (report, evidence logs, one docstring in `domain/dataset_contract.py`); no dataset, WSI, checkpoint, embedding, credential or private inventory content; no home path or host name added; `c053afe` has no home path in `evidence/010-001/` |
| Publication | `git push origin c053afe:main` — fast-forward `a1e05ae..c053afe`; no force, no history rewrite, no trailer |

`a1e05ae` is recorded as an intermediate published snapshot with known validation failures and incomplete evidence (SPEC-010 §19). Its historical home-path occurrences (`review-default.txt`: 2 lines, `review-extended.txt`: 1 line, pytest `rootdir`) are preserved: they expose a local user directory name only, which is not a material security or privacy issue requiring a separate decision.

## 2. Step 0 — baseline at `c053afe`

Run in a detached worktree of `c053afe` (so implementation could proceed in parallel), same environment variables as Unit 010-001. Evidence: `evidence/010-002/step0-*.txt` (home and scratch paths sanitized).

| Check | Result |
|---|---|
| `ruff check .` / `ruff format --check .` / `mypy` (strict) | clean / 333 files formatted / no issues in 230 source files |
| Default suite | **1328 passed, 97 skipped**, 0 failed (661 s) — equal to the accepted Unit 010-001 result |
| Extended suite (`PATHOLOGY_AI_SURGEN_UPSTREAM`, `_SURGEN_LEGACY`, `_SMOKE_E2E_ROOT`, `_SMOKE_E2E_LISTING`, `_WSI_FIXTURE_CZI`, `_WSI_FIXTURE_SVS`) | **1377 passed, 48 skipped**, 0 failed (638 s) — equal to the accepted result |
| Goldens (identity v1/v2/v2-enforced, storage) | reproduced inside both suites |
| C2 integrity (before and after) | `c2-binding.json` `14fd2818…3039`; **11/11** bound files match their pins |
| Smoke listing (before and after) | identical to `a680a938` (200 files); the smoke pipeline was not rerun |

## 3. Architecture and dependency boundaries

| Layer | Module | Content |
|---|---|---|
| domain (pure) | `domain/research_project.py` (new) | Contract values (`ProjectIdentity`, `ExecutionResources`, `ExtractionSpec`, `MILSpec`, `EvaluationSpec`), `ScientificConfig` / `OperationalConfig` / `EffectiveConfig` and their ids, `check_overrides`, `execution_status`, records `ExtractionIndex`, `ExperimentRecord`, `EvaluationRecord` with their invariants, `build_report`, `report_markdown` |
| domain | `domain/errors.py` (additive) | `PROJECT_CONTRACT`, `PROJECT_ISOLATION`, `PROJECT_PREREQUISITE`, `PROJECT_BUSY`, `PROJECT_PROVENANCE` |
| infrastructure | `infrastructure/research_project_sources.py` (new) | Strict YAML loader, `${NAME}` substitution, generated `mil-experiment-config/1` document, template |
| infrastructure | `infrastructure/project_workspace.py` (new) | Layout and confinement, disjointness, ownership marker, project lock, attempt records, `CachedStoreProvider` (read-only cache), `SourceCheck` |
| infrastructure | `infrastructure/research_project_service.py` (new) | `ResearchProjectService`: the seven commands over existing services |
| infrastructure | `infrastructure/dataset_sources.py` (refactor) | `load_binding` split into `parse_binding(doc, where)`; behaviour unchanged |
| composition | `bootstrap.build_research_projects`, `cli.project_main`, `pyproject.toml` (`pathology-ai-project`) | Additive |
| definitions | `pipelines/wsi-patch-embedding-fixture.v1.yaml` (new) | Engineering pipeline for the `torch-fixture` encoder |
| examples | `projects/research-examples/synthetic-{binary,multiclass}/research-project.yaml` (new) | Synthetic engineering examples |

Reused unchanged: `DatasetService` (format support, file checks, slide list, label and split tables), `bind`, `load_dataset`, `EmbeddingService` and the pipeline runner (override semantics), `NumpyEmbeddingStoreProvider` (writer locks, resume, finalization), `source_binding.bind_source`, `mil_config.load_experiment_config` / `build_dataset` / `build_split`, `MILDatasetService`, `MILTrainingService` (claim, staged publication, reuse, evaluation), `DirectoryCheckpointStore`, `write_once` / `publish_new`, `ExclusiveFileLock`, `pipeline_digest`.

The architecture rules pass: the domain module imports only domain; nothing new names a vendor, format or model in `domain`/`application`; the research project path imports no GPU inventory, supervisor or worker (`test_the_project_service_cannot_reach_host_gpus`). `git diff c053afe` is empty for every reader, preprocessing, embedding, encoder, MIL, metric, store, orchestration and identity module.

## 4. Deviations from the task and the ADRs

| # | Topic | What was done | Why |
|---|---|---|---|
| P-1 | Project file name | `research-project.yaml` (ADR-010B D1 said `project.yaml`); ADR-010B D10 amends D1 | `build_platform` loads every `projects/**/project.yaml` as a SPEC-001 `ProjectDefinition` and `test_three_projects_with_stable_ids_independent_of_paths` asserts exactly three; the SPEC-001 contract must not change |
| P-2 | Service location | `infrastructure/research_project_service.py`, not `application/` | It composes file-backed adapters (YAML, write-once documents, stores, locks, source binding), like the accepted SPEC-009 Unit 004 orchestration; platform and MIL services are injected |
| P-3 | Engineering pipeline added to `pipelines/` | `wsi-patch-embedding-fixture@1.0.0` | Override semantics refuse new keys, so `torch-fixture` (`checkpoint_sha256`, `input_px`, `profile`) needs its own definition. Its placeholder digest never verifies; a research project sets it from its checkpoint declaration. Adds one parametrized case to `test_pipeline_documents_round_trip_and_validate` |
| P-4 | `validate` and `plan` need `init` | `validate` exits 4 before `init`; `plan` reports `init` missing | Validation includes the artifact-root ownership check |
| P-5 | MIL dataset limitations field | The project's MIL dataset is built exactly as `pathology-ai-mil dataset --config <generated>` builds it (no `limitations` added) | A4: identical digest by both paths. Limitations live in the digest-bound experiment record and are reachable from the MIL dataset through `label_source_version` = `bound_id` |
| P-6 | Training device | `resources.device` sets both `embed.device` and the generated `training.device`; `mil.training.device` is refused | One value, one place |

**Development first runs (preserved, not suite runs).** While writing the new tests: (1) the generated summary failed JSON serialization of `TaskRef` (fixed: printed as `id@version`); (2) `extract` needed its attempt workspace created before `bind_source` (fixed); (3) the A1 `exact@2` case was refused first by the existing loader as `INVALID_CONFIGURATION` (the project loader now refuses non-v1 policies as `PROJECT_CONTRACT`); (4) `cache_candidates` read the store header without its `{"body"}` envelope and then compared an `ImageId` object (fixed; affected `plan` only, never reuse); (5) the concurrent-init test leaked subprocess pipes under `filterwarnings=error` (test fixed); (6) the interrupted-training test first patched a method that runs only with class weighting (test fixed to interrupt checkpoint publication). Details: `evidence/010-002/first-run-failures.txt`.

## 5. Project schema

Normative: `.claude/architecture/010-research-project-contract.md` §2. Sections: `schema`, `project`, `dataset`, `task`, `labels`, `filters` (optional), `split`, `extraction` (pipeline, encoder name and local checkpoint with SHA-256, identity version 1, overrides), `mil` (architecture, hyperparameters, compatibility policy, training), `evaluation` (partitions, metrics), `resources` (device, gpus), `artifacts` (root, optional read-only `embedding_cache`), `provenance` (description, limitations, references). Unknown keys, missing keys and unsupported values are refused; paths are relative to the file or exactly `${NAME}`; literal absolute paths and unset variables are refused.

## 6. CLI examples

```text
$ pathology-ai-project init --project projects/my-study          # no file yet
{"status": "template-written", "file": "research-project.yaml", ...}             exit 0
$ pathology-ai-project init --project projects/my-study          # after editing
{"status": "initialized", "created": [".project", "checkpoints", ...], ...}      exit 0
$ pathology-ai-project plan --project projects/my-study
{"steps": [{"stage": "init", "status": "done"}, {"stage": "extract", "status": "missing",
  "slides": 22, "blockers": [], "cache_candidates": 0}, ...], "next": "extract"}  exit 0
$ pathology-ai-project train --project projects/my-study         # before extract
pathology-ai-project: PROJECT_PREREQUISITE: no extraction for this configuration; run extract
                                                                                 exit 4
$ pathology-ai-project validate --project projects/my-study      # resources.device: cuda
pathology-ai-project: PROJECT_CONTRACT: resources.device cuda is refused: scientific CUDA
execution is not authorized until G9-GPU-VALIDATION ... (C-D1, N-6); there is no fallback to CPU
                                                                                 exit 3
```

Exit codes: 0 success; 2 usage or no pipeline definitions; 3 refusal (contract, input, isolation, integrity, provenance); 4 missing prerequisite (never run implicitly); 5 busy (project lock, store or experiment claim). Full transcript: `evidence/010-002/e2e-transcript.txt`.

## 7. Effective configuration resolution

1. Parse the project file (strict); resolve paths (project-relative or `${NAME}`).
2. Resolve the artifact root (confinement) and check disjointness of inputs and outputs.
3. Load the dataset (`dataset/1`, pinned table) and require every declared root bound exactly once.
4. Bind (`task-binding/1` rules through the existing parser) → `BoundDataset`.
5. Load the pipeline definition; require one `embed.patches` stage named `embed` whose encoder equals `extraction.encoder.name` and whose identity is version 1; check researcher overrides with the runner's rule (existing key, same type); add the project-set keys (`embed.device` from `resources.device`; `embed.checkpoint_sha256` from the checkpoint declaration when the stage takes it). A researcher override of a project-set key is refused. Precedence: definition → researcher overrides → project-set keys, disjoint.
6. Generate the `mil-experiment-config/1` document and parse it with the existing loader, so training defaults are applied and unknown training keys are refused there.
7. Build `ScientificConfig` (`science_id`), `OperationalConfig`, `EffectiveConfig` (`config_id`); both documents are written once per configuration under `runs/configs/` by every mutating command (all effective values recorded).

## 8. Scientific and operational identity rules

Normative: reference §4. Summary: the project identity, display name, description, researcher, paths, root bindings and timestamps are operational. `science_id` binds every scientific value; `extraction_id` binds only the encoder inputs (dataset, pipeline definition digest, effective overrides, encoder and checkpoint digest, identity version). Existing identities are unchanged: dataset `manifest_id`, `bound_id`, store ids (run identities), SPEC-007 dataset and split digests, experiment identity (the generated configuration's `name` is the task id), checkpoint id. Attempts carry a random `pai-attempt-…` id. Verified (A7):

| Change | config | science | extraction | Test |
|---|---|---|---|---|
| Project name / display name | changes | same | same | `[project-name]` |
| Artifact root, relocation to another directory | same | same | same | `[artifact-root]`, `test_relocation_reproduces_every_scientific_identity` (same store ids, MIL dataset, split, experiment, checkpoint, prediction digests) |
| Description | changes | same | same | `[description]` |
| Training seed, split seed | changes | changes | same | `[training-seed]`, `[split-seed]` |
| Class names and mapping | changes | changes | **same** (embeddings stay compatible) | `[class-mapping]` |
| Patch extraction parameter | changes | changes | changes | `[patch-extraction]` |
| Encoder checkpoint | changes | changes | changes | `test_a_new_encoder_checkpoint_changes_the_extraction` |

No identity schema or historical digest changed; the default identity version is 1.

## 9. Artifact layout

Normative: reference §5. `artifacts/{datasets, splits, stores, checkpoints, predictions, runs, reports}` plus `.project/owner.json` and `.locks/project.lock`. Every file is write-once and content- or identity-addressed (`labels-<sha16>.csv`, `split-<sha16>.csv`, `experiment-<sha16>.yaml`, `<extraction_id>-<slides16>.json`, `<experiment>/<science_id>.json`, `reports/<experiment>/<config_id>.{json,md}`), so a configuration change creates new files and never rewrites old ones. Original WSIs stay under their declared roots.

## 10. Isolation and cache reuse

Isolation (application level; not operating-system security): artifact root strictly inside the project directory after resolving symlinks; every artifact directory inside the root; inputs (dataset, WSI roots, cache) disjoint from the root; nested projects refused; root claimed once by one project id (`link`-based marker), foreign or corrupt markers and non-empty unclaimed roots refused; one mutating command per project (fail fast). Reports state the isolation scope (C-D4).

Cache reuse (D-7, within one instance): during `extract` each slide's run identity is derived as usual; the store is taken from the project root, else from the cache only when its header equals the run's header, it is finalized and intact, its content re-verifies and its finalized manifest equals the derived one; else created in the project root. The cache is opened read-only (no lock, no file). Never matched by file name, slide id, dataset name, feature dimension or directory name. Corrupt, incomplete and incompatible stores are refused (A5 tests); extraction, training, evaluation and reporting succeed with the cache made unwritable and leave its tree byte- and mtime-identical (`test_a_read_only_cache_is_never_written`).

## 11. End-to-end execution evidence (SYNTHETIC, engineering only)

Separate CLI processes (`uv run pathology-ai-project …`), CPU, identity version 1, `torch-fixture` (random weights). Transcript: `evidence/010-002/e2e-transcript.txt`; report facts: `evidence/010-002/e2e-report-{binary,multiclass}.md`. Identities depend on the locally generated fixture checkpoint (its bytes are not deterministic across generations), so they differ between independent materializations; within one materialization they are reproducible (A7).

| Project | Slides (eligible) | Extraction | Training | Test (slide-level) | Report |
|---|---|---|---|---|---|
| synthetic-binary (breast filter, official train/test, hybrid split) | 22 of 25 (1 outside the filter, 1 missing label, 1 excluded value) | 22 created | 30 epochs, best 29 | 4 of 6 official test slides; AUROC 1.0, balanced accuracy 1.0 | engineering; official 6 vs evaluated 4 (1 missing label, 1 excluded value) |
| synthetic-multiclass (`slide_is_patient`, generated split) | 24 | 24 created | 30 epochs, best 29 | 6 slides; accuracy 1.0, macro F1 1.0 | engineering; both `slide_is_patient` limitations; generated test |
| second task over the binary encoder inputs (cache = binary stores) | 23 | **22 reused from cache, 1 created** | 30 epochs | 5 slides; AUROC 1.0, balanced accuracy 0.875 | engineering |
| fresh project, `train` before `extract` | — | — | **exit 4** `PROJECT_PREREQUISITE` | — | — |

Perfect synthetic scores show only that the pipeline transmits the colour signal the generator injected; they are not performance claims.

## 12. Scientific limitation propagation (C-D5)

- `ExperimentRecord` (`project-experiment/1`, digest-bound companion of the checkpoint) carries: bound dataset id and digest, `patient_identity`, `metric_unit: slide`, the six `official_test_*` facts (official membership digest and size, evaluated, missing label, excluded value, outside filters), the evaluated test membership (count and digest of the split's test slides), the split strategy and split table SHA-256, execution status and reasons, and every limitation (bound dataset + project + "generated test" when the split is generated). It refuses to exist (construction and read) when: the metric unit is not `slide`; the patient identity is missing; `slide_is_patient` lacks either limitation; an official-split record lacks the official facts or its evaluated count disagrees with them; a subset is evaluated without the subset limitation; a generated split lacks the "not official" limitation; an engineering status has no reasons.
- `evaluate` and `report` re-read the bound dataset and refuse a record that dropped any of its limitations, the project's limitations, or disagrees on patient identity or metric unit (`test_limitations_cannot_be_dropped_silently`, both projects, both commands).
- `EvaluationRecord` binds each partition's predictions (content digest, slide count and membership digest); the test membership must equal the record's (`check_evaluation`); `report` re-reads every predictions file and checks its digest, MIL dataset, split and checkpoint.
- Reports distinguish the official test population from the evaluated subset, label every metric slide-level, state that no patient-level prediction or metric exists, state model selection on validation only, and carry engineering status prominently.
- No historical schema changed: the facts live in the new companion documents.

## 13. Acceptance criteria traceability

| ID | Implementation | Evidence | Status |
|---|---|---|---|
| A1 | `research_project_sources.load_project`, domain contract values, `_prepare` | `tests/contract/test_research_project_contract.py` (30): deterministic ids; unknown/missing keys; unsupported values (cuda, mps, gpus, v2, exact@2, partitions, metrics, task type); one value one place; override rules; paths and variables; labels never inferred; roots; unreadable file | PASS |
| A2 | Layout, ownership, content-addressed artifacts | `test_independent_projects_do_not_touch_each_other` (different dataset, tissue, task; third project runs while both trees stay identical) | PASS |
| A3 | Service + CLI | `test_end_to_end_cpu_execution_through_the_cli[binary, multiclass]`, `test_reruns_reuse_finalized_artifacts`; §11 transcript | PASS |
| A4 | Generated `mil-experiment-config/1`, label and split tables | `test_generated_inputs_are_accepted_by_the_existing_stage_loaders` (existing loaders; `pathology-ai-mil dataset/split` reproduce the MIL dataset digest and split id) | PASS |
| A5 | `CachedStoreProvider` | `test_two_tasks_reuse_verified_embeddings_from_a_read_only_cache` (22 reused, 1 created, cache unchanged, same store ids), `test_corrupt_incomplete_and_incompatible_cached_stores_are_refused` | PASS |
| A6 | `project_workspace` | `tests/integration/test_research_project_isolation.py` (17): traversal, absolute, self, env roots; symlink escapes (root and artifact directory); nested projects; two projects on one root (relative, link, copied marker); incompatible metadata; never overwrites, idempotent; concurrent init (6 processes); inputs/outputs disjoint; read-only cache; no GPU path; CUDA refusal | PASS |
| A7 | Identity rules (§8) | `test_relocation_reproduces_every_scientific_identity`, `test_identity_consequences_of_each_change` (7), `test_a_new_encoder_checkpoint_changes_the_extraction` | PASS |
| A8 | Records, `_check_record`, `build_report` | `test_scientific_limitations_survive_execution_and_reporting`, `test_limitations_cannot_be_dropped_silently`, `test_evaluated_membership_must_match_the_record`, `tests/unit/test_research_project_records.py` (16) | PASS |
| A9 | Write-once publication; existing store and checkpoint guarantees | `test_missing_prerequisites_are_never_run_implicitly`, `test_a_failed_extraction_publishes_no_index_and_restarts_safely` (4 reused, 1 resumed, 19 created), `test_an_interrupted_training_publishes_nothing_and_restarts`, `test_a_busy_project_fails_fast` | PASS |
| A10 | No existing contract changed | Full suites (§14); C2 11/11; smoke listing; goldens | PASS (see §14) |

| Condition | Status |
|---|---|
| C-D1 | CPU v1 only; `device: cuda` refused at `validate` with no fallback; `gpus` ≠ 0 refused; no GPU inventory/supervisor import; SPEC-009 operator mode untouched. F-10-1 **DEFERRED → 010-004** |
| C-D3 | Task and class mapping outside `extraction_id` and store identities; two tasks reuse verified stores (A5) |
| C-D4 | Local command over local files; private per-project lock; reports state per-instance isolation; no service introduced |
| C-D5 | §12 |
| D-7 | Read-only cache within one instance; cross-researcher sharing not implemented |

## 14. Test counts

Evidence: `evidence/010-002/` (home and scratch paths replaced by `~`, `<scratch>`, `<worktree of c053afe>`, `<tmp>`; nothing else edited).

| Run | Static | Default | Extended (same six variables as Unit 010-001) | Integrity before / after |
|---|---|---|---|---|
| Step 0 at `c053afe` (`step0-*`) | clean; 333 formatted; mypy 230 files | **1328 passed, 97 skipped**, 0 failed | **1377 passed, 48 skipped**, 0 failed | C2 11/11; smoke listing identical (200 files) |
| Run 1 (`run1-*`) | clean; 342 formatted; mypy 239 files | 1415 passed, 97 skipped, 0 failed | **1 failed**, 1463 passed, 48 skipped | C2 11/11; smoke identical |
| **Final** (`final-*`) | clean; 347 formatted (incl. new Markdown); mypy 239 files | **1415 passed, 97 skipped**, 0 failed (642 s) | **1464 passed, 48 skipped**, 0 failed (719 s) | C2 11/11 (`14fd2818…3039`); smoke identical (200 files) |

**Run 1 failure (preserved).** `test_an_interrupted_training_publishes_nothing_and_restarts` (extended run only): `KeyError: 'code'`. The test picked `sorted(attempt records)[-1]`, but attempt ids are random, so it sometimes read the succeeded `extract` record instead of the interrupted `train` record. Test defect; product behaviour correct. Fixed (records selected by command; the same latent assumption fixed in the failed-extraction test), 5/5 targeted repeats passed, and both full suites were rerun (final row). `evidence/010-002/first-run-failures.txt`.

**Reconciliation.** Default: 1328 + 87 = 1415 passed; skips unchanged at 97. Extended: 1377 + 87 = 1464 passed; skips unchanged at 48 (19 one-CUDA-device, 11 multi-GPU, 7 Linux target host / Unit 005-C, 6 `PATHOLOGY_AI_UNI_CHECKPOINT` not configured, 2 V14/V15 Linux, 1 Linux platform, 2 in-memory reader cases). The 87 new tests: contract 30, isolation 17, integration 23, records 16, and one new parametrized case of `test_pipeline_documents_round_trip_and_validate` for the new pipeline file. None of them skips in either environment (the `czi` and `embedding` extras are installed in the development environment; they `importorskip` otherwise). No existing test changed outcome; no existing test file was edited. The SPEC-009 goldens, storage-format preservation, SurGen manifest rebuild, smoke-artifact verification and both real-fixture tests ran in the extended runs. The historical smoke pipeline was not rerun.

## 15. Remaining blockers and open items

- ~~G10-PROJECT review; ratification of P-1 … P-3~~ (done 2026-12-08, §17); Q-P4 … Q-P6 remain as recorded in TASK-010-002 §9.
- Unit 010-004: filesystem-type preflight (ADR-010B D4, D-13), explicit GPU grants (F-10-1, D-15); until then research projects are CPU-only and never acquire a GPU.
- Unit 010-003: format coverage (`generic-tiff`, multi-level / JPEG 2000 SVS); today only CZI and single-level SVS are extractable.
- Extraction is sequential in-process (Q-P5); no parallel instance path.
- Patient-level aggregation (D-9) not implemented; every metric is slide-level.
- Real-encoder validation: never claimed here; `PATHOLOGY_AI_UNI_CHECKPOINT` was not configured and no checkpoint was used or downloaded.

## 16. Recommendation for G10-PROJECT

**Recommend APPROVE WITH CONDITIONS**: every acceptance criterion A1 … A10 passes on synthetic CPU projects through the CLI, with C-D1, C-D4 and the C-D5 propagation met. Suggested conditions: (1) ratify P-1 (file name) and P-3 (engineering pipeline) or direct alternatives; (2) keep research projects CPU-only until Unit 010-004 enforces explicit grants; (3) require Unit 010-004's filesystem preflight before any notebook deployment.

**STOP for implementation review at G10-PROJECT.** Nothing of Unit 010-002 is committed or pushed.

---

## 17. G10-PROJECT decision and consolidation (TASK-010-003 §2–§5, 2026-12-08)

**Decisions.** G10-DATASET APPROVED. G10-PROJECT **APPROVED WITH CONDITIONS**. The results of §2 and §14 are accepted; the run-1 failure and its resolution stay preserved (`evidence/010-002/first-run-failures.txt`). P-1 APPROVED; P-2 and P-3 APPROVED WITH CONDITIONS (verified below). Recorded in ADR-010B D10, the contract reference §1 and §10, SPEC-010 §11 and §20, and TASK-010-002 §9.

### 17.1 Verification of the conditions

Each item was checked against the code and the tests, not against this report.

| # | Condition | Result | Evidence |
|---|---|---|---|
| 1 | Three identities | `config_id` = operational + scientific; `science_id` = every scientific value; `extraction_id` = encoder inputs only (dataset digest, pipeline digest, effective overrides, encoder, checkpoint digest, identity version) | `domain/research_project.py` `ScientificConfig` / `EffectiveConfig`; `test_identity_consequences_of_each_change` (7 cases) |
| 2 | Independence from relocation and naming | Project name, display name, description, artifact root and directory location change only `config_id` | `[project-name]`, `[description]`, `[artifact-root]`; `test_relocation_reproduces_every_scientific_identity` (same store ids, MIL dataset, split, experiment, checkpoint, predictions) |
| 3 | Embedding identity independent of task labels | Class names and mapping change `science_id`, not `extraction_id`; a second task reuses the stores | `[class-mapping]`; `test_two_tasks_reuse_verified_embeddings_from_a_read_only_cache` |
| 4 | Effective configuration and generated stage inputs | Both configurations written once per id; generated label, split and experiment files are content-addressed and re-read byte for byte by `evaluate`/`report` (`_experiment_inputs(write=False)` refuses differing bytes); the existing loaders reproduce the digests | `research_project_service.py` `_command`, `_experiment_inputs`; `test_generated_inputs_are_accepted_by_the_existing_stage_loaders` |
| 5 | Artifact-root ownership and isolation | Confinement after symlink resolution, disjoint inputs/outputs, no nesting, one owner per root (`link` marker) | `tests/integration/test_research_project_isolation.py` (17) |
| 6 | Concurrent initialization and mutation | Six concurrent `init` processes claim once; a second mutating command fails fast (exit 5) | `test_concurrent_initialization_claims_the_root_once`, `test_a_busy_project_fails_fast` |
| 7 | Read-only cache, complete store association | Cache opened read-only; a cached store is used only if its header equals the run's, it is finalized, its content re-verifies and its finalized manifest equals the derived one; corrupt/incomplete/incompatible stores refused; cache tree byte- and mtime-identical | `CachedStoreProvider`; `test_a_read_only_cache_is_never_written`, `test_corrupt_incomplete_and_incompatible_cached_stores_are_refused` |
| 8 | Official versus evaluated test population | Six `official_test_*` facts and the evaluated membership digest in the experiment record; reports show both | `ExperimentRecord.__post_init__`; `test_scientific_limitations_survive_execution_and_reporting` (official 6, evaluated 4) |
| 9 | Propagation of limitations | Bound-dataset + project + generated-split limitations required in the record; `evaluate`/`report` re-read the bound document and refuse a record that lost one | `_check_record`; `test_limitations_cannot_be_dropped_silently` |
| 10 | Tampered or incomplete provenance refused | Documents are digest-checked on read; a consistently re-signed record, evaluation record or predictions file that no longer matches is refused (`PROJECT_PROVENANCE`) | `test_limitations_cannot_be_dropped_silently`, `test_evaluated_membership_must_match_the_record`, **new** `test_records_checkpoints_and_predictions_are_bound_together` |
| 11 | No test-set use for selection or tuning | Training reads train and validation bags only (`_PartitionGuard` in `MILTrainingService.train`); early stopping metrics are validation metrics (`EarlyStopping`); reports state it | `application/mil_training.py`; `domain/mil_training.py`; `[model_selection]` in the report test |
| 12 | No implicit prerequisite execution | `train`/`evaluate`/`report` exit 4 without their inputs and create nothing | `test_missing_prerequisites_are_never_run_implicitly` |
| 13 | No silent device fallback | `device` other than `cpu` refused (`cuda` with C-D1 text); one value sets both extraction and training device | contract tests `test_unsupported_values_fail_closed`; `test_cuda_requests_are_refused_at_validate` |
| 14 | No unrestricted researcher GPU execution | `gpus` ≠ 0 refused; the project path imports no GPU inventory, supervisor or worker | `test_the_project_service_cannot_reach_host_gpus` |
| 15 | CPU scientific execution vs synthetic engineering evidence | `execution_status` is `engineering` when the project says so or the encoder is synthetic; reasons in the record and report; `research` needs a non-synthetic encoder and `intended_use: research` | `execution_status`; `test_status_is_engineering_for_synthetic_encoders_or_engineering_projects` |

**Association of record, checkpoint, predictions and bound dataset.** `_trained` rebuilds the MIL dataset and split through the existing builders, requires the written MIL dataset and split documents to have the same digests, finds the checkpoint by experiment identity, and `_check_record` requires the record to agree on `science_id`, bound digest, extraction index digest, MIL dataset digest, split digest, checkpoint id and digest, and the generated input digests. `report` additionally re-reads each predictions file and requires its content digest (= the evaluation record's), MIL dataset digest, split digest and checkpoint id to match. **New test** `test_records_checkpoints_and_predictions_are_bound_together`: a re-signed record naming another checkpoint (refused by `evaluate` and `report`), re-signed predictions (refused by `report`), a re-signed evaluation record naming another experiment record (refused by `evaluate` and `report`).

**Repeated evaluation and reporting.** A finalized evaluation record is read, verified (`check_evaluation`) and reused, never recomputed; every output goes through `write_once`/`write_bytes_once`, which accepts identical bytes and refuses different ones (`EXPERIMENT_CONFLICT`). **New test** `test_finalized_reports_are_never_replaced`: a second `report` accepts its identical report; after the report is replaced by a different (validly signed) document, `report` exits 3 and leaves that file untouched.

**P-2.** Responsibility boundaries: reference §10. The service holds no scientific rule: contract values, identities, record invariants and status are in `domain/research_project.py` (which imports only `domain`); binding, split, embedding, store, MIL training, selection and evaluation are the existing services, called unchanged (`git diff c053afe` is empty for them). The generated `mil-experiment-config/1` is parsed by the existing loader. Dependency rules unchanged (`tests/architecture`). No refactoring was done.

**P-3.** (a) The pipeline's placeholder `set-by-research-project` is not a digest: `torch-fixture` refuses it (`checkpoint sha256 must be 64 lowercase hex`, observed), and the project loader refuses any non-digest, including the unsubstituted `@FIXTURE_SHA256@`. (b) `extract` hashes the declared checkpoint and refuses other bytes before writing a store; the digest is an effective override, so it is in `extraction_id`, every store's run identity and the extraction index. (c) Fixture outputs are identified: stores carry the encoder name and `synthetic`; the index carries `encoder_synthetic`; status is `engineering` with the reason in records and reports. (d) A `torch-fixture` store cannot satisfy a UNI run (different encoder, checkpoint and pipeline digest in the run identity). (e) A different checkpoint changes `extraction_id` (`test_a_new_encoder_checkpoint_changes_the_extraction`). (f) No integrity check is bypassed: the same `verify_checkpoint` path as every encoder. (g) The examples need no manual edit of any generated artifact: `tests.project_support` substitutes the generated digest. **New test** `test_extraction_requires_the_declared_checkpoint`.

**Correction (checkpoint bytes).** §11 and the reference stated that fixture checkpoint bytes are "not deterministic across generations". That is inaccurate. `write_fixture_checkpoint` is seeded, so the weights never change; `torch.save` writes a ZIP archive whose member names carry the file's stem (`torch-fixture/data.pkl`), so the same weights saved under another file name have different bytes. Under one file name and one PyTorch version the bytes are identical: two independent materializations with PyTorch 2.14.1 gave the same SHA-256 (`e8bfa6be8b576191…`) and the same three ids. Bytes may differ between PyTorch versions. No identity contract requires byte-identical generation, and none is required now.

### 17.2 Traceability (A1 … A10, P-1 … P-3)

| ID | Requirement | Implementation | Tests | Status |
|---|---|---|---|---|
| A1 | Strict project contract | `research_project_sources.load_project`, domain values | contract tests (30) | PASS |
| A2 | Independent projects | layout, ownership, content-addressed artifacts | `test_independent_projects_do_not_touch_each_other` | PASS |
| A3 | CLI end to end on CPU | service + `pathology-ai-project` | `test_end_to_end_cpu_execution_through_the_cli[binary, multiclass]`, `test_reruns_reuse_finalized_artifacts` | PASS |
| A4 | Generated inputs accepted by existing stages | generated `mil-experiment-config/1`, label and split tables | `test_generated_inputs_are_accepted_by_the_existing_stage_loaders` | PASS |
| A5 | Verified embedding reuse | `CachedStoreProvider` | reuse and refusal tests | PASS |
| A6 | Isolation | `project_workspace` | isolation tests (17) | PASS |
| A7 | Identity rules | §8 | relocation, 7 identity cases, new checkpoint | PASS |
| A8 | Limitations and provenance | records, `_check_record`, `build_report` | A8 tests + record unit tests (16) + **3 new** (§17.1) | PASS |
| A9 | Restart and prerequisites | write-once publication, store and checkpoint guarantees | A9 tests | PASS |
| A10 | No existing contract changed | — | §17.3 suites; C2 11/11; smoke listing; goldens | PASS |
| P-1 | `research-project.yaml` canonical; SPEC-001 `project.yaml` discovery preserved | ADR-010B D10; reference §1 | `test_three_projects_with_stable_ids_independent_of_paths` (unchanged, passes) | APPROVED; recorded |
| P-2 | Infrastructure placement with domain rules in domain, no duplication, existing services reused, dependency rules unchanged | reference §10 | `tests/architecture/test_dependency_rules.py`; `git diff c053afe` empty for existing services | APPROVED WITH CONDITIONS; conditions verified |
| P-3 | Fixture pipeline engineering-only, placeholder never authorizes, checksum recorded and validated, outputs identified, identity changes, no bypass, no manual editing | ADR-010B D10; reference §10 | `test_extraction_requires_the_declared_checkpoint` (new), `test_a_new_encoder_checkpoint_changes_the_extraction`, `test_status_is_engineering_for_synthetic_encoders_or_engineering_projects` | APPROVED WITH CONDITIONS; conditions verified |

### 17.3 Consolidation validation

Production code unchanged since §14. Tests changed: `tests/integration/test_research_projects.py` gained 3 tests (no existing test changed). The full validation was rerun on a snapshot identical to the working tree (`diff -r` empty, environments as §14). Evidence: `evidence/010-002/consolidation-*.txt`.

| Run | Static | Default | Extended (same six variables) | Integrity before / after |
|---|---|---|---|---|
| Consolidation run 1 (`consolidation-run1-extended.txt`) | — | — | **1 failed**, 1466 passed, 48 skipped | C2 11/11; smoke identical |
| Consolidation run 2 (`consolidation-run2-extended.txt`) | — | — | **2 failed**, 1465 passed, 48 skipped | C2 11/11; smoke identical |
| **Consolidation final** (`consolidation-*.txt`) | clean; 347 formatted; mypy 239 files | **1418 passed, 97 skipped**, 0 failed (722 s) | **1467 passed, 48 skipped**, 0 failed (691 s, under `caffeinate -dims`) | C2 11/11 (`14fd2818…3039`) before and after every run; smoke listing identical (200 files) |

**Run 1 and run 2 failures (preserved).** Three SPEC-009 orchestration tests (`test_a02_a04_…[symlink-source-after-bind]`; then `test_failed_cancelled_or_pending_prerequisites_hold_or_block_mil` and `test_o6_crash_retries_are_bounded`) failed with one signature: the worker had written its result, the attempt's lease had expired and the job stayed `RUNNING` until the test's wall-clock deadline. Cause established from `pmset -g log`: the host entered macOS **idle sleep** (on AC) during each failing window (11:33–11:51, 12:03–12:19, 12:26–12:56); the supervisor and these tests use wall-clock deadlines, so a suspended host expires them. An isolated repeat that failed reported 190 s of pytest time for ~20 min of wall time. No Unit 010-002 or SPEC-009 code is involved (`git diff c053afe` is empty for orchestration, the tests and their harness). The final extended run prevented idle sleep and passed; every later run in this task uses `caffeinate`. `evidence/010-002/consolidation-first-run-failures.txt`. Open item for SPEC-009 deployment documentation: long validation runs need sleep prevention.

Reconciliation: default 1415 + 3 = 1418 passed, skips unchanged at 97; extended 1464 + 3 = 1467 passed, skips unchanged at 48. The historical smoke pipeline was not rerun.

### 17.4 Publication

Local commit `SPEC-010: integrate independent researcher project execution` (no trailer) after review of the complete diff against `c053afe` (text and small synthetic example definitions only: no dataset, WSI, checkpoint, embedding, credential or private information; evidence sanitized), published by a normal fast-forward push after verifying that `origin/main` = `c053afe` is its ancestor with no divergence. A commit cannot name its own hash: the revision is recorded as the Unit 010-003 baseline in the Unit 010-003 report and task document.
