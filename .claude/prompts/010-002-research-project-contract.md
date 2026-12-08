# TASK-010-002 — Research Project Contract and Pipeline Integration (SPEC-010 Unit 002)

**Status:** **Complete** (implemented 2026-12-07; consolidated 2026-12-08 under TASK-010-003 §2–§5). G10-ARCHITECTURE: approved with conditions. G10-DATASET: **APPROVED** (final, 2026-12-07). G10-PROJECT: **APPROVED WITH CONDITIONS** (2026-12-08; P-1 approved, P-2 and P-3 approved with conditions, all verified: report §17). Report: `.claude/reports/010-002-implementation-report.md`; reference: `.claude/architecture/010-research-project-contract.md`.
**Authorization:** TASK-010-002 (2026-12-07): Unit 010-002 AUTHORIZED FOR IMPLEMENTATION; publication of `c053afe` authorized.
**Closes:** SPEC-010 objective 4 (research project contract), the C-D5 propagation deferred by Unit 010-001, the C-D1/C-D4 requirements ADR-010B D9 assigns to Unit 010-002, D-7 (embedding reuse within an instance), D-12 (new project contract).
**Gate on completion:** G10-PROJECT
**Baseline:** `main` at `c053afec1ebd0fd73720ddcb554c5d4be1b7e221` (accepted consolidated Unit 010-001 baseline; published 2026-12-07 by fast-forward `a1e05ae..c053afe`)

## 1. Authoritative documents

- SPEC-010 (§7 research project contract, §8 isolation, §11 gates, §13 SPEC-011 interface, §18 conditions)
- ADR-010A (dataset contract, task binding, identity), ADR-010B (independent instances, D1 layout, D5 isolation, D9 C-D1/C-D4)
- `.claude/architecture/010-dataset-contract.md` (Unit 010-001 reference)
- SPEC-003 … SPEC-009 contracts: readers, preprocessing, streaming embedding, encoders, MIL (`mil-experiment-config/1`, `mil-dataset/1`, `mil-split/1`, checkpoints), SPEC-009 storage, identity and numerics (N-4 … N-8, Q-N6, I-6)

## 2. Objective

Connect the existing components through one declarative contract, `pathology-ai.research-project/1`, and a CLI, `pathology-ai-project {init, validate, plan, extract, train, evaluate, report}`, so that each researcher configures and runs independent experiments without changing framework code or editing intermediate tables.

## 3. Hard constraints

**Preserve:** every SPEC-008 and C2-bound file (11/11) and `c2-binding.json`; the historical 200-file smoke listing (`a680a938`); identity and storage goldens; the default identity version 1; the SPEC-001 `ProjectDefinition` contract; every existing schema and digest (`dataset/1`, `bound-dataset/1`, `mil-*`, stores, checkpoints, predictions).

**Do not:** redesign readers, preprocessing, patch extraction, encoders, MIL architectures, classifiers, metrics, stores or orchestration; implement Units 010-003 … 010-006, SPEC-011 or a Makefile; touch AGDX, NVIDIA workloads, downloads, real-cohort training or SurGen; authorize scientific CUDA; add automatic CUDA→CPU fallback; implement F-10-1; expose a researcher path that can acquire host GPUs; add centralized services; commit or push Unit 010-002 before review; add Co-Authored-By trailers.

## 4. Step 0 — baseline (`c053afe`)

Ruff, format, strict mypy, default suite, extended suite (same six variables as Unit 010-001), goldens (inside the suites), C2-bound integrity, smoke listing. Recorded in report §2 and `evidence/010-002/step0-*`.

## 5. Design (as implemented; the reference is normative)

| Concern | Decision |
|---|---|
| Contract | One strict YAML file, `research-project.yaml` (§2 of the reference). `task`/`labels`/`filters`/`split` are parsed by the existing task-binding parser; `mil.training` is validated by the existing `mil-experiment-config/1` loader |
| Precedence | Pipeline definition → researcher overrides (existing keys, same type) → project-set keys (`embed.device`, `embed.checkpoint_sha256`); the two sets are disjoint, a value declared twice is refused |
| Identities | Operational project identity; `config_id` (complete effective configuration); `science_id` (scientific values only); `extraction_id` (encoder inputs only); existing artifact identities unchanged; generated experiment named after the task id |
| Layout | `artifacts/{datasets,splits,stores,checkpoints,predictions,runs,reports}` + `.project/owner.json` + `.locks/`; every file write-once and content- or identity-addressed |
| Isolation | Root strictly inside the project directory (symlinks resolved); inputs and outputs disjoint; nested projects refused; ownership claimed once; project lock; private to the instance |
| Reuse | Project store root, then a read-only cache matched by exact store header + finalized + verified content + equal finalized manifest; never by name |
| Execution | Identity version 1, CPU, in-process, one slide at a time; WSI sources bound and SHA-256-verified per slide; no GPU inventory or supervisor |
| Provenance | `project-extraction/1`, `project-experiment/1`, `project-evaluation/1`, `project-report/1`; records refuse to exist without the C-D5 facts |
| Service location | `infrastructure/research_project_service.py` (composes file-backed adapters, like SPEC-009 orchestration); platform and MIL services injected by `bootstrap.build_research_projects` |

## 6. Acceptance criteria (G10-PROJECT)

| ID | Criterion | Tests |
|---|---|---|
| A1 | A valid project loads deterministically; invalid, conflicting, missing and unknown fields produce typed refusals | `tests/contract/test_research_project_contract.py` (30) |
| A2 | Two projects with different datasets, tissues and tasks operate independently; no project modifies another's artifacts | `test_independent_projects_do_not_touch_each_other` |
| A3 | Synthetic binary and multiclass projects run through the project CLI: extraction, training, checkpoint loading, predictions, evaluation, reports; labelled synthetic/engineering | `test_end_to_end_cpu_execution_through_the_cli[binary, multiclass]`, `test_reruns_reuse_finalized_artifacts` |
| A4 | Generated configurations and inputs are accepted by existing loaders and services; no manual editing | `test_generated_inputs_are_accepted_by_the_existing_stage_loaders` |
| A5 | Two task bindings with identical encoder inputs reuse verified embeddings; corrupt or incompatible stores refused | `test_two_tasks_reuse_verified_embeddings_from_a_read_only_cache`, `test_corrupt_incomplete_and_incompatible_cached_stores_are_refused` |
| A6 | Path escapes, foreign ownership, overlapping roots and cache writes refused | `tests/integration/test_research_project_isolation.py` (17) |
| A7 | Equivalent inputs reproduce identities; relocation changes none; scientific changes change the expected ones | `test_relocation_reproduces_every_scientific_identity`, `test_identity_consequences_of_each_change` (7), `test_a_new_encoder_checkpoint_changes_the_extraction` |
| A8 | Limitations, split provenance, official versus evaluated test membership and metric unit survive execution and reporting | `test_scientific_limitations_survive_execution_and_reporting`, `test_limitations_cannot_be_dropped_silently`, `test_evaluated_membership_must_match_the_record`, `tests/unit/test_research_project_records.py` |
| A9 | Failed stages publish no invalid finalized artifact; restart respects storage and training guarantees | `test_missing_prerequisites_are_never_run_implicitly`, `test_a_failed_extraction_publishes_no_index_and_restarts_safely`, `test_an_interrupted_training_publishes_nothing_and_restarts`, `test_a_busy_project_fails_fast` |
| A10 | SPEC-008 and SPEC-009 contracts and regression artifacts unchanged | Full default and extended suites; C2 11/11; smoke listing; goldens |

## 7. Deliverables

Implementation and tests; `.claude/architecture/010-research-project-contract.md`; `projects/research-examples/synthetic-{binary,multiclass}/research-project.yaml`; `pipelines/wsi-patch-embedding-fixture.v1.yaml`; SPEC-010 and gate ledger; ADR-010B D1/D5 amendment; `.claude/reports/010-002-implementation-report.md`; `.claude/reports/evidence/010-002/`.

## 8. Stop conditions

STOP after implementation, validation and the report, for implementation review at G10-PROJECT. No commit or push of Unit 010-002 before review. *(Met 2026-12-07. G10-PROJECT approved with conditions 2026-12-08; consolidation and publication authorized by TASK-010-003 §5.)* G9-GPU-VALIDATION PENDING; C2 paused; Phase D unstarted.

## 9. Unresolved decisions (for the reviewer)

| ID | Question | Current state |
|---|---|---|
| Q-P1 | Project file name `research-project.yaml` instead of ADR-010B D1's `project.yaml` | **Resolved (P-1 APPROVED, 2026-12-08)**: `research-project.yaml` is canonical; ADR-010B D10; SPEC-011 uses it. Earlier state: Implemented (deviation P-1): the SPEC-001 loader reads every `projects/**/project.yaml` as a `ProjectDefinition` (`test_three_projects_with_stable_ids_independent_of_paths` asserts exactly three). ADR-010B D1 amended; ratification requested |
| Q-P2 | Service location: `infrastructure/` rather than `application/` | **Resolved (P-2 APPROVED WITH CONDITIONS, 2026-12-08)**: boundaries verified and documented (reference §10). Earlier state: Implemented (deviation P-2), following the SPEC-009 Unit 004 precedent. Moving it needs ports for project files, documents, stores, locks and source binding |
| Q-P3 | Engineering pipeline `wsi-patch-embedding-fixture@1.0.0` in `pipelines/` | **Resolved (P-3 APPROVED WITH CONDITIONS, 2026-12-08)**: conditions verified (reference §10; report §17). Earlier state: Added (deviation P-3): override semantics forbid adding keys, so the `torch-fixture` encoder needs its own definition (as `tests/embedding_support.with_embed_config` notes). Its placeholder digest never verifies. Alternative: test-only definition root |
| Q-P4 | A store id present in both the project root and the cache | Extraction prefers the project root; MIL training then refuses the ambiguity (`NumpyBagSource`, existing rule). Preferring one root silently is not implemented |
| Q-P5 | Parallel extraction for independent instances | Not implemented: sequential in-process v1. SPEC-009 orchestration requires identity v2 (engineering-only) and GPU slots (F-10-1, Unit 010-004) |
| Q-P6 | Filesystem-type preflight of the artifact root, cache and WSI roots (ADR-010B D4, D-13) | Not in this unit: Unit 010-004 (preflight) |
