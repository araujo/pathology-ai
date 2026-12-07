# Report: TASK-010-001 — Multi-Tissue Foundation (SPEC-010 Unit 001)

**Date:** 2026-12-06
**Baseline:** `main` at `c8aa285fb1f17e7d5d3d35d0f2a3a5f9036beeb3` (accepted published baseline)
**Authorization:** G10-ARCHITECTURE APPROVED WITH CONDITIONS; Unit 010-001 AUTHORIZED (2026-12-06)
**Gate:** G10-DATASET — **APPROVED WITH CONDITIONS** (2026-12-07); conditions verified and consolidated in §10; **final approval pending**
**Scope kept:** no AGDX access, no NVIDIA workload, no download, no real-cohort training, no SurGen retraining, no SPEC-008 or C2-bound change, default identity version 1, no Unit 010-002 … 010-006, no SPEC-011, F-B7 and F-10-1 untouched. Nothing committed or pushed. C2 paused; Phase D unstarted; G9-GPU-VALIDATION PENDING.

> Engineering validation only. Every dataset, label and model in the tests is synthetic, except the read-only projection of the committed SurGen manifest v1 and the opt-in real-image fixtures F-CZI-01 / F-SVS-01, which were only probed and hashed.

---

## 1. Summary

A researcher can now describe a WSI dataset once in a task-agnostic manifest (`pathology-ai.dataset/1`: YAML descriptor + pinned CSV table), validate it (structure, files, content format, checksums), bind it to a binary or multiclass task with an explicit raw-value → class mapping, and obtain the inputs the existing stages consume (extraction slide list, SPEC-007 label table, SPEC-007 split table) without writing code. Official splits are preserved; a new hybrid strategy keeps the official test partition and draws validation by patient. SurGen is reachable through a read-only `cohort/1` → `dataset/1` projection.

All acceptance criteria A1–A8 are met (§6). Results: **1322 passed, 97 skipped** in the default environment and **1371 passed, 48 skipped** with the SurGen roots, smoke artifacts and real fixtures set. Every C2-bound file is byte-identical to Step 0.

## 2. Step 0 — baseline at `c8aa285`

| Check | Result |
|---|---|
| HEAD / tree | `c8aa285`; clean apart from the SPEC-010 planning documents |
| Full suite, default environment | **1264 passed, 95 skipped** (585 s) — identical to the 005-A record |
| C2 binding | `c2-binding.json` SHA-256 `14fd2818ceec5c424f17700473d07c2c713567066ab866ceb72ff377bf0d3039`; **11/11** bound files match their pins |
| SPEC-009 goldens | Reproduced inside the baseline suite (`goldens-v1.json`, `goldens-v2.json`, `goldens-v2-enforced.json`, storage goldens) |

The extended-environment baseline was not re-run before the change (see §5.2).

## 3. What was implemented

| Module | Content |
|---|---|
| `domain/dataset_contract.py` (new) | `DatasetManifest` (`dataset/1`), `DatasetSlide`, `LabelField`, `AnnotationRef`, `PatientIdentity`, `ImageIdRule`, `image_id_for` (`lowercase@1`), `build_dataset` (canonical ordering), `from_cohort` (read-only `cohort/1` projection) |
| `domain/task_binding.py` (new) | `TaskBinding`, `SplitRequest`, `BoundRecord`, `BoundDataset` (`bound-dataset/1`), `bind`, the `official-test+group-stratified@1` strategy |
| `application/dataset_service.py` (new) | `DatasetService`: `describe`, `check_files` (existence, root confinement, content probe, reader availability, SHA-256), `bind`, `slide_list`, `label_table`, `split_table`; `FormatSupport` / `FormatStatus` |
| `infrastructure/dataset_sources.py` (new) | `load_dataset` (YAML + pinned CSV, strict keys and columns), `load_binding` (`task-binding/1`), write-once documents and tables, `load_store_map` |
| `infrastructure/format_support.py` (new) | Format code vocabulary and reader support statuses (mirrors the capability matrix) |
| `domain/errors.py` (additive) | `DATASET_CONTRACT`, `LABEL_MAPPING`, `PATIENT_IDENTITY`, `PATIENT_LABEL_INHERITANCE`, `UNSUPPORTED_TASK`, `DATASET_FORMAT` |
| `cli.py` (additive), `pyproject.toml` | `pathology-ai-dataset {validate, describe, bind, from-cohort, slide-list, label-table, split-table}` |
| Docs | `.claude/architecture/010-dataset-contract.md` (reference); TASK-010-001 §12 (resolutions); SPEC-010 §17 and ADR-010B D8 (D-13 … D-15) |

No existing type, schema, digest, reader, identity or numerical path was changed. `domain/mil.py` was not modified: the hybrid split re-implements the `generate_split` assignment rule over the official training patients using the existing `rank` function.

## 4. Decisions taken during implementation and deviations from TASK-010-001 §5

| # | Topic | What was done | Why |
|---|---|---|---|
| I-1 | **Format vocabulary location (Q-D5)** | The task placed `FORMAT_CODES` in the domain. It now lives in `infrastructure/format_support.py` and is injected into `DatasetService`; the domain only checks a code's form (`[a-z0-9][a-z0-9.-]{0,63}`); `load_dataset` and `from-cohort` refuse unknown codes | The existing architecture test `test_core_has_no_hardcoded_dataset_vendor_model_or_target` forbids vendor and format names (`czi`, `zeiss`, `aperio`, `openslide`, `surgen` …) in `domain`, `ports` and `application`. It failed on the first draft; the rule was kept, the design moved |
| I-2 | **Status of slides without a class** | Excluded raw values and missing labels under `exclude` are bound as SPEC-007 **`unlabeled`**, with the reason (`excluded_value:<raw>`, `missing_label`) kept in the bound record only. The task text said `excluded` | SPEC-007 `SlideLabel` defines `excluded` as a *labelled* slide withheld from supervised use (it requires a value). A slide with no class in the task is `unlabeled` (inference only). Using `excluded` would have needed a fabricated label |
| I-3 | **`DatasetService` constructor** | `DatasetService(formats, backends=None, hasher=None)`; `describe` is an instance method | Consequence of I-1 |
| I-4 | **Additional CLI commands** | `label-table` and `split-table` added beside the planned commands | The generators of §5.4 need a CLI surface to be usable before Unit 010-002 |
| I-5 | **Patient-level field with one slide per patient** | Allowed without declared inheritance | Generalises the SPEC-008 rule: a case label applies to a slide when the case has exactly one slide in scope |
| I-6 | **Validation of a re-signed edited document** | Decoding re-runs domain validation, so a re-signed edit raises the domain's own typed error (e.g. `GROUP_LEAKAGE`), not only `DATASET_CONTRACT` | Existing `read_document` behaviour |
| I-7 | **Annotation columns** | One annotation per slide in the CSV form (the domain supports several) | Kept the table flat; several annotations per slide can be added without a schema change to the domain |

**Conditions C-D1 … C-D5.** The authorization refers to "conditions C-D1 through C-D5" of TASK-010-001. No such conditions exist in TASK-010-001, the spec, the ADRs, the readiness report or anywhere else in the repository. They were not invented; the documented task (§3 constraints, §8 acceptance) was applied. **Open for the reviewer:** supply C-D1 … C-D5 if they exist, so they can be checked against this implementation.

## 5. Regression evidence

### 5.1 Final suites

| Run | Environment | Result |
|---|---|---|
| Default | no optional roots | **1322 passed, 97 skipped** (571 s), 0 failed |
| Extended | `PATHOLOGY_AI_SURGEN_UPSTREAM`, `PATHOLOGY_AI_SURGEN_LEGACY`, `PATHOLOGY_AI_SMOKE_E2E_ROOT`, `PATHOLOGY_AI_SMOKE_E2E_LISTING` (`009-smoke-e2e-listing-a680a938.sha256`), `PATHOLOGY_AI_WSI_FIXTURE_CZI`, `PATHOLOGY_AI_WSI_FIXTURE_SVS` | **1371 passed, 48 skipped** (646 s), 0 failed |
| Lint / format / types | `ruff check .`, `ruff format --check` (230 files), `mypy` strict (230 source files) | clean. **Correction (2026-12-07):** 230 is mypy's count; a full-tree `ruff format --check .` (ruff 0.17.1 also checks Python code fences in Markdown) flagged the §5 sketch of TASK-010-001. Fixed in §10.6 |
| Architecture rules | `tests/architecture` | pass (after I-1) |

### 5.2 Reconciliation

- **Default:** 1264 + 58 = 1322 passed; 95 + 2 = 97 skipped. The 60 new tests add 58 passes and 2 skips (`test_real_czi_fixture`, `test_real_svs_fixture`, opt-in). No existing test changed outcome.
- **Extended:** 1371 passed, 48 skipped of the same 1419 tests. No SurGen-rebuild, smoke-artifact or real-fixture test was skipped. The remaining 48 skips are hardware (`BLOCKED BY HARDWARE`: CUDA / multi-GPU), platform (`BLOCKED BY PLATFORM: Linux`), the unset UNI checkpoint (`PATHOLOGY_AI_UNI_CHECKPOINT`, not configured: no checkpoint was used or downloaded), and the by-design in-memory reader cases. This environment also sets the real-image fixtures, so it is not directly comparable with the 005-A "SurGen + smoke" record (1266/93); no extended baseline was taken at Step 0.
- Evidence: `.claude/reports/evidence/010-001/` (`step0-default.txt`, `final-default.txt`, `final-extended.txt`).

### 5.3 Preserved artifacts

| Artifact | Evidence |
|---|---|
| C2-bound files (11) and `c2-binding.json` | 11/11 match their pins after implementation and both suite runs; `c2-binding.json` SHA-256 `14fd2818…3039` unchanged |
| SurGen manifest v1 rebuild (opt-in) | `test_manifest_v1_rebuilds_from_the_pinned_sources` in the extended run |
| SPEC-009 goldens v1 / v2 / v2-enforced, storage goldens | Reproduced in both final runs |
| Smoke E2E artifacts (`a680a938` listing) | `test_smoke_e2e_artifacts.py` in the extended run |
| `projects/` | `git status`: no change under `projects/` |
| Default identity version | 1 (no identity code touched) |

### 5.4 SurGen projection (CLI evidence, read-only, scratchpad output)

`pathology-ai-dataset from-cohort --manifest projects/cohorts/surgen-msi/manifests/v1/cohort-manifest.json --root surgen --format zeiss-czi …`

| Field | Value |
|---|---|
| Dataset | `surgen-msi@1`, `pai-dataset-305d5b295c3259abb197a82ac7a0b04f` |
| Slides / patients | 820 / 820 (one eligible slide per case under D-2) |
| Official split | train 490, validation 165, test 165 (equal to the cohort's imported split) |
| Provenance | cohort digest `854f009f…5a3c`, approved decision ids, label-authority decision |
| Limitations carried | the cohort's own limitations (two assays, reused benchmark, inferred case disjointness, provisional records) plus "200 excluded_missing_label records omitted" and "820 provisional records: checksums must be verified before extraction" |
| Checksums recorded | 0 (manifest v1 records no verified image), so `slide-list` refuses extraction until checksums are verified, as intended |
| Unknown format `czi` | refused, `DATASET_FORMAT`, exit 3 |

## 6. Acceptance criteria (G10-DATASET)

| ID | Criterion | Result | Evidence |
|---|---|---|---|
| A1 | A synthetic dataset with several slides per patient is validated, bound binary and multiclass, trained and evaluated on CPU (v1) with no code change | **Met** | `test_binary_hybrid_split_trains_and_evaluates_on_cpu` (AUROC ≥ 0.7 on test), `test_multiclass_generated_split_with_the_same_code` (accuracy > 1/3); synthetic groups have 1–3 slides |
| A2 | No patient in two partitions under any strategy; a leaking official split is refused, not repaired | **Met** | `test_patient_spanning_official_partitions_is_refused_not_repaired`, `test_validation_is_patient_disjoint_…`, `test_bound_dataset_refuses_a_leaking_record_set`, partition checks in the end-to-end test |
| A3 | Official test preserved exactly by `external@1` and the hybrid strategy | **Met** | `test_external_split_is_imported_unchanged`, `test_official_test_is_preserved_exactly`, end-to-end `split.members(TEST) == official test` |
| A4 | Missing labels, unmapped values, undeclared fields, missing patient ids, undeclared inheritance and unsupported formats each fail with their typed error | **Met** | `LABEL_MAPPING`, `DATASET_CONTRACT`, `PATIENT_IDENTITY`, `PATIENT_LABEL_INHERITANCE`, `DATASET_FORMAT`, `UNSUPPORTED_TASK` tests in `test_dataset_contract.py`, `test_task_binding.py`, `test_dataset_formats.py` |
| A5 | Dataset, bound and MIL digests deterministic and independent of root paths | **Met** | `test_digest_is_independent_of_row_order_and_location`, `test_two_bindings_…_deterministic`, `test_hybrid_is_deterministic_and_seeded`, `test_generated_tables_load_through_the_existing_spec007_loaders` (same MIL digest by direct and table paths) |
| A6 | SurGen adapter reproduces eligible records and split of manifest v1; C2-bound files byte-identical | **Met** | `test_projection_reproduces_the_eligible_records_and_imported_split` (hashes before/after equal the pins); §5.3 |
| A7 | Goldens reproduce; existing assertions unchanged; identity version 1; dependency rules pass | **Met** | §5.1, §5.3; no existing test file edited |
| A8 | Suite counts with environment; new tests pass; no new runtime dependency | **Met** | §5.1; dependencies unchanged (`pyyaml`, `numpy`; torch only through the existing optional extra in tests) |

## 7. Tests added (60)

| File | Tests | Covers |
|---|---|---|
| `tests/unit/test_dataset_contract.py` | 20 | Loader and manifest rules, digest independence, patient identity modes, paths, image ids, labels, official split, provenance, metadata and annotations |
| `tests/unit/test_task_binding.py` | 17 | Mapping, exclusions, missing labels, filters, inheritance, unsupported tasks, the three split strategies, bound-dataset invariants |
| `tests/unit/test_hybrid_split.py` | 4 | Official test preserved, patient-disjoint stratified validation, determinism and seeding, too few patients |
| `tests/contract/test_dataset_documents.py` | 5 | Write-once documents and tables, edited and re-signed documents, pinned table, unknown keys and columns |
| `tests/integration/test_dataset_formats.py` | 6 | Generated CZI content and checksum checks, format mismatch, unrecognised content with status, missing file, checksum mismatch, symlink escape; F-CZI-01 and F-SVS-01 opt-in |
| `tests/integration/test_surgen_dataset_adapter.py` | 2 | Read-only SurGen projection and binding; format never guessed |
| `tests/integration/test_dataset_onboarding.py` | 6 | CPU training end to end (binary hybrid, multiclass generated), SPEC-007 loader round trip, store refusals, two projects without interference, CLI |
| `tests/dataset_support.py` | — | Synthetic dataset and binding writers |

Real-fixture runs: `test_real_czi_fixture` and `test_real_svs_fixture` passed with the fixtures set (6/6 in `test_dataset_formats.py`).

## 8. Known limitations

- **Format coverage is unchanged** (Unit 010-003): only CZI and single-level Aperio SVS are supported; `generic-tiff` (CAMELYON, PANDA) is declared-but-unsupported and refused before extraction.
- **Store discovery is manual:** `label-table` needs an `image_id,store_id` table. Unit 010-002 derives it from the project's store root.
- **The experiment config is still written by hand** from the printed `label_source` / `label_source_version` and the split file (reference §5). Unit 010-002 generates it.
- **Content probing is header-level:** it does not prove the whole file decodes; that remains the reader's job at extraction.
- **No GPU behaviour is exercised.** F-10-1 (explicit GPU grants) is Unit 010-004; F-B7 is a pre-certification correction.
- **Excluded raw values become `unlabeled`** in SPEC-007 terms (I-2); reports must read the reason from the bound dataset.

## 9. Open items for the reviewer (2026-12-06; resolved 2026-12-07)

1. C-D1 … C-D5: supplied by the reviewer on 2026-12-07 and recorded (SPEC-010 §18, ADR-010A conditions, ADR-010B D9, TASK §13). Verified in §10.
2. I-1 approved; I-2 approved with conditions (§10.1).
3. G10-DATASET: approved with conditions; final approval pending (§10.9).

## 10. Implementation review and final consolidation (2026-12-07)

### 10.1 Review decisions applied

| Item | Decision | Applied |
|---|---|---|
| G10-ARCHITECTURE | Approved with conditions | SPEC-010 §11 ledger |
| G10-DATASET | Approved with conditions, subject to this consolidation | SPEC-010 §11; final approval pending |
| Reported results (1264/95 → 1322/97 default; 1371/48 extended; 60 tests; C2 11/11; goldens) | Accepted | Kept as §5. The extended runs are **not comparable** with the 005-A extended record (different fixture environment) |
| I-1 Format support outside the core | Approved | No change needed: `infrastructure/format_support.py` injected; `test_core_has_no_hardcoded_dataset_vendor_model_or_target` passes |
| I-2 Unlabeled versus excluded | Approved with conditions | Four categories kept distinct and serialized (reference §2); unknown values fail closed; official-test loss now counted (§10.2) |
| C-D1 … C-D5 | Record and verify | Recorded; verified in §10.3 |

### 10.2 Findings and minimum corrections (all within Unit 010-001)

| # | Finding | Condition | Correction | Code |
|---|---|---|---|---|
| R-1 | `lowercase@1` is not namespace-qualified: two datasets with the same slide id derive the same image id, and slide ids that differ only in case are refused rather than distinguished | C-D2 | New rule **`namespaced@1`** = `<slug>-<first 32 hex of SHA-256("pathology-ai.image-id/namespaced@1" \n dataset_id \n slide_id)>`; `lowercase@1` kept for ids already in use (SurGen); `ImageId` grammar unchanged; normative definition in ADR-010A D6 | `domain/dataset_contract.py` (`ImageIdRule.NAMESPACED_V1`, `image_id_for(…, namespace)`), `infrastructure/dataset_sources.py` (passes the dataset id) |
| R-2 | An official test slide that loses its class (missing label under `exclude`, excluded value) or falls outside the filters left the evaluated test set without any record of how many and why | Review item 6, I-2 | Derivation records `official_test_digest` (whole official membership), `official_test_slides`, `…_evaluated`, `…_missing_label`, `…_excluded_value`, `…_filtered_out`; a limitation is added when the evaluated set is smaller | `domain/task_binding.py` (`_account_official_test`) |
| R-3 | The bound dataset copied the `slide_is_patient` limitation as text only: no machine-readable patient-identity or metric-unit fact, and a re-signed bound document could drop the limitation | C-D5 | Derivation records `patient_identity` and `metric_unit: slide`; under `slide_is_patient` a second limitation (slide-level metrics, no patient-level independence claim) is added; `BoundDataset` refuses a document without these facts or limitations (on construction and on read) | `domain/task_binding.py` |
| R-4 | C-D3 and review items 3 and 7 had no direct test | C-D3 | Tests added (§10.5) | tests only |

`bound-dataset/1` and `dataset/1` are new in this unit and uncommitted, so adding derivation keys and a rule value changes no historical artifact. No `cohort/1`, `mil-dataset/1`, `mil-split/1`, embedding, checkpoint or prediction schema, digest or identity changed (`git diff c8aa285` is empty for `domain/{embedding,mil,mil_training,orchestration,cohort,ids}.py`, `application/mil_training.py`, `infrastructure/embedding_store.py`).

### 10.3 Traceability matrix

Status: PASS, FAIL, DEFERRED (owner unit named), NOT APPLICABLE (N/A).

**Acceptance criteria**

| ID | Implementation | Evidence | Status |
|---|---|---|---|
| A1 | `dataset_contract`, `task_binding`, `dataset_service`, `dataset_sources`; CPU v1 training via existing services | `test_binary_hybrid_split_trains_and_evaluates_on_cpu`, `test_multiclass_generated_split_with_the_same_code` | PASS |
| A2 | `DatasetManifest._check_patients`, `BoundDataset` `_check_disjoint`, `_hybrid` by patient | `test_patient_spanning_official_partitions_is_refused_not_repaired`, `test_bound_dataset_refuses_a_leaking_record_set`, `test_validation_is_patient_disjoint_stratified_and_near_its_fraction`, partition checks in the CPU test | PASS |
| A3 | `bind` (`external@1`, hybrid); `_account_official_test` | `test_external_split_is_imported_unchanged`, `test_official_test_is_preserved_exactly`, `test_official_test_membership_is_accounted_for`, CPU test `members(TEST) == official test` | PASS |
| A4 | Typed errors in `domain/errors.py`; loader and binding refusals | Tests for `LABEL_MAPPING`, `DATASET_CONTRACT`, `PATIENT_IDENTITY`, `PATIENT_LABEL_INHERITANCE`, `DATASET_FORMAT`, `UNSUPPORTED_TASK` (§7) | PASS |
| A5 | `digest()` over path-free bodies; `SlideBatch.digest` binds ids and checksums | `test_digest_is_independent_of_row_order_and_location`, `test_hybrid_is_deterministic_and_seeded`, `test_generated_tables_load_through_the_existing_spec007_loaders`, `test_relocated_roots_change_only_the_operational_locator` | PASS |
| A6 | `from_cohort` (read-only, `lowercase@1`) | `test_projection_reproduces_the_eligible_records_and_imported_split` (820 slides, 490/165/165, historical image ids, C2 hashes before = after = pins); §10.6 integrity | PASS |
| A7 | No change to goldens, identity code or dependency rules | Goldens tests in both suites; `tests/architecture`; identity default `application/mil_training.py:292`, `infrastructure/mil_config.py:92` | PASS |
| A8 | — | §10.6 counts with environment; `pyproject.toml` adds a script entry only | PASS |

**Conditions**

| ID | Implementation | Evidence | Status |
|---|---|---|---|
| C-D1 | CPU-only unit; no CUDA, inventory, grant or harness change; separate gates in SPEC-010 §11 | Diff review §10.7 (no change under `infrastructure/gpu_inventory.py`, `tests/hardware_support.py`, supervisor); SPEC-010 §11, §18; ADR-010B D9 | PASS for 010-001. F-10-1 **DEFERRED → 010-004**; F-B7 **DEFERRED → pre-certification** (SPEC-009 P-3) |
| C-D2 | `namespaced@1` (R-1); SurGen on `lowercase@1` | `test_namespaced_image_ids` (pinned encoding; valid `ImageId`; slide ids kept; `S00_0`/`s00_0` distinct; `:` handled; relocation, label change and version change invariant; other `dataset_id` disjoint; duplicate and forged ids refused); SurGen historical ids test; ADR-010A D6 | PASS (after correction) |
| C-D3 | Dataset holds raw labels; bindings interpret; no task value reaches the slide list or store | `test_two_task_bindings_share_identical_extraction_inputs` (binary vs multiclass on two fields: identical `SlideBatch` and digest), `test_two_tasks_reuse_the_same_verified_embeddings` (two tasks: same `(slide, store)` pairs and compatibility key, `verify` passes), `test_patient_level_labels_need_declared_inheritance`, `test_missing_label_refuse_and_exclude`, `test_binary_binding_maps_excludes_and_records_patients` | PASS |
| C-D4 | Nothing centralized introduced (local CLI and files only) | Diff review §10.7; ADR-010B D9 | PASS for 010-001. Requirements **DEFERRED → 010-002, 010-004** |
| C-D5 | R-3; `slide_is_patient` explicit (no default for `patient_identity`) | `test_slide_is_patient_is_declared_and_carries_its_limitation`, `test_slide_is_patient_limitations_survive_binding_and_serialization` (write/read dataset and bound documents; facts; both limitations; `label_source_version` = `bound_id`; dropping refused) | PASS within 010-001. Propagation into experiments and reports **DEFERRED → 010-002** |

**Open questions of TASK-010-001**

| ID | Implementation | Evidence | Status |
|---|---|---|---|
| Q-D1 YAML + CSV | `load_dataset` | `tests/contract/test_dataset_documents.py` | PASS |
| Q-D2 Hybrid via bound document + `import_split` | `bind` derivation; `BoundDataset.assignment` | `test_binary_hybrid_split_trains_and_evaluates_on_cpu`; `mil-split/1` untouched | PASS |
| Q-D3 `slide_is_patient` declared only | `PatientIdentity`, loader | `test_slide_is_patient_is_declared_and_carries_its_limitation` | PASS |
| Q-D4 Content probe | `DatasetService._check` | `test_declared_format_must_match_the_content`, `test_unrecognised_content_reports_the_declared_format_status`, real fixtures (extended) | PASS |
| Q-D5 Vocabulary location | `infrastructure/format_support.py` (I-1) | `test_core_has_no_hardcoded_dataset_vendor_model_or_target` | PASS (approved deviation) |
| Q-D6 SurGen in the default suite | `test_surgen_dataset_adapter.py` (no opt-in) | Runs in the default suite | PASS |

**Decisions D-1 … D-15**

| ID | Relevance to 010-001 | Evidence | Status |
|---|---|---|---|
| D-1 CPU release first | Unit is CPU-only | CPU training tests; no GPU code | PASS; GPU release **DEFERRED → G10-RELEASE-GPU** |
| D-2 YAML + CSV | Loader | as Q-D1 | PASS |
| D-3 `slide_is_patient` | Domain + binding | as C-D5 | PASS |
| D-4 Hybrid split | `official-test+group-stratified@1` | `tests/unit/test_hybrid_split.py` | PASS |
| D-5 Format fixtures | Formats | — | N/A (010-003) |
| D-6 Multilabel / ordinal deferred | Refusal only | `test_unsupported_task_types_are_refused_not_substituted` | PASS (refusal); **DEFERRED → 010-005, 010-006** |
| D-7 Embedding reuse within an instance | Reuse across tasks shown by verification | `test_two_tasks_reuse_the_same_verified_embeddings` | PASS (mechanism); instance cache **DEFERRED → 010-002** |
| D-8 Identity v1 default | Unchanged | A7 | PASS |
| D-9 Patient-level aggregation later | Patient-level fields need declared inheritance; `metric_unit: slide` | `test_patient_level_labels_need_declared_inheritance`, C-D5 test | PASS; aggregation **DEFERRED** (later unit) |
| D-10 Patient grouping mandatory | Every split groups by patient | A2 | PASS; site-held-out **DEFERRED** (after R1) |
| D-11 Source protection | — | — | N/A (010-004) |
| D-12 New project contract | — | — | N/A (010-002) |
| D-13 Local WSI sources | Roots are local paths; filesystem-type preflight not in this unit | — | **DEFERRED → 010-004** |
| D-14 Certification scope | — | — | N/A (deployment phase) |
| D-15 Explicit GPU grants | — | — | **DEFERRED → 010-004** (F-10-1) |

No item is FAIL.

### 10.4 Additional verification

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Read-only SurGen adapter preserves historical image identities | PASS | The five smoke E2E store manifests carry `sr1482_40x_he_t130_01`, `…t156_01`, `…t224_01`, `…t368_01`, `sr386_40x_he_t558_01`; the projection reproduces them (`HISTORICAL_IMAGE_IDS` in the adapter test) and uses `lowercase@1` |
| 2 | 820-slide view keeps the official 490/165/165 split | PASS | Adapter test asserts 820 and `{train: 490, validation: 165, test: 165}`; bound with `external@1`, all 165 official test slides evaluated |
| 3 | Source paths and root bindings cannot silently change the verified input | PASS | Paths are outside every digest; the slide list carries the manifest SHA-256 (`test_relocated_roots_change_only_the_operational_locator`: equal batch digests, disjoint locators); a different file fails `validate --verify-checksums` (`test_missing_files_checksum_mismatch_and_root_escape`) and extraction-time binding (`test_a_checksum_mismatch_is_refused_and_nothing_remains`, `tests/integration/test_orchestration_source_integrity.py`) |
| 4 | Explicit exclusions distinguishable from missing labels | PASS | Reasons `excluded_value:<raw>` vs `missing_label`, raw value kept (`test_binary_binding_maps_excludes_and_records_patients`, `test_missing_label_refuse_and_exclude`); counted separately for the official test (`test_official_test_membership_is_accounted_for`); survive write/read (`test_documents_round_trip_and_are_write_once`) |
| 5 | Unknown label values refused | PASS | `test_unmapped_raw_values_are_listed_and_refused` |
| 6 | Official test membership not silently changed by label filtering | PASS (after R-2) | `test_official_test_membership_is_accounted_for`: 6 official, 1 evaluated, 1 missing, 2 excluded, 2 filtered; digest of the whole membership; limitation; evaluated ⊆ official |
| 7 | Generated stage inputs accepted by existing loaders | PASS | Slide list → `domain.orchestration.parse_slide_rows`; label and split tables → `infrastructure.mil_config.load_labels` / `load_split_table` and `MILDatasetService.build` (same digest by both paths) |
| 8 | Dataset and task limitations bound to the scientific identities | PASS | Dataset limitations in the dataset digest; bound limitations and derivation in the bound digest; SPEC-007 records name the bound document (`label_source_version` = `bound_id`), which enters the MIL dataset digest |
| 9 | Historical 200-file smoke listing digest unchanged | PASS | `review-integrity.txt`: listing identical to `009-smoke-e2e-listing-a680a938.sha256` before and after; `test_smoke_e2e_artifacts.py` in the extended run |
| 10 | All 11 C2-bound files unchanged | PASS | `review-integrity.txt`: 11/11 before and after; `c2-binding.json` `14fd2818…3039` |
| 11 | Default identity version remains 1 | PASS | `identity_version: Literal[1] = 1` (`application/mil_training.py:292`), `identity_version: int = 1` (`infrastructure/mil_config.py:92`); no identity code in the diff |

### 10.5 Tests added in the review (6; total for the unit 66)

| File | Test |
|---|---|
| `tests/unit/test_dataset_contract.py` | `test_namespaced_image_ids` |
| `tests/unit/test_task_binding.py` | `test_two_task_bindings_share_identical_extraction_inputs`, `test_relocated_roots_change_only_the_operational_locator`, `test_official_test_membership_is_accounted_for`, `test_slide_is_patient_limitations_survive_binding_and_serialization` |
| `tests/integration/test_dataset_onboarding.py` | `test_two_tasks_reuse_the_same_verified_embeddings` |

Changed (Unit 010-001 tests, not baseline tests): the expected derivation in `test_generated_split_records_no_assignment` (two new keys); the SurGen adapter test gained the 820 / 490/165/165, historical-id and official-test assertions. No test that exists at `c8aa285` was edited.

### 10.6 Validation evidence

Production code changed (R-1, R-3), so every check was rerun. Evidence: `.claude/reports/evidence/010-001/review-*.txt`. In these files the home directory was replaced by `~`; nothing else was edited.

| Run | Environment | Result |
|---|---|---|
| Static | `ruff check .`; `ruff format --check .` (333 files: 232 Python + 101 Markdown); `mypy` strict | clean; clean; no issues in 230 source files |
| Full suite run 1 (`review-run1-*`) | default / extended | **1 failed**, 1327 passed, 97 skipped / **1 failed**, 1376 passed, 48 skipped. The failure was `test_core_has_no_hardcoded_dataset_vendor_model_or_target[domain]`: the new docstring named the historical dataset. The docstring was reworded with no logic change, and everything was rerun |
| **Final default** (`review-default.txt`) | No optional roots | **1328 passed, 97 skipped**, 0 failed (612 s) |
| **Final extended** (`review-extended.txt`) | Same six variables as the 2026-12-06 extended run: `PATHOLOGY_AI_SURGEN_UPSTREAM`, `PATHOLOGY_AI_SURGEN_LEGACY`, `PATHOLOGY_AI_SMOKE_E2E_ROOT`, `PATHOLOGY_AI_SMOKE_E2E_LISTING` (`009-smoke-e2e-listing-a680a938.sha256`), `PATHOLOGY_AI_WSI_FIXTURE_CZI`, `PATHOLOGY_AI_WSI_FIXTURE_SVS` | **1377 passed, 48 skipped**, 0 failed (644 s) |
| Integrity (`review-integrity.txt`), before and after both final runs | — | C2: `c2-binding.json` `14fd2818ceec5c424f17700473d07c2c713567066ab866ceb72ff377bf0d3039`, **11/11** bound files match their pins. Smoke E2E tree: listing **identical** to `a680a938` (200 files). The historical smoke pipeline was not rerun |

Reconciliation: default 1322 + 6 = 1328 passed, skips unchanged at 97. Extended 1371 + 6 = 1377 passed, skips unchanged at 48, same fixture configuration as the 2026-12-06 extended run, so these two extended runs are comparable with each other. Neither is comparable with the 005-A extended record. In the extended run the SurGen manifest v1 rebuild (`test_surgen_cohort_manifest.py`), the smoke-artifact verification, storage-format preservation, the SPEC-009 goldens and both real-fixture tests ran; no opt-in test was skipped. First-run failures of the review, and the note on the 2026-12-06 architecture violation (raw output not kept at the time), are in `review-first-run-failures.txt`. The 2026-12-06 evidence files are unchanged.

### 10.7 Diff review against `c8aa285`

`git diff c8aa285` plus untracked files, reviewed file by file:

| Group | Files | Review |
|---|---|---|
| Modified, additive only | `cli.py` (`dataset_main`, +209/−0), `domain/errors.py` (6 error classes), `pyproject.toml` (one `[project.scripts]` entry) | No removed line; no dependency added |
| Modified, governance | `.claude/architecture/project-roadmap.md` (authorized roadmap + two status lines), `.claude/specs/009-multi-gpu-execution-architecture.md` (P-1 … P-4 decision log) | As authorized |
| New code | `domain/dataset_contract.py`, `domain/task_binding.py`, `application/dataset_service.py`, `infrastructure/dataset_sources.py`, `infrastructure/format_support.py` | Unit 010-001 scope; no GPU, inventory, grant, harness, reader, identity, numerics, MIL or cohort module touched |
| New tests | `tests/dataset_support.py`, `tests/{unit,contract,integration}/test_dataset_*`, `test_task_binding.py`, `test_hybrid_split.py`, `test_surgen_dataset_adapter.py` | Synthetic data, or the committed SurGen manifest read-only |
| New documents | SPEC-010, ADR-010A, ADR-010B, `010-dataset-contract.md`, TASK-010-001, readiness assessment, this report, `evidence/010-001/` (text logs only) | — |
| Excluded / absent | Datasets, WSIs, checkpoints, embeddings, credentials, binaries | None in the change set (checked by file type). No home path or host name in committed files |
| Unchanged | `projects/**` (C2-bound files included), `tests/fixtures/spec009/*`, every file existing at `c8aa285` other than the five above | `git status` |

**Commit history.** `a1e05ae` (*"Readiness assessment done"*, 10:30, already on `origin/main`) was committed and pushed by the owner during the first full-suite run of this review. It is a snapshot of the work in progress. At that commit:
- `domain/dataset_contract.py` still holds the docstring that fails `test_core_has_no_hardcoded_dataset_vendor_model_or_target[domain]`;
- `review-default.txt` is the complete run-1 default output, with the failure; `review-extended.txt` and `review-integrity.txt` are partial run-1 outputs. The final files replace them under the same names, and the run-1 outputs are kept as `review-run1-*`;
- `review-default.txt` line 3 contains the local home path (pytest `rootdir`).

Main had no commit with Unit 010-001 passing until the local commit *"SPEC-010: implement canonical multi-tissue dataset foundation"*, which carries the docstring fix, the final evidence (home path replaced by `~`) and this report. The diff above was reviewed against `c8aa285` over both commits. History was not rewritten and nothing was force-pushed.

### 10.8 Documents updated

SPEC-010 (header, §5, §11 gate ledger, §14, new §18 conditions), ADR-010A (status, D3, D4, D5, D6, conditions), ADR-010B (status, D9), TASK-010-001 (status, §13; §5 sketch fences relabelled `text`), this report, `.claude/architecture/010-dataset-contract.md` (§1.1 identity, §2 label categories, derivation, limitations), `.claude/architecture/project-roadmap.md` (two status lines).

### 10.9 Status

G10-ARCHITECTURE: approved with conditions. G10-DATASET: approved with conditions; every applicable Unit 010-001 condition passes; **final approval pending**. G9-GPU-VALIDATION: PENDING. C2 paused; Phase D unstarted. No Unit 010-002 … 010-006, SPEC-011, AGDX, NVIDIA, download, retraining, SPEC-008 or C2-bound change; default identity version 1.

**STOP for final G10-DATASET approval.**
