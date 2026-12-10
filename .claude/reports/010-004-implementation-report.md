# Report: TASK-010-004 — Unit 010-003 Consolidation and Unit 010-004 Independent Researcher Execution

**Date:** 2026-12-09
**Authority:** `.claude/prompts/010-004-independent-instance-execution.md` (persisted verbatim before any code change)
**Published baseline (TASK-010-004 §1):** `2b592ef`. **Unit 010-003 consolidation commit:** `bd4a938` (fast-forward `2b592ef..bd4a938`) = **Unit 010-004 baseline**.
**Gate:** G10-INSTANCE — **APPROVED** (final, TASK-011-000, 2026-12-10; earlier: APPROVED WITH CONDITIONS, TASK-010-004-C, 2026-12-09). Conditions C-I1 … C-I5 consolidated in **Part C** (§12 onwards), which supersedes §6, §7 and §9 where they differ; closure recorded in **Part D** (§23 onwards). Unit 010-004: **APPROVED**. Consolidation commit `5fd3cd1` and the documentation closure commit published by fast-forward (§24).
**Consolidation authority:** `.claude/prompts/010-004-C-instance-consolidation.md` (TASK-010-004-C, persisted verbatim).
**Files changed (as committed in `5fd3cd1`, vs `bd4a938`; `git diff --stat`): 31 files, 9 modified, 22 added, +4629 / −128 lines.** Modified: `cli.py`, `domain/errors.py`, `domain/research_project.py`, `infrastructure/{project_workspace,research_project_service,research_project_sources}.py`, ADR-010B, SPEC-010, roadmap. Added: `infrastructure/{instance,gpu_grant}.py`; `tests/contract/{test_gpu_grants,test_instance_preflight}.py`; `tests/integration/{test_independent_instances,test_extraction_index_compatibility,test_researcher_profile_activation}.py`; this report; `011-researcher-interface-inventory.md`; the persisted TASK-010-004-C; 12 sanitized evidence files (`evidence/010-004/{final,c-final}-{default,extended,extended-real,integrity,static}.txt`, `development-first-runs.txt`, `c-first-runs.txt`). *The line first written here (before Part C) listed only the Unit 010-004 working tree as "uncommitted"; it is replaced by the committed figures (§23.2).*
**Kept:** no AGDX access, SSH, inventory or NVIDIA workload; CUDA never initialized; F-B7 not implemented; SPEC-009 005-B/005-C not executed; no download; no real-cohort training or SurGen retraining; no C2, SPEC-008 or default-identity change; no runtime dependency; no SPEC-011, Makefile or central service. G9-GPU-VALIDATION PENDING; C2 paused; Phase D unstarted.

---

## 1. Unit 010-003 consolidation (TASK-010-004 §2–§3)

Full record: report 010-003 Part C (§20–§24). Outcomes:

| Condition | Outcome | Evidence |
|---|---|---|
| C-F1 spatial consistency | **Met.** Single-downsample mapping error is linear in position, below one pixel of the level at its far edge, never accumulated across levels; separate from the ≤ 0.5 level-0 px sub-pixel decoder translation. Real fixtures registered against level 0: no drift on integer-ratio levels (≤ 5 px at ds 16, ≤ 2.5 µm; F-SVS-04 ≤ 3 px, 0.75 µm); F-TIFF-01 L5–L8 drift as predicted (max 137 level-0 px = 0.53 level-8 px; spacing unknown). Mask, plan, read, provenance and stored coordinates agree exactly. No new coordinate contract | `evidence/010-004/cf1-spatial-consistency.txt`; `tests/integration/test_spatial_consistency.py` |
| C-F2 identity and cache | **Met.** Corrections reach the run identity through plan and patch-manifest digests; a store written under the 2b592ef geometry is never reused; `ADAPTER_VERSION` unchanged (shared with CZI). Limitation: a project's own pre-upgrade extraction index is reused as-is | `tests/integration/test_reader_identity_compatibility.py` |
| C-F3 generic TIFF eligibility | **Met.** Detection / engineering extraction / real-fixture conformance / scientific eligibility separated; research projects refuse unverified formats and non-real variants at `extract` and `train`; 0.05–20 µm/px ratified as adapter policy | `tests/integration/test_scientific_format_eligibility.py` |
| C-F4 JPEG colour | **Risk existed** (Aperio tile declaring YCbCr: silent max error 139); per-tile check extended to Aperio; real fixtures unaffected | `evidence/010-004/cf4-aperio-jpeg-colour.txt`; `test_an_aperio_tile_contradicting_photometric_is_refused_before_decoding` |
| C-F5 documentation | **Met.** Reports, matrices, ledger, roadmap reconciled; Part A marked historical; no dataset certified | report 010-003 §24 |

First-run failures of the consolidation (test and probe defects; the C-F1 bound derivation): `evidence/010-004/consolidation-first-runs.txt`.

### 1.1 Consolidation validation (same environments as Unit 010-003-B; `caffeinate -dims`)

| Run | Result | vs accepted 010-003 (1536/157, 1589/104, 1645/48) |
|---|---|---|
| Static | ruff clean; 361 formatted; mypy strict 249 files | +4 test files |
| Default | **1547 passed, 161 skipped**, 0 failed | +11 / +4 (new C-F tests; 4 real registrations skip without fixtures) |
| Extended, previous fixtures | **1600 passed, 108 skipped**, 0 failed | +11 / +4 |
| Extended + all real fixtures | **1660 passed, 48 skipped**, 0 failed | +15 / 0 (same 48 long-standing skips) |
| C2 / smoke (before and after) | 11/11 (`14fd2818…3039`); listing identical to `a680a938` (200 files) | unchanged |

Evidence: `evidence/010-004/consolidation-{static,default,extended,extended-real,integrity}.txt`. Detail and reconciliation: report 010-003 §25.

### 1.2 Publication

Diff against `2b592ef` reviewed (56 files: code, `tifffile` dev dependency, tests, documents, sanitized evidence, the persisted TASK-010-004); no WSI, checkpoint, embedding, prediction, credential, machine path or private data; no Unit 010-004 code. `origin/main` = `2b592ef` (0 ahead / 0 behind) before the commit. Commit **`bd4a938`** "SPEC-010: certify WSI format variants and spatial compatibility", no trailer; normal push `2b592ef..bd4a938`. Baseline measurement at `bd4a938` = the consolidation runs above (the commit is byte-identical to the validated tree).

## 2. Unit 010-004 — what was built

| Area | File | Change |
|---|---|---|
| Errors | `domain/errors.py` | `GpuGrantError` (`GPU_GRANT`, a `ResourceUnavailableError`), `InstancePreflightError` (`INSTANCE_PREFLIGHT`) |
| Instance and preflight | `infrastructure/instance.py` (new) | `$PATHOLOGY_AI_INSTANCE_ROOT` (absolute, existing, owned by the user, not group/world-writable); filesystem policy (`classify`); `preflight`: writable roots (artifact root, instance root) and read roots (dataset, WSI roots, cache): filesystem verdict, write / read permission, ownership, storage reserve, extraction upper-bound estimate, instance lock-namespace state. Imports no GPU module |
| GPU grants | `infrastructure/gpu_grant.py` (new) | grant file `pathology-ai.gpu-grant/1`; `effective_grant` (intersection rule, conflicts refused); `select_gpus` (`none`, `all` = grant, count ≤ grant; identifiers refused; no CPU fallback); instance lock namespace (`<root>/locks`, private mode, conflicting `$PATHOLOGY_AI_DEVICE_LOCK_DIR` refused) |
| Supervisor CLI | `cli.py` `_orchestrate_slots` | `pathology-ai-orchestrate run|reconcile`: with `$PATHOLOGY_AI_INSTANCE_ROOT`, slots from the explicit grant only, private namespace, shared mode refused, preflight of the run directory and instance root; without it, the previous code path verbatim (operator mode, A7) |
| Project file | `infrastructure/research_project_sources.py` | optional `artifacts.ephemeral_storage_acknowledged` (bool, default false; operational, in no digest) |
| Project service | `infrastructure/research_project_service.py` | `init` and every mutating command run the preflight and refuse (`INSTANCE_PREFLIGHT`, exit 3) before taking the project lock; `validate` reports `preflight` (filesystems, storage, instance); extraction estimate from the effective pipeline (`plan`/`embed` `max_patches`, `embed.embedding_dim`) with the existing `estimate_extraction_bytes` |
| Domain text | `domain/research_project.py` | `ExecutionResources` docstring and the `resources.gpus` refusal text no longer describe grants as future work (tokens asserted by existing tests kept) |
| Inventory | `.claude/architecture/011-researcher-interface-inventory.md` (new) | SPEC-011 interface inventory (§10) |

Reused, not re-implemented: `restrict_to_visible`, `build_slots`, `validate_namespace` (SPEC-009 inventory and locks), `NETWORK_FILESYSTEMS`, `filesystem_type`, `capacity` (SPEC-009 filesystems), `StorageReserve`, `estimate_extraction_bytes` (SPEC-009 orchestration), the 010-002 project lock, ownership marker, layout confinement and cache provider, the SPEC-005 chunk-resumable stores and the SPEC-007 training path. No second orchestration subsystem and no coordination service.

## 3. Architecture decisions taken in this unit (for review)

| # | Decision | Reason |
|---|---|---|
| I-1 | **Instance profile = `$PATHOLOGY_AI_INSTANCE_ROOT`.** Unset: SPEC-009 behaviour unchanged | ADR-010B D1/D2; A7 |
| I-2 | **A grant file naming a GPU outside `CUDA_VISIBLE_DEVICES` is refused** (not silently intersected) | D-15 says neither can widen the other; TASK §5.6 "conflicting grants fail closed". Equivalent to the intersection whenever the file is consistent |
| I-3 | **`--gpus all` with an empty grant is refused** in the instance profile (request `none` for CPU-only) | §5.3, §5.12: `all` must never turn into a silent CPU-only run |
| I-4 | **Requests in the instance profile are `none`, `all` or a count; UUIDs and indexes are refused** | §5.10: the grant decides which devices; the environment's own `CUDA_VISIBLE_DEVICES` may still use indexes |
| I-5 | **GPU grants are not part of the research project path.** Projects stay CPU-only (`resources.gpus: 0`); the project service imports no GPU inventory (the 010-002 invariant test still holds); grants govern the supervisor's instance profile | C-D1, N-6: there is no scientific GPU path to grant to. Consequence: project `validate` does not report a grant |
| I-6 | **Linux work-root allowlist ext4 / XFS for the instance preflight**; tmpfs / overlay only with the project acknowledgement; every other type (btrfs, zfs, FUSE, …) refused; macOS APFS / HFS+ accepted as the engineering host (warning). SPEC-009 `require_local` (denylist) unchanged for operator mode | §6 "supported Linux work-root policy remains local ext4/XFS"; "unknown types must not be assumed safe". No conflict with approved policies found (ADR-010B D4 refuses network and unknown types; this is the stricter instance reading) |
| I-7 | **Read roots (dataset, WSI roots, cache) follow the same filesystem policy**; network → "remote WSI sources are refused in R1 (D-13)" | D-13, Q-V16 |
| I-8 | **Storage: refusal only at or below the reserve; the upper-bound estimate is a warning.** Reserve from `$PATHOLOGY_AI_STORAGE_RESERVE_BYTES` (absolute) or the SPEC-009 default max(10 GiB, 5 %) | §6 "estimates are estimates, not quotas"; an upper bound (every slide at its patch budget) would otherwise refuse realistic runs |
| I-9 | **Preflight applies to every project, with or without an instance root** | ADR-010B D4 ("the project validate step checks the filesystem of … every artifact root") |
| I-10 | **The acknowledgement lives in the project file** (`artifacts.ephemeral_storage_acknowledged`) and is operational (no digest) | ADR-010B D4 names the project file; storage type never changes a result |

## 4. Acceptance traceability (A1 … A20)

| ID | Criterion | Evidence | Status |
|---|---|---|---|
| A1 | No grant → zero GPUs | `test_gpu_grants::test_no_grant_means_zero_gpus`; `test_instance_profile_selects_only_granted_gpus` (scenario 8) | PASS |
| A2 | Empty / disabled visibility exposes nothing | `test_empty_or_disabled_visibility_exposes_no_gpu[-, -1, ' , ']` (also with a grant file) | PASS |
| A3 | Single and multiple grants respected | `test_single_and_multiple_gpu_grants_are_respected`; CLI scenario 7 (2 of 8) | PASS |
| A4 | Excess, invalid identifiers, conflicts refused | `test_excess_requests_invalid_identifiers_and_conflicts_are_refused`; CLI scenarios 9–10 | PASS |
| A5 | `all` = granted devices only | A3 tests; CLI `--gpus all` with a 2-GPU grant → the 2; empty grant → refused | PASS |
| A6 | Grant file cannot widen the environment | scenario 10 at function and CLI level (refused, `GPU_GRANT`) | PASS |
| A7 | Operator-managed behaviour unchanged | `test_operator_managed_behaviour_is_unchanged`; existing SPEC-009 orchestration suites unchanged and passing | PASS |
| A8 | Unsupported filesystems and remote sources refused | `test_instance_preflight::test_filesystem_policy` (18 cases), `test_remote_sources_and_network_artifacts_are_refused`, `test_ephemeral_storage_needs_an_acknowledgement…`; CLI `test_the_project_cli_applies_the_storage_preflight` | PASS (filesystem types injected; APFS real) |
| A9 | Storage and permission failures actionable | `test_storage_reserve_and_estimates`, `test_permissions_and_ownership_are_refused_with_reasons` (messages name the root, the cause and the remedy) | PASS |
| A10 | Path / symlink escape, foreign ownership refused | existing `test_research_project_isolation` (`test_artifact_roots_never_escape_the_project`, `test_symbolic_link_escapes_are_refused`, `test_two_projects_never_share_an_artifact_root`, `test_incompatible_existing_metadata_is_never_adopted`); new OS-ownership and instance-root checks | PASS |
| A11 | Two independent projects concurrently, separate roots and namespaces | `test_independent_instances::test_two_instances_run_two_projects_concurrently` (two processes, overlapping execution intervals asserted, disjoint trees) | PASS |
| A12 | Lock contention prevents concurrent writes | `test_contention_and_an_interrupted_extraction_recover_safely` (extract and train while a holder runs → exit 5 `PROJECT_BUSY`); existing `test_a_busy_project_fails_fast`, SPEC-009 store-lock tests | PASS |
| A13 | Interrupted extraction recovers safely | same test: SIGKILL in the 2nd store → finalized store byte-identical, no index, attempt `started` only; re-run = 1 reused, 1 resumed, rest created; existing SPEC-009 hard-kill tests | PASS |
| A14 | Interrupted MIL follows restart semantics | `test_an_interrupted_training_restarts_from_the_beginning` (SIGKILL in epoch 3 → nothing published; re-run from epoch 0 = same checkpoint id as an uninterrupted run); existing `test_an_interrupted_training_publishes_nothing_and_restarts` | PASS |
| A15 | Stores verified before reuse; incompatible/modified refused | C-F2 tests; existing `test_two_tasks_reuse_verified_embeddings…`, `test_corrupt_incomplete_and_incompatible_cached_stores_are_refused` | PASS |
| A16 | Scientific CUDA refused, no fallback | existing `test_cuda_requests_are_refused_at_validate`; `test_the_project_service_cannot_reach_host_gpus` (still holds: project path imports no GPU module); instance `select_gpus` refusals | PASS |
| A17 | Unverified formats / engineering artifacts not silently scientific | C-F3 tests (`test_scientific_format_eligibility`, 4) | PASS |
| A18 | Binary and multiclass CPU workflows functional | existing `test_research_projects` end-to-end; A11 runs both examples through all six commands | PASS |
| A19 | Identities, storage goldens, C2, smoke unchanged | goldens in every suite; C2 11/11 and listing before/after (§6) | PASS |
| A20 | SPEC-011 inventory complete and grounded | `.claude/architecture/011-researcher-interface-inventory.md` (keys, codes and enums verified against the code; two wrong codes found and corrected during writing) | PASS (document; completeness is for the architect's review) |

## 5. Integration scenarios (TASK-010-004 §11.1)

| # | Scenario | Test |
|---|---|---|
| 1 | Two CPU projects, different synthetic tissue datasets (breast, lung) | `test_two_instances_run_two_projects_concurrently` |
| 2 | Different classification tasks (binary, multiclass) | same |
| 3 | Concurrent, separate processes, separate instance namespaces | same (barrier start; overlapping intervals; instance root per process) |
| 4 | Contention for the same project | `test_contention_and_an_interrupted_extraction_recover_safely` |
| 5 | Interrupted extraction → recovery | same (SIGKILL) |
| 6 | Interrupted MIL → documented restart | `test_an_interrupted_training_restarts_from_the_beginning` (SIGKILL) |
| 7 | 8 fake GPUs, explicit grant of 2 | `test_single_and_multiple_gpu_grants_are_respected`, `test_instance_profile_selects_only_granted_gpus` |
| 8 | Same inventory, no grant | `test_no_grant_means_zero_gpus`, CLI test |
| 9 | Request above the grant | `test_excess_requests…`, CLI test |
| 10 | Grant file widening the environment | `test_excess_requests…`, CLI test |
| 11 | Scientific refusal of an unverified format variant | `test_scientific_format_eligibility` (generic TIFF; single-level JPEG 2000 Aperio) |

All executed; none requires NVIDIA hardware.

## 6. Validation

All runs under `caffeinate -dims`, same environments as §1.1, on the Unit 010-004 tree. Evidence: `evidence/010-004/final-*.txt` (sanitized).

| Run | Baseline `bd4a938` | Unit 010-004 | Δ |
|---|---|---|---|
| Static | 361 formatted; mypy 249 | ruff clean; **368** formatted; mypy strict **254** files, no issues (after the fix below) | +2 modules, +3 test files, +2 (format count includes Markdown fences) |
| Default | 1547 / 161 | **1586 passed, 161 skipped**, 0 failed (784 s) | +39 / 0 |
| Extended, previous fixtures | 1600 / 108 | **1639 passed, 108 skipped**, 0 failed (842 s) | +39 / 0 |
| Extended + all real fixtures | 1660 / 48 | **1699 passed, 48 skipped**, 0 failed (907 s) | +39 / 0 |
| Architecture tests, identity and storage goldens | pass | pass (inside every suite) | — |
| C2 (before and after) | 11/11 | **11/11** (`14fd2818…3039`) | — |
| Smoke listing (before and after) | identical | **identical** to `a680a938` (200 files); not rerun | — |

**Reconciliation.** +39 tests, all passing in every environment, no new skip: `test_gpu_grants` 10, `test_instance_preflight` 24 (18 filesystem-policy cases + 6), `test_independent_instances` 5. No existing test changed outcome; no existing test edited. Skips unchanged by category.

**First-run failures** (all test defects): `evidence/010-004/development-first-runs.txt`. One finding after the full suites: strict mypy reported 2 `attr-defined` errors in `tests/integration/test_independent_instances.py` (monkeypatch through names the module does not export). Fixed by string targets; that file re-run (5 passed) and ruff / format / mypy re-run clean. The full suites were **not** re-run after this test-only change.

## 7. Known limitations

- **No real notebook environment was used.** Filesystem types other than APFS were injected in tests; AGDX filesystem types, GPU grant model, container / MIG use and session lifetime remain UNVERIFIED.
- **Fake GPU inventories only.** Grant tests do not initialize CUDA and are not hardware certification.
- **Cross-researcher coordination is not provided:** private namespaces coordinate one instance; GPU exclusivity and storage quotas belong to the notebook environment. Checks are application-level, not OS security.
- **Storage:** `statvfs` free space does not see per-user quotas; the reserve default (max(10 GiB, 5 %)) may refuse small notebooks until `$PATHOLOGY_AI_STORAGE_RESERVE_BYTES` is set; the extraction estimate is unavailable for pipelines that declare no `embedding_dim` (the UNI pipeline).
- **Persistence:** the framework does not guarantee that project or artifact directories survive notebook termination; the ephemeral acknowledgement is not a deployment certification. *Clarified (TASK-011-000):* the acknowledgement permits engineering execution only; the code states this in a preflight warning but does not force `execution_status: engineering` (inventory §7, finding R-11-6).
- **MIL training** restarts from epoch 0 after interruption (no optimizer-state continuation).
- ~~**C-F2 limitation:** a project's own extraction index written before the 010-003 upgrade is reused as-is (no such project known).~~ Resolved by C-I1 (§13): every reusing command verifies the index against the current reader.
- **UNI research projects** were not executed end to end (no checkpoint configured; no download authorized). *Correction (C-I5): no test validates a UNI project; a manual check showed `validate` reports no blocker when no UNI checkpoint is declared (inventory §3.7).*

## 8. Deviations from TASK-010-004

- **GPU grants are enforced in the supervisor's instance profile, not in research projects** (I-5): research projects have no GPU path (C-D1, N-6). TASK §5 is met where GPUs are actually selected.
- **Project `validate` does not report the GPU grant**, to keep the 010-002 invariant that the project path imports no GPU inventory.
- **Instance lock namespace for projects is checked, not created**: projects use their project lock; the namespace is created (0700) by the supervisor's instance profile.
- **Remote filesystems were not mounted**: filesystem types are injected in tests; the macOS host (APFS) exercises the real lookup.
- **ENOSPC during extraction was not tested**; the warning text states the behaviour of the write-once, atomic stores without claiming a tested out-of-space run.
- One existing domain message reworded (`resources.gpus`), keeping the tokens existing tests assert; no existing test edited.

## 9. Unresolved decisions

- I-1 … I-10 (§3) for ratification.
- D-14 (certification scope of the actual notebook environment) stays open for the researcher deployment phase.

## 10. Remaining prerequisites for a researcher GPU release (G10-RELEASE-GPU)

1. F-B7 correction (hardware-validation harness).
2. SPEC-009 Unit 005-B (AGDX inventory) in the researcher deployment phase.
3. SPEC-009 Unit 005-C (hardware validation).
4. A certification scope covering the actual notebook environment (containers, MIG / vGPU if used; D-14).
5. G9-GPU-VALIDATION.
6. A separate scientific-CUDA authorization (N-6).

Also for deployment (not GPU-specific): confirmation that AGDX notebooks offer local ext4/XFS storage for the instance root, the artifact roots and the WSI sources (else only acknowledged engineering use on tmpfs/overlay is possible), and the persistence model of those directories.

## 11. Recommendation

**G10-INSTANCE: APPROVE WITH CONDITIONS** (the architect decides).

Basis: A1–A19 PASS with executed tests in all three environments (0 failures, +39 tests, skips unchanged); A20 delivered for review; all eleven integration scenarios executed with real processes where the task asks for them; C2, smoke listing, goldens and default identity unchanged; no centralized service, no second orchestration subsystem, no runtime dependency.

Proposed conditions:
1. Ratify I-1 … I-10 (§3), in particular I-2 (grant-file conflicts refused rather than intersected), I-5 (grants apply to the supervisor's instance profile; projects remain CPU-only) and I-6 (Linux allowlist ext4/XFS for instances).
2. Before any AGDX deployment: confirm the notebook filesystem types and persistence model (§10) and the reserve default for small notebook volumes.
3. G10-RELEASE-CPU still needs the architect's decision on format coverage (`generic-tiff` remains unverified; Aperio and CZI are supported).
4. G10-RELEASE-GPU remains blocked by the six prerequisites of §10.

**STOP.** Unit 010-004 is not committed or pushed. SPEC-011 not started.

---

# Part C — TASK-010-004-C: consolidation and SPEC-011 readiness (2026-12-09)

Authority: `.claude/prompts/010-004-C-instance-consolidation.md` (persisted verbatim before any change). Recorded in SPEC-010 §11 (ledger) and §23, ADR-010B D12, the roadmap.

## 12. Architecture verdict (recorded)

| Item | Verdict |
|---|---|
| Unit 010-003 consolidated revision `bd4a938` | accepted |
| G10-FORMATS | APPROVED WITH CONDITIONS |
| Unit 010-004 implementation | accepted for consolidation |
| **G10-INSTANCE** | **APPROVED WITH CONDITIONS** (C-I1 … C-I5) |
| G10-RELEASE-CPU, G10-RELEASE-GPU, G9-GPU-VALIDATION | PENDING |
| Accepted 010-004 validation | default 1586/161, extended 1639/108, extended + real 1699/48, +39 tests, 0 failures, C2 11/11, smoke listing unchanged, A1–A19 PASS, A20 pending inventory review |
| Ratified categories | explicit GPU grants; conflicting-grant refusal; operator-mode preservation; independent instances; local filesystem restrictions; recovery semantics |

## 13. C-I1 — pre-upgrade extraction index compatibility

**Investigation.** The limitation was real. The project's extraction index (`runs/extractions/<extraction_id>-<slides>.json`, `pathology-ai.project-extraction/1`) is located by the extraction id (dataset, binding, pipeline digest, encoder, checkpoint digest, overrides) and the eligible slides. None of these names reader semantics: the Unit 010-003 correction changed what the OpenSlide adapter *reports* (level downsample, provenance) without changing `ADAPTER_VERSION` (C-F2), so the pipeline digest and the extraction id are identical before and after. `extract` returned an existing index without re-deriving anything, and `train`/`evaluate`/`report` built the training dataset from `index.store_map()` — so pre-fix stores could be trained on. Stores themselves were safe (C-F2: a store is reused only when a run derives exactly its header); the index bypassed that check.

**Compatibility chain (after the change).**

| Link | Check | Where |
|---|---|---|
| Source identity | each eligible slide's file is bound to its recorded SHA-256 (`bind_source`) and re-checked before every chunk commit | `_derive` (shared by extraction and verification) |
| Current reader and extraction semantics | the slide is opened with the current adapter; tissue detection, patch plan and patch manifest are recomputed (`materialize_pixels: false`, so no patch pixels are decoded for the manifest) | same pipeline run as extraction |
| Patch plan | `plan_digest` recomputed (resolved downsample, level-0 rectangles, mask digest) | enters the run identity |
| Patch manifest | `patch_manifest_digest` recomputed (per-patch downsample, level-0 rectangle, spacing, decoder notes, read provenance) | enters the run identity |
| Embedding store | the derived `store_id` must equal the index's store for that slide; the store must exist (project or read-only cache), be finalized and intact; it is then opened through the verified reuse path (content and finalized manifest re-verified). Otherwise refused **before** any store is created, resumed or a patch encoded | `IndexedStoreCheck` (`infrastructure/project_workspace.py`) |
| Project extraction index | the index derived from the verified stores must equal the stored one (digest) | `_read_index` |
| Training dataset construction | `train`, `evaluate`, `report` read the index only through the verifying path, before the label table, MIL dataset or split is built or checked | `_experiment_inputs(…, attempt=…)` |

**Refusal.** `PROJECT_PROVENANCE` (exit 3): `<index> cannot be reused: slide <id> now derives embedding store <new>, the index names <old>. The index was written under other reader or extraction semantics (for example before the Unit 010-003 reader correction). Nothing was reused, deleted or rewritten. To extract with the current reader, move <index> out of the project (keep it as historical evidence) and run extract again, or use a new artifacts.root.` Missing or unfinalized stores give the same refusal naming the store.

**Not changed.** No identity, schema, `ADAPTER_VERSION` or default identity version; no historical artifact deleted, rewritten or migrated by the framework. No architecture review needed (no new identity or artifact schema).

**Cost and scope.** Every reusing command re-runs tissue detection and planning per eligible slide and re-reads every store (no encoding). `plan` reads the index without verifying it (it writes nothing and runs nothing; it can report `reusable` for an index `extract` will refuse). Recorded in the inventory §5.2.

**Regression tests** (`tests/integration/test_extraction_index_compatibility.py`, synthetic historical artifacts produced by the emulated 2b592ef adapter of the C-F2 test on a pyramid with per-axis level ratios):

| Test | Shows |
|---|---|
| `test_a_pre_correction_index_is_refused_at_extract_and_train` | stale index refused by extract and train; `plan` still reads it; no store, label table or MIL dataset written; artifacts byte-identical |
| `test_a_pre_correction_experiment_is_refused_at_evaluate_and_report` | a project that also trained before the fix: evaluate, report and train refused; nothing written |
| `test_moving_the_historical_index_aside_re_extracts_with_the_current_reader` | the documented remedy: re-extraction creates new stores (disjoint ids), historical stores untouched, train succeeds |
| `test_a_current_index_is_verified_and_reused_without_encoding` | control: a current index is verified and reused with `encode_batch` patched to fail |
| `test_an_index_naming_a_missing_store_is_refused_without_extracting` | an index whose store is gone is refused, nothing created |

## 14. C-I2 — storage reserve

**Ratified as implemented:** default max(10 GiB, 5 % of filesystem capacity) (SPEC-009 `StorageReserve`); `$PATHOLOGY_AI_STORAGE_RESERVE_BYTES` replaces both terms with an exact byte count.

**Finding and fix.** The override was validated with `str.isdigit()`, which accepts non-ASCII digits: `"²"` reached `int()` and raised an uncaught `ValueError` (exit 1 with a traceback), and Arabic-Indic digits were silently accepted. Now ASCII digits only.

**Message and report changes** (`infrastructure/instance.py`): refusals state bytes and GiB and the reserve source (default or the variable); a volume smaller than the reserve gets its own reason naming the override; `preflight.storage` adds `capacity_bytes`, `reserve_source` and `reserve_note` ("a threshold checked before the command starts, not a reservation … free space is what statvfs reports to unprivileged writers and does not reflect per-user or notebook quotas"). The module docstring documents capacity (`f_blocks`), user-available space (`f_bavail`, compared), root-reserved blocks (excluded) and external quotas (not seen).

| Requirement | Test (`tests/contract/test_instance_preflight.py`) |
|---|---|
| Valid overrides (0, 1, 5 GiB, leading zeros, 2^70) replace both terms | `test_valid_reserve_overrides_replace_both_default_terms` (5 cases) |
| Invalid and negative values (empty, blank, `-1`, `+5`, `1.5`, `1e9`, `10GiB`, `10 GiB`, spaces, newline, hex, superscript, Arabic-Indic, `1_000`) refused with the rule, never a crash | `test_invalid_and_negative_reserve_overrides_are_refused_with_the_rule` (14 cases) |
| Boundary (refused at exactly the reserve, accepted one byte above); 10 GiB up to 200 GiB, 5 % above; small volume (8 GiB) refused with its own reason, accepted with an override; `0` disables the margin | `test_the_reserve_boundary_and_volume_sizes` |
| Units and no guarantee claimed | `test_no_storage_guarantee_is_claimed` |
| Real host lookup consistent | `test_the_reserve_is_measured_on_the_artifact_filesystem` |

Bounded synthetic capacities only; the host disk was never filled. Real notebook quotas and ENOSPC behaviour are **not** certified. A separate reserve exists in the supervisor (`--reserve`, `--reserve-fraction`, SPEC-009 admission; same defaults) — documented in the inventory §3.6, not changed.

## 15. C-I3 — researcher profile activation

| Item | Finding |
|---|---|
| Role of `PATHOLOGY_AI_INSTANCE_ROOT` | names the instance root (absolute, existing, owned by the user, not group/world-writable) holding `locks/` and the optional `gpu-grant.yaml` |
| Activation | active exactly when the variable is **set**; every invalid value (empty, blank, relative, missing, a file, writable by others) is refused (`INSTANCE_PREFLIGHT`) — never read as unset, so a broken profile cannot fall back to operator mode. In the supervisor the root is validated before any GPU is listed |
| Variable missing | `pathology-ai-project`: preflight of the project's own roots; `pathology-ai-orchestrate`: SPEC-009 operator behaviour unchanged (`--gpus all` = every listed GPU) |
| Researcher vs operator commands | researcher commands contain no GPU selection; operator commands keep SPEC-009 semantics and are not researcher interfaces |
| SPEC-011 wrapper requirements | inventory §6.5 (explicit activation, fail closed, only researcher commands, CPU only, exit codes propagated, no artifact deletion, no implicit reserve) |

**Runtime proof** (`tests/integration/test_researcher_profile_activation.py`): in a fresh interpreter with a fake host of eight GPUs and `CUDA_VISIBLE_DEVICES` unset, with and without an instance root, `init → validate → plan → extract → train` exit 0, `nvidia-smi` never runs, `query_gpus`/`build_slots`/`restrict_to_visible` are never called, `infrastructure.gpu_grant` is never imported, `torch.cuda.is_initialized()` is false. A broken instance root never reaches GPU discovery (orchestrate) and refuses `init`, `validate`, `extract`, `train` without writing.

**Correction.** The 010-004 statement "the project path imports no GPU inventory" is true for the project modules' own imports (static test `test_the_project_service_cannot_reach_host_gpus`) but not for the process: `bootstrap.py` imports the SPEC-009 supervisor and worker at module level, which load `gpu_inventory`. No call reaches them. `bootstrap.py` not changed (unrelated refactoring); ADR-010B D11 annotated, D12 records it.

Not implemented: SPEC-011, any Makefile, any wrapper; scientific CUDA stays prohibited.

## 16. Complete decision table I-1 … I-10 (for individual review)

"Ratified category" names the TASK-010-004-C §2 category that covers the decision; per the task, no decision is assumed individually ratified.

| # | Decision | Rationale | Evidence | Ratified category | Requested |
|---|---|---|---|---|---|
| I-1 | Instance profile = `$PATHOLOGY_AI_INSTANCE_ROOT`; unset: SPEC-009 behaviour unchanged. *Refined by C-I3:* a set but invalid value is refused, never treated as unset | ADR-010B D1/D2; A7 | `test_gpu_grants` (A7), `test_researcher_profile_activation` | independent instances; operator-mode preservation | individual ratification |
| I-2 | A grant file naming a GPU outside `CUDA_VISIBLE_DEVICES` is refused (not intersected) | D-15: neither source may widen the other; conflicts fail closed | `test_excess_requests…`, CLI scenario 10 | conflicting-grant refusal | individual ratification |
| I-3 | `--gpus all` with an empty grant is refused in the instance profile (`none` for CPU-only) | `all` must never become a silent CPU-only run | `test_instance_profile_selects_only_granted_gpus` | explicit GPU grants | individual ratification |
| I-4 | Instance requests are `none`, `all` or a count; UUIDs and indexes refused | the grant decides which devices | same | explicit GPU grants | individual ratification |
| I-5 | GPU grants are not part of research projects; projects stay CPU-only (`resources.gpus: 0`); grants govern the supervisor's instance profile only. *Corrected by C-I3:* the project process loads GPU modules via `bootstrap` but never calls them | C-D1, N-6: no scientific GPU path exists | `test_the_project_service_cannot_reach_host_gpus` (static), `test_the_researcher_entry_point_never_discovers_gpus` (runtime) | not named in §2 | **pending** |
| I-6 | Linux allowlist ext4 / XFS for instance and project roots; tmpfs / overlay only with the acknowledgement; every other type refused; macOS APFS / HFS+ = engineering host; SPEC-009 `require_local` unchanged for operator mode | "unknown types must not be assumed safe" | `test_filesystem_policy` (18 cases) | local filesystem restrictions | individual ratification |
| I-7 | Read roots (dataset, WSI roots, cache) follow the same policy; network → remote sources refused in R1 | D-13, Q-V16 | `test_remote_sources_and_network_artifacts_are_refused` | local filesystem restrictions | individual ratification |
| I-8 | Storage: refusal only at or below the reserve; the extraction upper bound is a warning. *Refined by C-I2:* override is ASCII digits only; messages and report as §14 | estimates are not quotas; an upper bound would refuse realistic runs | `test_storage_reserve_and_estimates`, §14 tests | not named in §2 (C-I2 ratifies the default and the override, not the refusal/warning split) | **pending** |
| I-9 | The preflight applies to every project, with or without an instance root | ADR-010B D4 | `test_the_project_cli_applies_the_storage_preflight` | not named in §2 | **pending** |
| I-10 | The ephemeral acknowledgement lives in the project file (`artifacts.ephemeral_storage_acknowledged`), operational (no digest) | ADR-010B D4 names the project file; storage type never changes a result | `test_ephemeral_storage_needs_an_acknowledgement…` | not named in §2 | **pending** |

Decisions taken during this consolidation (also for review):

| # | Decision | Reason |
|---|---|---|
| DC-1 | Index verification runs in every command that reuses the index (extract, train, evaluate, report), not in `plan` | C-I1 requires the training dataset never to accept stale embeddings; `plan` is defined to run nothing |
| DC-2 | A stale index is refused, never moved or rewritten by the framework; the remedy is a manual move | C-I1: no silent deletion, rewrite or migration |
| DC-3 | `validate` reports an invalid reserve value in `preflight.refusals` (exit 0); only an invalid instance root makes `validate` refuse | unchanged 010-004 behaviour, now documented (inventory §4.2) |
| DC-4 | `bootstrap.py` module-level imports kept; the guarantee is stated in terms of calls | no unrelated refactoring |

## 17. Final acceptance matrix A1 … A20

| ID | Criterion | Evidence (010-004 + Part C) | Status |
|---|---|---|---|
| A1 | No grant → zero GPUs | `test_no_grant_means_zero_gpus`; scenario 8 | PASS |
| A2 | Empty / disabled visibility exposes nothing | `test_empty_or_disabled_visibility_exposes_no_gpu` | PASS |
| A3 | Single and multiple grants respected | `test_single_and_multiple_gpu_grants_are_respected`; scenario 7 | PASS |
| A4 | Excess, invalid identifiers, conflicts refused | `test_excess_requests…`; scenarios 9–10 | PASS |
| A5 | `all` = granted devices only | A3 tests; CLI | PASS |
| A6 | Grant file cannot widen the environment | scenario 10 | PASS |
| A7 | Operator-managed behaviour unchanged | `test_operator_managed_behaviour_is_unchanged`; SPEC-009 suites; a broken instance root never falls back (C-I3) | PASS |
| A8 | Unsupported filesystems and remote sources refused | `test_filesystem_policy`, `test_remote_sources…`, CLI preflight test | PASS (types injected; APFS real) |
| A9 | Storage and permission failures actionable | `test_storage_reserve_and_estimates`, `test_permissions_and_ownership…`; C-I2 tests (§14) | PASS |
| A10 | Path / symlink escape, foreign ownership refused | isolation suite; instance-root checks; C-I3 broken-root tests | PASS |
| A11 | Two independent projects concurrently | `test_two_instances_run_two_projects_concurrently` | PASS |
| A12 | Lock contention prevents concurrent writes | `test_contention_and_an_interrupted_extraction_recover_safely` | PASS |
| A13 | Interrupted extraction recovers safely | same (SIGKILL) | PASS |
| A14 | Interrupted MIL restart semantics | `test_an_interrupted_training_restarts_from_the_beginning` | PASS |
| A15 | Stores verified before reuse; incompatible / modified refused | C-F2 tests; **C-I1: stale extraction indexes refused at every reusing command** (§13) | PASS |
| A16 | Scientific CUDA refused, no fallback | `test_cuda_requests_are_refused_at_validate`; **C-I3 runtime proof (no GPU listing, CUDA never initialized)** | PASS |
| A17 | Unverified formats / engineering artifacts not silently scientific | C-F3 tests | PASS |
| A18 | Binary and multiclass CPU workflows | `test_research_projects`; A11 | PASS |
| A19 | Identities, storage goldens, C2, smoke unchanged | goldens in every suite; C2 11/11 and listing before/after (§18) | PASS |
| A20 | SPEC-011 inventory complete and grounded | `.claude/architecture/011-researcher-interface-inventory.md`, reconciled (C-I5; §19) | **ACCEPTED** (TASK-011-000; delivered here pending review) |

## 18. C-I4 — final validation

All runs on the final working tree (Unit 010-004 + Part C; the code and tests of the consolidation commit are byte-identical to the validated tree: fingerprint `SHA-256 over every non-`.claude/` tracked and untracked file, `96a8aa51…f372`, identical before the suites and at commit time`), under `caffeinate -dims`, same environments as §6 (extended: SurGen upstream and legacy, smoke root and listing, F-CZI-01, F-SVS-01; extended + real: also F-SVS-02 … 04 and F-TIFF-01). Evidence (sanitized): `evidence/010-004/c-final-{static,default,extended,extended-real,integrity}.txt`; first runs: `evidence/010-004/c-first-runs.txt`.

| Run | 010-004 accepted | Final | Δ |
|---|---|---|---|
| Ruff lint | clean | clean | — |
| Ruff format check | 368 files | 371 files (Python and Markdown fences) | +3 (2 new test files, the persisted TASK-010-004-C) |
| Strict mypy | 254 files | 256 files, no issues | +2 test files |
| Architecture dependency tests | pass | pass (in every suite: `tests/architecture/`) | — |
| Default | 1586 / 161 | **1617 passed, 161 skipped, 0 failed (983 s)** | +31 / 0 |
| Extended, previous fixtures | 1639 / 108 | **1670 passed, 108 skipped, 0 failed (1050 s)** | +31 / 0 |
| Extended + all authorized real fixtures | 1699 / 48 | **1730 passed, 48 skipped, 0 failed (1109 s)** | +31 / 0 |
| Identity goldens, storage goldens | pass | pass (inside every suite) | — |
| C2 integrity (before and after) | 11/11 | **11/11 (`14fd2818…3039`) before and after** | — |
| Smoke listing (before and after) | identical (200 files) | **identical to `a680a938` (200 files) before and after** | — |

**Reconciliation.** +31 tests, all in every environment, no new skip: `test_extraction_index_compatibility` 5, `test_researcher_profile_activation` 4, `test_instance_preflight` +22 (24 → 46). Skip categories unchanged: per-file skip counts identical to the accepted 010-004 runs in all three environments (compared file by file); the 48 remaining skips are hardware (NVIDIA/Linux-only) and the UNI checkpoint, as before.

**Changed existing tests.** None of the tests committed before this unit was edited. Within Unit 010-004's own (uncommitted) tests, `tests/contract/test_instance_preflight.py` gained 22 cases; its existing cases were not edited and still pass (their asserted substrings, e.g. "whole number of bytes", are kept in the new messages). The first-run `mypy` fix (§6) of `test_independent_instances.py` is now covered by full suites.

**Typing corrections included.** The two `attr-defined` fixes reported in §6 (validated then only by a partial run) and the Part C mypy fix are part of the validated tree; strict mypy is clean on it.

**Historical scientific artifacts.** Not regenerated: C2-bound files verified by digest, the smoke run verified by listing, the smoke pipeline not rerun; no SurGen artifact touched.

## 19. C-I5 — interface inventory

`.claude/architecture/011-researcher-interface-inventory.md` reconciled against the code (its §12 lists what was checked). Ten corrections to the draft, including: the encoder checkpoint is conditional (fixture: required; UNI: adapter-pinned, may come from `$PATHOLOGY_AI_CHECKPOINTS`); dataset provenance also requires `source`; the global `--root` option and exit 1; `PATHOLOGY_AI_ROOT` / `PATHOLOGY_AI_CHECKPOINTS` / `PATHOLOGY_AI_DEVICE_LOCK_MODE`; the GPU-module import correction; the unsupported "UNI projects validate" claim. Added: generated-artifact table, refusal table, recovery (incl. index verification), profile activation, storage semantics, engineering vs scientific restrictions, readiness distinctions, and an explicit list of functionality that does not exist.

## 20. Traceability C-I1 … C-I5

| Condition | Requirement | Implementation / document | Tests / evidence | Status |
|---|---|---|---|---|
| C-I1 | chain source → reader → plan → manifest → store → index → training dataset; no stale acceptance; actionable refusal; no deletion/migration; no identity change | `research_project_service._read_index`, `_derive`, `_index`; `project_workspace.IndexedStoreCheck`, `StaleIndexError`; §13 | `test_extraction_index_compatibility` (5); existing project suites unchanged | MET |
| C-I2 | default and override ratified; valid / invalid / negative / boundary / small volume / messages / units / no guarantee; capacity vs free vs quotas documented | `instance.storage_reserve`, `preflight`; docstring; inventory §7; §14 | `test_instance_preflight` (+22) | MET (quotas, ENOSPC not certified) |
| C-I3 | no fallback to unrestricted GPU discovery; operator mode preserved; activation documented; SPEC-011 wrapper requirements | §15; inventory §6; ADR-010B D12 | `test_researcher_profile_activation` (4); `test_gpu_grants` | MET (with the import correction) |
| C-I4 | full validation on the final tree, caffeinate, first runs, reconciliation, changed tests, no regeneration | §18 | `evidence/010-004/c-*` | MET |
| C-I5 | inventory verified against code; all required sections; non-existing functionality explicit | inventory | inventory §12, §13 | MET — **ACCEPTED** (TASK-011-000) |

## 21. Readiness distinctions and remaining AGDX certification prerequisites

Distinctions (no operational AGDX release is claimed): SPEC-010 §23 table — framework implementation complete for R1 units 010-001 … 010-004; CPU scientific eligibility defined but no research-status project executed end to end; synthetic engineering validation complete; real-format conformance for CZI and real-fixture Aperio variants (`generic-tiff` unverified and ineligible); no dataset onboarded; notebook compatibility unverified; no GPU scientific authorization. Multilabel and ordinal remain outside R1.

Remaining prerequisites before any AGDX certification or researcher GPU release:

1. **Notebook environment facts (D-14):** filesystem types of the instance root, artifact roots and WSI locations (ext4/XFS or acknowledged ephemeral), persistence across notebook restarts, per-user quotas, session lifetime, container / MIG / vGPU use. Requires AGDX access (not authorized here).
2. **Storage policy on the real volume:** a deliberate `$PATHOLOGY_AI_STORAGE_RESERVE_BYTES` for small notebook volumes; an ENOSPC run on that filesystem.
3. **SPEC-011 wrappers** enforcing inventory §6.5 (explicit profile activation, fail closed) — before researchers use the framework on AGDX.
4. **A research-status end-to-end run** (non-synthetic encoder, e.g. UNI with an authorized local checkpoint) on an eligible dataset — for G10-RELEASE-CPU; needs owner authorization (no download authorized here).
5. **F-B7** correction of the hardware-validation harness (mandatory before hardware certification).
6. **SPEC-009 Unit 005-B** (AGDX inventory) and **Unit 005-C** (hardware validation), in the researcher deployment phase.
7. **G9-GPU-VALIDATION**.
8. A separate **scientific-CUDA authorization (N-6)**, then G10-RELEASE-GPU.

## 22. Publication

Diff against `bd4a938` reviewed (~~26 files: 8 modified, 18 new~~ **corrected in §23.2: 31 files, 9 modified, 22 added, +4629 / −128** — code, tests, documents, sanitized evidence, the persisted TASK-010-004-C). Sanitization scan: no home or temporary paths, user names, tokens, keys; no WSI, checkpoint, embedding, prediction or file above 200 kB; evidence paths rewritten to `~` / `<tmp>`. Separate local commit "SPEC-010: complete independent researcher instance execution", no Co-Authored-By trailer; identifier given in the delivery message (a commit cannot contain its own hash). **Not pushed**; no force-push or history rewrite.

**STOP.** Not pushed. SPEC-011 not started. C2 paused; Phase D unstarted; G9-GPU-VALIDATION PENDING. The next architecture review finalizes G10-INSTANCE, assesses G10-RELEASE-CPU, authorizes publication and establishes the SPEC-011 task.

---

# Part D — TASK-011-000: SPEC-010 closure (2026-12-10)

Authority: `.claude/prompts/011-000-spec-010-closure-and-researcher-experience.md` (persisted verbatim before any change). Documentation only: no runtime, test, identity or artifact change. Parts A–C above are kept as the historical record (first-run failures, findings and limitations included); where they differ, this part prevails.

## 23. Architecture verdict and reconciliation

### 23.1 Verdict (recorded)

| Item | Verdict |
|---|---|
| Unit 010-004 | **APPROVED** |
| C-I1 … C-I5 | ACCEPTED |
| A1 … A20 | ACCEPTED (A20 included) |
| I-1 … I-10 | **individually RATIFIED** (each row of §16, including I-5, I-8, I-9 and I-10 that were pending) |
| DC-1 … DC-4 | RATIFIED, subject to the researcher-interface requirements of SPEC-011 (TASK-011-000 §5–§6: R-11-2 readiness from structured output for DC-3; R-11-3 index status for DC-1) |
| G10-INSTANCE | **APPROVED** |
| G10-FORMATS | APPROVED for the validated format and variant scope only |
| SPEC-010 R1 implementation | **COMPLETE** |
| G10-RELEASE-CPU, G10-RELEASE-GPU, G9-GPU-VALIDATION | PENDING |

Not an operational AGDX release and not a scientific validation claim.

### 23.2 Verification of `5fd3cd1` and corrected diff statistics

- `5fd3cd1` is the accepted consolidation: its parent is `bd4a938`; the working tree was clean.
- Code and tests match the validated tree: the C-I4 fingerprint (SHA-256 over the sorted `shasum -a 256` listing of every tracked and untracked non-`.claude/` file) recomputed at `5fd3cd1` = `96a8aa5147cf…55f372`, identical to the value recorded before the suites (§18).
- Static checks re-run at `5fd3cd1`: ruff clean; 372 files formatted (371 + the persisted TASK-011-000); strict mypy clean on 256 source files. Full suites not re-run (the accepted counts of §18 apply to the identical code tree).
- **Actual `git diff --stat bd4a938..5fd3cd1`: 31 files changed, 4629 insertions, 128 deletions; 9 modified, 22 added** (list in the header). The §22 figure "26 files: 8 modified, 18 new" was wrong by one modified and four added files; it gave no file list, so which files it omitted cannot be reconstructed. The committed set: 9 modified (6 code, 3 documents), 22 added (2 code, 5 test modules, 3 documents, 12 evidence files).

### 23.3 Documentation corrections (TASK-011-000 §2 items 8–11)

| Item | Correction | Where |
|---|---|---|
| 8 | The ephemeral acknowledgement permits engineering execution only; as implemented it is a preflight warning and does not force the status (gap R-11-6 for SPEC-011) | §7; inventory §7; ADR-010B D13 |
| 9 | Research projects containing ineligible formats or variants are **refused** at `extract`/`train`; `validate`/`plan` only preview `execution_status: engineering`; never a silent downgrade | inventory §8 |
| 10 | Direct runners preserve child exit codes; GNU Make exits with its own failure status | inventory §6.5 item 4 |
| 11 | Identity annotations reconciled with the actual construction (`science_id`/`extraction_id` digest every override; store run identity excludes batch sizes and memory budgets, includes tissue and plan budgets) | inventory §3, §3.4, §3.9 |

## 24. Publication

Recorded in SPEC-010 §24 after the push (the closure commit cannot contain its own hash): fast-forward publication of `5fd3cd1` and the documentation closure commit; outgoing diff inspected for private paths, credentials, restricted weights, WSIs, embeddings and predictions.

