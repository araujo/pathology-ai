# SPEC-009 Unit 005-A — Hardware Validation Preparation and Final Engineering Safeguards: Implementation Report

**Task:** TASK-009-005-A (authorized with conditions, 2026-12-04). **Baseline:** `151304a` (Unit 004 commit of record, Q-V13).
**Status:** **APPROVED WITH CONDITIONS** (2026-12-04). Conditions C-A1 … C-A5 completed (§16, §17), validated locally (§7) and consolidated in one local commit (§18). Not pushed. Stopped for architecture review.
**Gates:** G9-ORCHESTRATION stays APPROVED WITH CONDITIONS. G9-GPU-VALIDATION stays **PENDING**. Units 005-B and 005-C were not started. C2 stays paused; Phase D unstarted.
**Spec:** `.claude/specs/009-005-linux-multi-gpu-validation.md` (§11.0 decisions, §13 WSI integrity, §14 campaign binding). **Evidence:** `.claude/reports/evidence/009-005-A/`.

## 1. Executive summary

- **WSI input integrity (Q-V10, O-G5): closed within the documented threat model.** The reader no longer opens the job's path. The worker binds a private view of the verified inode (an APFS copy-on-write clone on macOS; `/proc/self/fd/<n>` on Linux) and re-checks it before every chunk commit, **before finalization** (new hook) and after the run. Path replacement, symlink substitution and the Unit 004 swap-and-restore race can no longer feed unverified bytes to a reader; in-place writes are isolated (clone) or detected (descriptor). Reconciliation binds the same way. Store identities are unchanged (A10). No data is duplicated.
- **Timeout tests hardened (Q-V11, O-G3).** Ten deterministic tests (B-T01–B-T10) use an injected supervisor/ledger clock and worker readiness barriers; no deadline or grace period is ever crossed by sleeping. Production deadline semantics (launch + `wall_time_s`, start-up included) are unchanged. The Round A tests and evidence are untouched.
- **Executable hardware suite.** All 32 hardware tests (B01–B17, V01–V15) are real bodies, declared once in a traceability catalog with requirement, prerequisites, fixtures, authorized operation, limits, expected result, numerical criterion, evidence file and failure class. Every CUDA workload runs in a fresh interpreter with the production worker environment. Every scenario body was dry-run on CPU here; none was run on NVIDIA hardware, so all 32 are **BLOCKED BY HARDWARE**.
- **Engineering authorization (Q-V2).** The registry accepts an optional, strictly validated `campaign` binding; the proposed AGDX entry is written but **inactive** (outside the registry; the committed registry is still empty).
- **Deployment preparation.** Inventory checklist (Tier 1 read-only; Tier 2 refuses to run without authorization) and runbook finalized. No AGDX access.
- **Local validation:** ruff, format and strict mypy clean; default suite 1252 passed / 86 skipped; SurGen + smoke 1254 / 84; stress (100) + hard-kill 234 passed (a first stress run had one failure of an unchanged, timing-sensitive Unit 004 margin test; §7). Preservation: smoke listing `a680a938…` (200 files), C2 binding `14fd2818…3039` with 11/11 files identical, goldens unchanged, SPEC-008 untouched, default identity version 1.
- **New findings for review:** F-CZI-01 comes from the SurGen archive (Q-V18); one existing Unit 004 test had to wait for finalization because the new before-finalize check now refuses the earlier race itself (§14).

## 2. Implemented components

| Package | Component | Where |
|---|---|---|
| A | Bound WSI source (`bind_source`, `BoundSource.check`, `discard_bound_sources`) | `infrastructure/source_binding.py` (new) |
| A | Worker binds and passes only the view to the reader; integrity reclassification of reader failures; view closed before the result | `infrastructure/worker.py`, `bootstrap.ExtractionWorkload` |
| A | `ChunkObserver.before_finalize`, called once before the manifest is written | `infrastructure/embedding_store.py` |
| A | Reconciliation fingerprints and recomputes the plan from a bound view, then re-checks | `infrastructure/reconciliation.py` |
| A | Supervisor discards a killed worker's view after confirmed termination (`bound-source-discarded`) | `infrastructure/supervisor.py` |
| B | Optional `clock` on `build_supervisor` (ledger and supervisor); `SteppedClock`, `wait_for` | `bootstrap.py`, `tests/orchestration_support.py` |
| B | Barrier faults `hold-before-start`, `hold-after-commit:N`, `hold-ignore-term-after-commit:N`, `hold-after-finalize` | `tests/orchestration_worker.py` |
| C | Catalog, gate, evidence writer with redaction, budget ledger, samplers, comparisons, orchestration harness on real GPUs | `tests/hardware_support.py` (new) |
| C | Fresh-interpreter scenarios: `encode`, `extract`, `train`, `rng`, `preflight`, `profile`, `tf32`, `assignment`, `v1-cuda` | `tests/hardware_scenarios.py` (new) |
| C | Real-device mode of the test worker (`PATHOLOGY_AI_TEST_REAL_DEVICES=1`) and `oom-after-commit:N` | `tests/orchestration_worker.py` |
| D | Campaign binding (`parse_campaign`, `campaign_binding`, validity window) | `infrastructure/authorizations.py` |
| D | Proposed, inactive AGDX entry | `projects/spec009/proposed/hwval-agdx-campaign.proposed.yaml` (new) |
| E | Tier 1/Tier 2 inventory; runbook §6–§11 | `.claude/architecture/009-005-hardware-inventory-checklist.md`, `…/009-agdx-deployment-runbook.md` |

## 3. Changed files

**Production code (6 modified, 1 new):** `bootstrap.py` (bound view in `ExtractionWorkload`; optional `clock` on `build_supervisor`), `infrastructure/worker.py`, `infrastructure/embedding_store.py`, `infrastructure/reconciliation.py`, `infrastructure/supervisor.py`, `infrastructure/authorizations.py`; new `infrastructure/source_binding.py`.

**Tests (8 modified, 10 new):** modified `tests/orchestration_support.py`, `tests/orchestration_worker.py`, `tests/unit/test_torch_encoders.py` (B01 body), `tests/integration/test_identity_v2_hardware.py` (B02–B04), `test_numerics_hardware.py` (B05–B12), `test_orchestration_hardware.py` (B13–B17), `test_orchestration_completion.py` (one test, §14); new `tests/hardware_support.py`, `tests/hardware_scenarios.py`, `tests/unit/test_source_binding.py`, `tests/unit/test_hardware_authorizations.py`, `tests/unit/test_hardware_catalog.py`, `tests/integration/test_orchestration_source_integrity.py`, `test_orchestration_timeouts.py`, `test_hardware_validation.py`, `test_hardware_scenarios_local.py`.

**Definitions:** new `projects/spec009/proposed/hwval-agdx-campaign.proposed.yaml`. The registry `projects/spec009/hardware-validation-authorizations.yaml` is **unchanged** (empty).

**Governance:** Unit 005 spec and task, SPEC-009 header and gate ledger (G9-GPU-VALIDATION row, O-G3, O-G5), verification record, checklist, runbook, this report, evidence.

**Not changed:** any SPEC-008 file, any C2-bound file, any pipeline definition, the goldens, the default identity version, the numerical policies, the job/ledger schemas, the worker progress format.

## 4. WSI integrity design and threat model

Full design: spec §13. Summary:

| Mechanism | Used on | Path replacement, symlink substitution | In-place writes | Storage overhead |
|---|---|---|---|---|
| `clone` (`fclonefileat` from the verified descriptor) | macOS APFS (engineering host; source and run root on one volume) | isolated | isolated (copy-on-write) | metadata only |
| `descriptor` (`/proc/self/fd/<n>`) | Linux (target) | isolated | detected via `ctime` through the held descriptor | none |
| `descriptor` (`/.vol/<dev>/<ino>`) | macOS fallback (cross-volume) | refused (an unlinked inode is unreachable) | detected | none |
| none | anything else | refused `JOB_INPUT_INTEGRITY` (unverifiable) | — | — |

- **Checks:** job path still the verified original; view's inode identity unchanged; view still resolves to it — before each commit, before finalization, after the run. A reader failure while the check fails is reported as `JOB_INPUT_INTEGRITY`.
- **Trust boundaries:** worker process, its 0700 attempt directory and kernel inode semantics trusted; the source directory and file untrusted.
- **Not protected (residual):** privileged actors (ptrace, writing the attempt directory, resetting `ctime` via the clock); writes through a pre-existing shared writable mapping on Linux; same-tick writes on coarse-timestamp filesystems (descriptor mode only); network filesystems (Q-V16). Read-only permissions are not claimed as protection.
- **Reader constraints:** content-based detection; single-file formats only (SVS, CZI).
- **Lifecycle/recovery:** view closed before the result; a killed worker's clone removed by the supervisor after confirmed termination; descriptor views need no cleanup. Concurrent workers bind independently.
- **Not yet shown:** the Linux `/proc/self/fd` path has not run anywhere (macOS host). It is covered by `test_linux_descriptor_binding_reopens_the_verified_inode`, A01–A10 on Linux (V14) and V15 on the target.

**Acceptance A01–A10** (`test_orchestration_source_integrity.py`, real worker processes; mechanism-level twins in `test_source_binding.py`):

| ID | Test | Result here |
|---|---|---|
| A01 | `test_a01_an_unchanged_wsi_is_processed_from_its_verified_bytes` | PASS: every reader open = bound SHA-256; view removed; store finalized |
| A02 | `…a_changed_path_never_feeds_unverified_bytes…[replace-source-after-bind]` | PASS: `JOB_INPUT_INTEGRITY`, uncounted, nothing finalized, reader saw only bound bytes |
| A03 | `…[swap-source-until-first-write]` (Unit 004 residual) | PASS: reader saw only bound bytes; refused (rename changes `ctime`) |
| A04 | `…[symlink-source-after-bind]`; unit: symlinked locator accepted only for bound bytes | PASS |
| A05 | `test_a05_in_place_mutation_is_isolated_or_refused_before_any_commit` | PASS (clone: isolated and refused) |
| A06 | `test_a06_mutation_after_the_last_commit_is_refused_before_finalization`, `…mid_extraction_finalizes_nothing` | PASS: all chunks committed, manifest never written |
| A07 | `test_a07_concurrent_workers_on_one_source_bind_independently` (both held at a barrier together) | PASS |
| A08 | `test_a08_interrupted_extraction_recovers_with_integrity` | PASS: killed worker's clone discarded; resumed store = control, bit for bit |
| A09 | `test_a09_reconciliation_recomputes_from_the_bound_bytes_only`, `…modified_during_reconciliation_is_refused`, `…refuses_a_mismatched_artifact` | PASS |
| A10 | `test_a10_artifact_identities_do_not_depend_on_the_binding` (clone, descriptor, pre-005-A path reader) | PASS: identical store ids and content digests |

## 5. Timeout-test hardening

`tests/integration/test_orchestration_timeouts.py`. The supervisor and ledger share an injected `SteppedClock` (real time + an offset only the test advances); wall time is 3600 s and grace 600 s, so nothing is crossed without `advance`. Workers stop at barriers announced by a `held` marker.

| ID | Test | Assertion (state transitions) |
|---|---|---|
| B-T01 | `test_bt01_normal_completion_before_the_deadline` | SUCCEEDED; deadline = launch + wall; no `wall-time-exceeded` |
| B-T02 | `test_bt02_deadline_exceeded_during_worker_start_up` | worker held before any progress; RUNNING until advance; then FAILED `JOB_WALL_TIME_EXCEEDED`, SIGTERM (default action), no SIGKILL |
| B-T03 | `test_bt03_deadline_exceeded_during_computation` | cooperative stop; attempt `cancelled/JOB_CANCELLED`; store interrupted with ≥1 committed chunk |
| B-T04 | `test_bt04_supervisor_restart_before_the_deadline` | orphan adopted; persisted deadline equal; no timeout; one attempt; SUCCEEDED |
| B-T05 | `test_bt05_supervisor_restart_after_the_deadline` | adopted → `wall-time-exceeded` → `sigterm-sent`; FAILED; never rescheduled |
| B-T06 | `test_bt06_timeout_during_artifact_publication` | CANCELLING through the whole grace; after it, SUCCEEDED from reconciliation, reason timeout |
| B-T07 | `test_bt07_worker_termination_and_resource_release` | between SIGTERM and SIGKILL: worker alive, device lock and reservation held; after: released |
| B-T08 | `test_bt08_a_timeout_never_signals_a_process_of_unverifiable_ownership` | `ownership-unknown`, no signal even past grace, resources held; worker ends on its own |
| B-T09 | `test_bt09_timeout_is_distinct_from_user_cancellation` | user: CANCELLED/user/no code while the timed job stays RUNNING; timed: FAILED/timeout |
| B-T10 | `test_bt10_retry_gets_a_fresh_persisted_deadline_and_a_timeout_is_never_retried` | crash retry gets its own persisted deadline; timeout never retried (2 attempts, retries 1) |

The real-time path stays covered by the five Round A margin tests (unchanged). Their retirement is not proposed here (Q-V19).

## 6. Hardware-test traceability matrix

Source of truth: `tests/hardware_support.CATALOG`; `tests/unit/test_hardware_catalog.py` proves it is one-to-one with the gated test functions and that no placeholder or unconditional skip remains. Every test: gate → campaign checks → fresh-process workloads → assertions → redacted JSON evidence (`$PATHOLOGY_AI_HW_EVIDENCE_DIR/<file>`) and GPU-seconds charged to `budget.json`.

| ID | Requirement | GPUs | Inputs | Operation | Acceptance | Evidence | Failure classes |
|---|---|---|---|---|---|---|---|
| B01 | SPEC-006 AC-012 re-expressed (Q-V3); Q-N6 | 1 | synthetic tiles, fixture ckpt | fixture-encoder-inference | strict CUDA vs strict CPU max\|Δ\| ≤ 1e-4; v1 CUDA refused | B01-fixture-cuda-vs-cpu.json | TOLERANCE, BEHAVIOUR |
| B02 | Unit 002 T16; I-1, I-2 | 1 | — | runtime-inventory | complete profile; UUID; observed refused | B02-profile.json | BEHAVIOUR |
| B03 | ADR-009A; Q9, Q10 | 2 identical | — | runtime-inventory | equal digests, distinct UUIDs (pair selected) | B03-identical-pair.json | BEHAVIOUR |
| B04 | Q10; exact@2; Q-V4 | 2 different | — | runtime-inventory | different digests | B04-different-pair.json | BEHAVIOUR |
| B05 | H1; N-1, N-2 | 1 | 128 synthetic tiles, UNI | uni-inference | rel L2 median ≤ 1e-5, max ≤ 1e-4, cosine ≥ 0.99999; TF32 deviation reported | B05-H1-distribution.json | TOLERANCE |
| B06 | H2 | 1 | synthetic slide, UNI | uni-inference | bitwise content digest; 1024-d float32 finite | B06-H2-repeat.json | BITWISE |
| B07 | H3 | 1 | synthetic cohort | mil-training-synthetic | bitwise weights and validation scores | B07-H3-repeat.json | BITWISE |
| B08 | H4; I-8; Q-N7 | 2 identical | tiles, cohort, fixture (+UNI if given) | fixture-encoder-inference | measured, reported either way | B08-H4-cross-gpu.json | BEHAVIOUR |
| B09 | H5; R1–R4 | 1 (+1 if present) | — | mil-training-synthetic | bitwise; generators restored; other GPU untouched | B09-H5-rng.json | BITWISE |
| B10 | H6; P1, P2 | 1 | — | fixture-encoder-inference | typed errors (missing/invalid/changed cuBLAS, nondeterministic op, contaminated worker) | B10-H6-preflight.json | BEHAVIOUR |
| B11 | H7; K1 on CUDA | 1 | synthetic slide, UNI | uni-inference | SIGKILL + resume on same UUID = uninterrupted digest | B11-H7-kill-resume.json | BITWISE, INTEGRITY |
| B12 | H8; Q-N8 | 1 | 512 tiles, UNI | performance-measurement | measured (no threshold) | B12-H8-performance.json | ENVIRONMENT |
| B13 | §11.2 1 GPU; O17 | 1 | synthetic slides + cohort | orchestration | stage 1; SIGKILL resume bitwise; MIL after verified stores | B13-G1-stage1.json | BITWISE, INTEGRITY |
| B14 | §11.2 2 GPUs | 2 identical | synthetic slides | orchestration | UUID verified per worker; cross-GPU equality reported | B14-G2-stage2.json | COORDINATION |
| B15 | §11.2 4 GPUs; S-6 | 4 | slides + cohort | orchestration | no overcommit (≤2 admitted < GPUs); MIL waits; kill + capacity recovered | B15-G4-stage4.json | COORDINATION |
| B16 | §11.2 8 GPUs | 8 | slides | orchestration | supervisor kill: N adopted, no GPU reuse, no loss/duplicates; stage 8 | B16-G8-stage8.json | COORDINATION, INTEGRITY |
| B17 | §11.2 16 GPUs | 16 | slides | orchestration | SIGKILL/SIGBUS/capacity recovered; OOM terminal, 1 attempt | B17-G16-stage16.json | COORDINATION, INTEGRITY |
| V01 | N-12; §6.1 | 1 | — | orchestration | assigned verifies; other/unknown/none/two visible → `DEVICE_ASSIGNMENT_MISMATCH` | V01-assignment.json | BEHAVIOUR |
| V02 | ADR-009B; N4 | 1 | — | runtime-inventory | 13 settings read back as targeted; sticky violation | V02-enforcement.json | BEHAVIOUR |
| V03 | N-2 | 1 | probes | fixture-encoder-inference | strict ≤ 1e-5 vs FP64; TF32 > 10× strict on sm≥8.0; override effective | V03-tf32.json | TOLERANCE |
| V04 | exact@2; Q-V4 | 1 (2 models optional) | slide, fixture | fixture-encoder-inference | CPU/CUDA (and model A/B) mixing → `EMBEDDING_INCOMPATIBLE` | V04-incompatible.json | BEHAVIOUR |
| V05 | duplicate detection | 2 identical | slides + cohort | orchestration | two ledgers: exactly one trains, other reuses | V05-duplicate-mil.json | COORDINATION |
| V06 | cancellation; O-C2 | 1 | slides | orchestration | cooperative cancel, next-generation resume bitwise; forced kill frees GPU only after exit | V06-termination.json | COORDINATION, BITWISE |
| V07 | Q-N7 same-physical-device@1 | 2 identical | slides | orchestration | `pinned-device-unavailable`, never on b; bitwise resume on a | V07-continuation.json | COORDINATION, BITWISE |
| V08 | B16 at 2 GPUs | 2 | slides | orchestration | as B16 | V08-supervisor-crash.json | COORDINATION |
| V09 | O-C4, O-G2 | 1, 2 OS users, Linux | slides | orchestration | shared namespace 2770: `device-busy-elsewhere`, never concurrent | V09-multi-user-gpu.json | COORDINATION |
| V10 | O-G2 (negative) | 1, 2 users, Linux | slides | orchestration | private namespaces not coordinated (recorded) | V10-private-namespaces.json | ENVIRONMENT |
| V11 | O-C5, O-G2 | 1, 2 users, Linux | slides | orchestration | pool owned elsewhere while A writes; B after; lock files 0660 | V11-storage-admission.json | COORDINATION |
| V12 | O-C2, O-G3 under load | 2 | slides | orchestration | timeout vs user cancel under CPU load, stepped clock; SIGKILL after grace | V12-timeout-under-load.json | COORDINATION |
| V13 | O-G4 | 1, Linux | slides | orchestration | pidfd present; stale identity → `ownership-unknown`, no signal | V13-pidfd.json | BEHAVIOUR |
| V14 | S-1 | 0, Linux | — | runtime-inventory | ext4/xfs, kernel ≥ 5.3, descriptor binding; then full/stress/hard-kill suites (runbook §7) | V14-linux-certification.json | BEHAVIOUR |
| V15 | O-G5 / Q-V10 on target | 0, Linux | synthetic files | runtime-inventory | descriptor binding refuses replace/symlink/in-place; reader gets only verified bytes | V15-source-binding.json | INTEGRITY |

**Overlap reconciliation.** H1–H8 = B05–B12 (one test each). G1/G2/G4/G8/G16 = B13–B17, which also carry the progressive-stage metrics (no separate stage tests). V08 reuses B16's scenario at 2 GPUs (`supervisor_kill_and_restart`). V15's CPU part is A02–A05 (any host). O17 hardware orchestration requirements map to B13–B17 and V05–V13. §6.1 CUDA runtime items: assignment/UUID/invalid device → V01, B02; profile observation/enforcement → B02, V02; `CUBLAS_WORKSPACE_CONFIG` → B10; strict FP32/TF32 → V02, V03, B05; deterministic algorithms and math attention → V02, B10; contaminated worker → B10; v1 refusal → B01. §6.2 numerics → B05–B11, V04, V07, B13. §6.3 real UNI → B05, B06, B11, B12 (checkpoint integrity and access enforced by `uni_checkpoint()`: size, SHA-256, mode ≤ 0640). §6.5 performance → B12 + `stage_metrics` (wall time, patches/s, slides/h, GPU utilization and peak memory via `nvidia-smi`, host memory, disk throughput via `/proc/diskstats`, worker start-up and launch-to-first-chunk, reconciliation time in B16/V08, strict-policy overhead in B12, scaling efficiency computed from stage files, failure and retry counts).

**Prerequisites and skip reasons** are produced by the gate: `BLOCKED BY HARDWARE: <id> needs N NVIDIA GPUs (k available)`, `… needs N GPUs of identical/different models`, `… needs the Linux target host`, `… needs a second OS account`, `… no reviewed hardware-validation authorization named`, `… the real UNI checkpoint is not provided`. A named but invalid authorization, a wrong revision, a non-permitted device, exceeded limits or budget **fail** with `AUTHORIZATION` or `BUDGET`.

**Proven executable here (CPU, `test_hardware_scenarios_local.py`):** every scenario body, plus CPU analogues of H2 (bitwise repeat), H3, H5, H7 (SIGKILL + resume, bitwise), contamination refusal, v1 refusal, assignment refusal and the stage instrumentation. These are not hardware results.

## 7. Local validation results (implementation round; final results in §18)

Host: macOS (Darwin 27.2), Apple M4 Pro, CPU + MPS, torch 2.14.1, no CUDA. Run summaries in `evidence/009-005-A/`.

| # | Check | Result |
|---|---|---|
| 1 | `ruff check .` | Pass |
| 2 | `ruff format --check .` | Pass (309 files) |
| 3 | strict `mypy` | Pass (216 source files) |
| 4 | New Unit 005-A tests (132) | Pass: 116 passed; 16 skipped (15 V-tests and 1 Linux-only test, BLOCKED) |
| 5 | Unit 004 regression (orchestration completion, recovery, devices, job inputs, processes, hard-kill) | Pass (93 in the targeted run; all inside the full suites) |
| 6 | Full default suite | **1252 passed, 86 skipped, 0 failed** (11 min 05 s); 32 BLOCKED BY HARDWARE |
| 7 | Full suite with SurGen and smoke roots | **1254 passed, 84 skipped, 0 failed** (run 2). Run 1 had 2 failures from my environment settings (listing variable given a digest instead of the listing file; legacy root set to a data subdirectory); preserved in `surgen-run1-misconfigured.txt` |
| 8 | Stress at 100 trials + hard-kill (`-m "stress or hardkill"`) | **234 passed** (run 2). Run 1: 233 passed, **1 failed**: the Round A margin test `test_oc2_a_timeout_never_signals_a_process_of_unverifiable_ownership` (see below) |
| 9 | Hard-kill and recovery | inside 8 (A08, B-T04, B-T05, B-T08, B-T10 added) |
| 10 | Golden digest tests | Pass (inside 6 and 7); fixture files unchanged |
| 11 | Smoke listing (read-only) | 200 files, `a680a938…`, before the change, before the suites and after them |
| 12 | C2 binding | `14fd2818…3039` |
| 13 | 11 C2-bound files, per file | 11/11 identical |
| 14 | SPEC-008 protocol | No diff against `151304a` |

**Stress run 1 failure (reported, not hidden).** `test_oc2_a_timeout_never_signals_a_process_of_unverifiable_ownership` (Unit 004, margin-based, kept unchanged under Q-V11) failed once with "the worker never ran". It gives the job an 8 s wall time and waits for a first heartbeat under an external supervisor; when worker start-up exceeds 8 s, the supervisor times the job out before any heartbeat. This is the two-sided window recorded in O-G3 (Unit 004 report §15.3). It passed 5/5 in isolation immediately after, and in run 2. Its deterministic replacement B-T08 passed in both runs. No code was changed in response. Evidence: `stress-run1-failed.txt`. This is input to Q-V19.

## 8. Test-count reconciliation (implementation round; final in §18)

| Suite | Baseline (`151304a`) | Unit 005-A | Difference |
|---|---|---|---|
| Default | 1136 passed / 70 skipped | 1252 passed / 86 skipped | +116 passed, +16 skipped |
| SurGen + smoke roots | 1138 / 68 | 1254 / 84 | +116 / +16 |
| Stress (100) + hard-kill | 229 | 234 | +5 |
| BLOCKED BY HARDWARE per full run | 17 | 32 | +15 |

**New tests: 132** = `test_source_binding.py` 24 + `test_orchestration_source_integrity.py` 13 + `test_orchestration_timeouts.py` 10 + `test_hardware_authorizations.py` 15 + `test_hardware_catalog.py` 46 + `test_hardware_scenarios_local.py` 9 + `test_hardware_validation.py` 15.
- Passed here: 132 − 15 (V01–V15, BLOCKED BY HARDWARE) − 1 (`test_linux_descriptor_binding_reopens_the_verified_inode`, BLOCKED BY PLATFORM) = **116**; skipped **16**.
- 1136 + 116 = 1252; 70 + 16 = 86. 1138 + 116 = 1254; 68 + 16 = 84.
- The 17 existing hardware tests changed bodies, not count: B01 (`test_torch_encoders.py`), B02–B04, B05–B12, B13–B17 stay 17 skips. 17 + 15 = 32.
- Stress/hard-kill: +5 `hardkill` tests (A08, B-T04, B-T05, B-T08, B-T10); no new `stress` test.
- One existing test modified (§14 item 1); none removed.

## 9. Hardware-blocked tests

All 32 catalog tests are **BLOCKED BY HARDWARE** here (17 pre-existing B01–B17 + 15 new V01–V15). None has run on NVIDIA hardware; none is reported as passed. On the target, rows also stay blocked where the hardware is absent: B04 and the A/B part of V04 on a homogeneous host (Q-V4); B15–B17 below 4/8/16 free GPUs; V09–V11 without two accounts and the shared namespace. Additionally `tests/unit/test_source_binding.py::test_linux_descriptor_binding_reopens_the_verified_inode` is skipped as BLOCKED BY PLATFORM (Linux).

## 10. Scientific and artifact preservation evidence

`evidence/009-005-A/preservation-checks.md`:
- Smoke listing re-derived read-only: 200 files, `a680a938202ad76d0f65cbadab675c3b419011870e1147ed347d4c1c2073b704` (identical; pipeline not rerun).
- C2 binding `14fd2818ceec5c424f17700473d07c2c713567066ab866ceb72ff377bf0d3039`; 11/11 bound files identical.
- SPEC-008 specs/prompts, `projects/cohorts`, v1 pipelines and the C2 plan: no diff against `151304a`.
- Goldens `goldens-v1.json` `4bf0b709…`, `goldens-v2.json` `1a5395ff…`, `goldens-v2-enforced.json` `6027c04f…`: unchanged, and their suites pass.
- Default identity version 1; only orchestrated jobs use 2.
- Artifact identities: A10 (clone = descriptor = pre-005-A path reader); store format, manifests and readers unchanged; legacy readers untouched.
- The lost Unit 001 evidence was not reconstructed; `a680a938…` keeps its 2026-12-03 scope (O-G6).

## 11. Proposed authorization registry entry

`projects/spec009/proposed/hwval-agdx-campaign.proposed.yaml` — **status `proposed-inactive`**, outside the registry. It binds: campaign id; the approved code revision (to be set: the commit containing 005-A); validity window (proposed ≤ 14 days); `strict-fp32@1` only; device models and salted UUID hashes (from the reviewed Tier 1 inventory) and `max_gpus: 16`; fixtures F-SVS-01 (CC0, `ed92d5a9…`, 1,938,955 bytes) and, after C-A2, F-CZI-01 (CC-BY-4.0, `8634d055…`, 77,963,616 bytes; engineering fixture only); UNI `mass100k.b55a5ec` (`56ef09b4…`, 1,213,527,781 bytes); operations `runtime-inventory`, `fixture-encoder-inference`, `uni-inference`, `mil-training-synthetic`, `orchestration`, `performance-measurement`; limits 160 slides, 1,024 patches/slide, 200,000 patches, 20 GPU-hours, 25 GiB; the retention policy; `scientific_training: false`. Tests show the unfilled proposal is refused, the filled one loads, the live registry is empty, and campaigns that would permit scientific training, unknown operations or a relaxed profile are refused. Production CUDA remains prohibited.

## 12. Deployment prerequisites

Runbook §0–§11 and checklist. Before 005-B: reviewed Tier 1 inventory (Q-V1); the 005-A commit; the filled and committed campaign entry; the owner's written session authorization; the operator's own gated UNI access (for B05/B06/B11/B12); the shared namespace (2770, setgid group) and two accounts (V09–V11) with a narrow sudo rule; a local ext4/xfs run root; `PATHOLOGY_AI_HW_EVIDENCE_DIR` and a redaction salt. Multi-node, MIG/vGPU and network-mounted writable run roots stay unsupported.

## 13. Remaining Q-V decisions (implementation round; superseded by §16–§17)

| # | Open question | Proposed default |
|---|---|---|
| Q-V5 | H1 bound calibration authority | keep proposed bounds; report distribution |
| Q-V6 | Cross-device continuation if H4 is bitwise | out of scope; separate ADR |
| Q-V8 | Redaction of UUIDs, hosts, accounts | salted hashes and placeholders (implemented in the harness) |
| Q-V9 | Driver-difference refusal shown only by unit tests | yes |
| Q-V12 | MIG / vGPU / multi-container | out for Unit 005 |
| Q-V14 | Performance measured only | yes |
| Q-V15 | Reusable workers | decide after 005-B start-up measurements |
| Q-V16 | WSI sources on network storage | local only; the Linux binding refuses what it cannot verify |
| Q-V17 | Power-loss testing | stated limitation |
| **Q-V18 (new)** | F-CZI-01 is a SurGen-archive slide (S-BIAD1285 `SR1482_40X_HE_T198_01`), but spec §7 excludes SurGen slides. Allow it as the second tier-C fixture? | No; bind only F-SVS-01 (as proposed) |
| **Q-V19 (new)** | Retire the five margin-based O-C2 tests now that B-T01–B-T10 exist? | Keep them until 3 consecutive green full runs on both hosts (Q-V11 default) |

Decisions not silently resolved: none of the above was applied as a contract change.

## 14. Deviations and limitations

1. **Modified existing test** `test_oc3_reconciliation_refuses_a_mismatched_artifact_end_to_end`: it replaced the source while the worker was still running (after 3 heartbeats). The new before-finalize check now refuses that run in the worker (`JOB_INPUT_INTEGRITY`) instead of letting reconciliation do it, so the test failed on its stale timing. Its stated intent is a replacement **after** finalization; it now waits for the finalized manifest before replacing. Assertions unchanged.
2. **Behaviour change (intended, approved by Q-V10):** a source changed between the last commit and finalization now fails the job instead of being finalized and reported unbound afterwards; a reader failing on changed bytes is classified `JOB_INPUT_INTEGRITY` rather than `WORKER_EXCEPTION`.
3. **Small production API additions:** optional `clock` on `build_supervisor`; optional `campaign` on registry entries; `ChunkObserver.before_finalize`; a new event kind `bound-source-discarded`. No schema change.
4. **Start-up overhead** is measured from supervisor-observed phase changes (0.1 s resolution), because worker progress records carry no timestamps and changing that format was out of scope.
5. **Linux descriptor binding not executed** (macOS host). Its logic is shared with the macOS `/.vol` descriptor path, which is tested; the Linux-specific reopen is covered by V14/V15 on the target.
6. **Hardware tests could only be proven executable on CPU.** CUDA-specific calls (`fp32_precision` TF32 setters, `torch.cuda` RNG, `nvidia-smi` sampling, sudo-driven second user) have not run; a failure there on the target is an `ENVIRONMENT` or harness defect to fix, not a finding.
7. **Orchestrated tests drive `bootstrap.build_supervisor` directly**, the composition `pathology-ai-orchestrate run` uses; the CLI itself is exercised only by the optional manual commands in the runbook.
8. B08's UNI part runs only if the checkpoint is provided; otherwise it is recorded as not measured.
9. V09–V11 depend on host provisioning (accounts, namespace, sudo rule) that no local test can exercise.

## 15. Gate recommendation

**Accept Unit 005-A** as ready for architecture review: the WSI integrity gap is closed within the documented threat model, the timeout tests are deterministic, the hardware suite is executable with explicit prerequisites and authorization, the local suites pass (§7), and no scientific or artifact contract changed.

**G9-GPU-VALIDATION stays PENDING.** Next decisions for the reviewer: accept 005-A and authorize its commit; answer Q-V18/Q-V19; then authorize 005-B (Tier 1 inventory first, runbook §1).

C2 remains paused. Phase D remains unstarted. Nothing was committed or pushed.

## 16. Review conditions C-A1 … C-A5 (2026-12-04, after "Unit 005-A: APPROVED WITH CONDITIONS")

### C-A1 — Linux WSI integrity

Reviewed and documented precisely in spec 009-005 §13 (summary):

| Item | Finding |
|---|---|
| Path and symlink replacement | Isolated on Linux: the reader opens `/proc/self/fd/<n>`, the inode the worker holds, which stays readable even after it is unlinked; the job is refused at the next check |
| In-place mutation | **Detected, not prevented** by the descriptor. A read after the write sees the new bytes; the check before every chunk commit and before finalization refuses (`ctime` advanced), so nothing read after the write is committed or finalized |
| Mutation followed by restoration | Detected (`ctime` advanced on both writes). New tests on every mechanism here; L04 on Linux |
| Reader behaviour on the descriptor path | Valid only in the worker process (where the reader runs); independent offsets; no file extension, so detection is by content. Real CZI and real OpenSlide (F-SVS-01) give identical pixels through an extension-less inode view and through the clone here; L05 on Linux |
| Permissions and trust boundaries | Trusted: kernel, worker, its 0700 attempt directory, the operator account owning the sources. Untrusted: researchers/validation users and other unprivileged accounts |
| Does immutability depend on operator-protected storage? | **Yes.** It is now enforced: `PATHOLOGY_AI_PROTECTED_SOURCES=required` (managed multi-user deployments) refuses any source whose file or ancestor is owned by the worker's account, group/other-writable (on Linux this bounds POSIX ACLs through the mask), or writable by the worker. Runbook §3.1 provisions `/srv/pathology-ai/sources` (owner `pai-data`, `2755`/`0444`) |
| Residuals | Writes through a pre-existing shared writable mapping; same-tick writes on coarse timestamps; privileged actors; network filesystems. All require write access to the source, which §13.2 removes from researchers |
| Blocker | **None.** The implementation enforces the documented contract |
| Unit 005-C | Linux acceptance tests L01–L07 (`tests/integration/test_linux_source_integrity.py`), BLOCKED BY HARDWARE here |

Code: `infrastructure/source_binding.py` (`protection_problems`, `protection_required`, `bind_source(require_protected=…)`).

### C-A2 — Q-V18

F-CZI-01 is approved exclusively as an engineering fixture. The inactive proposal now binds exactly two real WSI fixtures: F-SVS-01 (`ed92d5a9…`, 1,938,955 bytes, CC0-1.0) and F-CZI-01 (`8634d055…`, 77,963,616 bytes, CC-BY-4.0). Both checksums are tied by a test to the constants of the existing reader-conformance tests. No WSI downloaded; no SurGen artifact read or modified; outputs to independent engineering output roots (runbook §5). The registry stays empty.

### C-A3 — Q-V19: retirement of the five timing-sensitive tests

Before retiring them, B-T03 gained the two assertions only the old test had (deadline = start + wall time; attempt ended at or after the deadline), and B-T11 was added as the one real-clock test (no injected clock; deterministic because the worker is held until signalled; ordering only).

| Retired test (`test_orchestration_completion.py`) | Its assertions | Replaced by | Coverage |
|---|---|---|---|
| `test_oc2_wall_time_is_a_failure_distinct_from_cancellation` | FAILED `JOB_WALL_TIME_EXCEEDED`/timeout; deadline ≈ start + wall; ended ≥ deadline; `wall-time-exceeded` < `sigterm-sent`; attempt cancelled `JOB_CANCELLED`; store interrupted with ≥1 chunk; reservations released; a user cancellation stays CANCELLED/user/no code | B-T03 (all timeout assertions, now including deadline and ended), B-T09 (timeout vs user cancellation side by side), B-T11 (real clock) | Equal, plus: no sleep-based window; the timed job is shown RUNNING until the deadline |
| `…worker_ignoring_sigterm_is_killed_and_resources_follow_termination` | SIGTERM ignored; between SIGTERM and SIGKILL the device lock and reservation are held and the job is CANCELLING; then SIGKILL, FAILED, locks and reservations free | B-T07 | Stronger: holds 20 supervisor steps between the signals and checks the worker is alive and no SIGKILL was sent |
| `…timeout_after_publication_keeps_the_valid_artifact` | SUCCEEDED from reconciliation, `cancel_reason` timeout, `attempt-ended` reason timeout, store finalized | B-T06 | Stronger: also asserts CANCELLING through the grace period and SIGTERM before SIGKILL |
| `…the_persisted_deadline_survives_a_supervisor_restart` | external supervisor killed; deadline persisted; adopted, `wall-time-exceeded`, `sigterm-sent`; one attempt | B-T05 (and B-T04, restart before the deadline) | Stronger: event order asserted; the before-deadline case added |
| `…timeout_never_signals_a_process_of_unverifiable_ownership` | stale start token: `ownership-unknown`, no signal, worker alive, CANCELLING, reservation held; one attempt at the end | B-T08 | Stronger: also past the grace period; final state pinned (SUCCEEDED) |

Real-process integration coverage is preserved: every replacement runs real worker processes; B-T04/B-T05/B-T08 kill a real external supervisor process; resource release is asserted on real lock files and ledger reservations. Production timeout semantics are unchanged (no production file was touched for C-A3). Historical failure evidence is untouched: `evidence/009-004-completion/roundA-*.txt` and `evidence/009-005-A/stress-run1-failed.txt` (the 005-A stress failure of the last retired test).

**Count effect:** default −5 + 1 = −4; stress/hard-kill −4 (four retired tests were `hardkill`; B-T11 is not).

### C-A5 — Hardware suite

- All 32 tests (B01–B17, V01–V15) are executable and traceable: `tests/unit/test_hardware_catalog.py` proves one-to-one catalog ↔ gated test functions and the absence of placeholders; every scenario body is dry-run on CPU (`test_hardware_scenarios_local.py`).
- Outcomes are separated: BLOCKED BY HARDWARE, BLOCKED BY AUTHORIZATION, BLOCKED BY DEPLOYMENT PREREQUISITES (skips), FAILED (misconfigured or invalid authorization, exceeded limits, unmet criteria). Every run prints the four counts (`tests/conftest.py`); none is a hardware validation result. V14 and V15 no longer carry the `cuda` marker (they need the Linux host, not a GPU).
- **Limits are enforced, not recorded:** cumulative pre-checks of GPU-seconds, slides, patches and storage (plus patches per slide) against the campaign; a hard subprocess and stage-drive timeout from the test's remaining GPU-time allowance; post-test accounting of what was actually written (stores, rows, arrays, bytes; synthetic MIL bags counted apart) charged to `budget.json`, failing the test above its declaration. Three declarations were raised to match their bodies (B01 256, B08 2,048, B12 4,096 patches). Unit tests show each enforcement path.

## 17. Remaining architecture questions (C-A4) — not resolved here

| # | Exact question (spec §11.1) | Alternatives | Recommendation | Impact |
|---|---|---|---|---|
| **Q-V5** | "H1 tolerance calibration: who sets the final bounds, and from what evidence?" | (a) keep the proposed bounds (rel. L2 median ≤ 1e-5, max ≤ 1e-4, cosine ≥ 0.99999) and treat any excess as a finding; (b) calibrate from the measured B05 distribution with a reviewer-approved margin; (c) per-GPU-model bounds | (a) for Unit 005; (b) only as a later ADR if B05 fails for a documented hardware reason | (a) B05 may fail on some GPUs and stop the campaign; (b)/(c) change a numerical contract and need an ADR |
| **Q-V6** | "If H4 shows bitwise equality on equivalent GPUs, is a cross-device continuation policy (relaxing `same-physical-device@1`) wanted?" | (a) report only; keep `same-physical-device@1`; (b) a new policy `equivalent-device@1` for profile-equal GPUs, by ADR; (c) relax automatically on equality | (a) now; (b) only with repeated evidence across sessions | (b) improves recovery when a GPU disappears; risks undetected nondeterminism if equality is not stable. (c) violates N-7 |
| **Q-V8** | "Evidence redaction: may GPU UUIDs, hostnames and account names appear in committed evidence?" | (a) no: salted short hashes and placeholders (implemented); (b) UUIDs in clear, hosts redacted; (c) everything in clear | (a) | (a) keeps committed evidence free of infrastructure identifiers; traceability back to hardware needs the operator-held salt |
| **Q-V9** | "Q9 requires equivalent driver versions. Two driver versions cannot be tested on one host without changing the driver. Is a driver-difference refusal shown only by unit tests (synthetic profiles) acceptable?" | (a) yes, unit tests only; (b) a second host with another driver; (c) change the driver on AGDX | (a) | (a) leaves real driver mismatch untested on hardware; (c) is prohibited (no host changes) |
| **Q-V12** | "MIG instances, vGPU and multi-container deployments: in or out?" | (a) out for Unit 005, recorded by the inventory; (b) MIG in, after UUID/profile assessment; (c) containers sharing one lock namespace | (a) | (a) MIG-partitioned or containerized AGDX GPUs cannot be validated until a later unit; the inventory reveals whether this matters |
| **Q-V14** | "Performance: confirm that scaling efficiency and start-up overhead are measured only, with no pass thresholds" | (a) measured only (Q-N8); (b) thresholds after Unit 005 | (a) | (a) B12 and stage metrics never fail on speed; regressions are a reviewer judgement |
| **Q-V15** | "Reusable workers (Q-O2): decide after the start-up measurements of B13 and the stages?" | (a) decide after 005-B data; (b) keep one-process-per-job permanently; (c) introduce reusable workers now | (a) | (c) would weaken contamination isolation (N-12) before evidence exists |
| **Q-V16** | "May WSI sources (read-only) sit on network storage, given that the source re-checks rely on inode and `ctime` semantics?" | (a) local filesystems only for Unit 005; (b) allowed where the descriptor binding verifies (it refuses otherwise); (c) stage sources to local disk first (content-addressed, by operator) | (a), revisit in SPEC-010 with (c) | (a) AGDX sources must be local or staged locally; (b) depends on NFS/Lustre `ctime` behaviour not validated |
| **Q-V17** | "Power-loss durability (R-3, S-8): attempt power-loss testing on Linux, or keep it as a stated limitation?" | (a) stated limitation; (b) a dedicated non-shared test machine; (c) VM-level crash injection | (a) | (a) durability remains a design property (sync order), not a tested one |

## 18. Final local validation and consolidation (after C-A1 … C-A5)

Host: macOS (Darwin 27.2), Apple M4 Pro, CPU/MPS, torch 2.14.1, no CUDA. All **first runs**; no failure occurred in this round. Evidence: `evidence/009-005-A/final-*`.

| Check | Result |
|---|---|
| `ruff check .`, `ruff format --check .` | Pass (311 files) |
| strict `mypy` | Pass (217 source files) |
| Default suite | **1264 passed, 95 skipped, 0 failed** |
| SurGen + smoke roots | **1266 passed, 93 skipped, 0 failed** |
| Stress (100 trials) + hard-kill | **230 passed** |
| Validation status block (both full runs) | BLOCKED BY HARDWARE 39 (32 catalog tests + 7 Linux L-tests); BLOCKED BY AUTHORIZATION 0; BLOCKED BY DEPLOYMENT PREREQUISITES 0; BLOCKED BY PLATFORM 1; FAILED 0 |
| Golden digests | Pass (in the suites); fixture files unchanged |
| Smoke listing | 200 files, `a680a938202ad76d0f65cbadab675c3b419011870e1147ed347d4c1c2073b704`, after all runs (pipeline not rerun) |
| C2 binding / bound files | `14fd2818ceec5c424f17700473d07c2c713567066ab866ceb72ff377bf0d3039`; 11/11 identical |
| SPEC-008 protocol, cohorts, v1 pipelines, C2 plan | No diff against `151304a` |
| Authorization registry | Unchanged (empty); the proposal stays inactive |
| Default identity version | 1 (orchestrated jobs only: 2) |

**Earlier first-run failures, preserved and reconciled:** implementation round, SurGen run 1 (2 failures, my wrong environment values; `surgen-run1-misconfigured.txt`) and stress run 1 (1 failure of the margin test since retired under C-A3; `stress-run1-failed.txt`). Unit 004 round A evidence unchanged.

**Count reconciliation (against the implementation round, then against `151304a`)**

| Change | Default passed | Default skipped | Stress/hard-kill |
|---|---|---|---|
| Implementation round | 1252 | 86 | 234 |
| C-A1 `test_source_binding.py` +9 (restoration ×2, protected ×3, CZI reader ×2 pass; OpenSlide reader ×2 skip without the fixture variable) | +7 | +2 | 0 |
| C-A1 `test_linux_source_integrity.py` L01–L07 (7 items, Linux only) | 0 | +7 | 0 |
| C-A5 `test_hardware_catalog.py` +9 | +9 | 0 | 0 |
| C-A3 B-T11 added | +1 | 0 | 0 |
| C-A3 five margin tests retired (four `hardkill`) | −5 | 0 | −4 |
| **Final** | **1264** | **95** | **230** |

Against `151304a` (1136 / 70 / 229): +128 passed, +25 skipped (15 V-tests, 7 L-tests, 1 Linux-only unit test, 2 OpenSlide-fixture tests), stress/hard-kill +1 (5 new `hardkill` − 4 retired). SurGen + smoke: 1138 + 128 = 1266; 68 + 25 = 93. The OpenSlide bound-view test was run with the fixture variable separately (`tests/unit/test_source_binding.py`: 32 passed, 1 skipped).

**Consolidation review** (`git diff 151304a` plus new files): every change is in the approved scope (SPEC-009 governance and evidence; `infrastructure/{source_binding,worker,embedding_store,reconciliation,supervisor,authorizations}.py`; `bootstrap.py`; `tests/`; `projects/spec009/proposed/`). The Unit 004 consolidation documents left uncommitted on 2026-12-04 (gate ledger, §15 of the Unit 004 report, `evidence/009-004-consolidation/`, the Unit 005 planning files) are included, as their commit needed the owner's authorization, which this decision gives. No WSI, weights, embeddings, arrays, checkpoints, credentials, binaries or host-specific values are staged (checked by file type and by searching for the host name and home path).
