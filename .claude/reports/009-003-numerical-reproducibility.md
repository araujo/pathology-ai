# Report: SPEC-009 Unit 003 — Numerical Reproducibility

**Date:** 2026-12-01
**Authorization:** architecture review of 2026-12-01, "Unit 003 approved for implementation with conditions". The decisions Q-N1 … Q-N9 are in spec 009-003 §13 and ADR-009B D10.
**Design:** `.claude/specs/009-003-numerical-reproducibility.md`. **Task:** `.claude/prompts/009-003-numerical-reproducibility.md`.
**Baseline:** `3faa19d`. All changes are uncommitted.
**Outcome:** **Implemented and verified on CPU and MPS (macOS).**
- Strict FP32 enforcement, v2 RNG isolation, the deterministic preflight, enforced profiles (`execution-profile/2`), declarative v2 configuration and the legacy CUDA refusal are in place.
- Every earlier golden digest is preserved, and both full suites are green.
- All CUDA and multi-GPU checks are **BLOCKED BY HARDWARE**.
- One significant pre-existing defect was found (F-1, §8).

**G9-NUMERICS: APPROVED WITH CONDITIONS** (architecture review, 2026-12-03). CPU/MPS engineering validation is accepted; CUDA, Linux and multi-GPU certification remain pending. Conditions N-1 … N-12 are in §13; the F-1 resolution and publication-lifecycle verification are in §14.

> **Note on the authorization text.** The authorization message was truncated in §8 ("…Nested and conflicting contexts. Forked"). Its deliverables and restrictions sections were not received. I followed every restriction of the previous gates: no Units 004–005, no default change, no SPEC-008 or C2 change, no WSI, no real extraction or training, no commit, no push. The deliverables follow the established report convention. Please re-send the missing part if it changes anything.

> An enforced profile means *the runtime settings were verified*. It is **not** proof of hardware-level numerical equivalence (I-8). CPU and MPS v2 artifacts stay engineering-only until G9-NUMERICS (I-5).

---

## 1. Environment

| Item | Value |
|---|---|
| Host | Apple M4 Pro, macOS 27.2.1 (26B131), arm64, local APFS, AC power, `caffeinate -dimsu` |
| Software | Python 3.12.13, torch 2.14.1 (no CUDA), numpy 2.5.4 |
| Devices | CPU and MPS verified. **No NVIDIA hardware and no Linux**: every CUDA behaviour is unverified, and H1–H8 are BLOCKED BY HARDWARE |
| Constraints kept | No WSI, no real extraction or training, no SurGen retraining; synthetic fixtures only (torch fixture encoder, synthetic MIL cohorts). C2 paused, Phase D unstarted, roadmap preserved, nothing committed |

## 2. Files changed

### New files

| File | Purpose |
|---|---|
| `plugins/models/numerics.py` | `NumericalContext` (lifecycle, registry, nesting, conflicts, fork contamination, attestation, checks, verified restore), `cuda_preflight`, dtype verification, typed nondeterministic-operation errors, `NumericalContexts` provider |
| `infrastructure/authorizations.py` | The reviewed registry loader for engineering hardware-validation authorizations (Q-N1) |
| `projects/spec009/hardware-validation-authorizations.yaml` | The registry itself: **empty**; entries only by approved decision |
| `pipelines/wsi-patch-embedding-uni.v2.yaml` | Declarative v2 UNI pipeline (`2.0.0`). Identical to `1.0.0` apart from `identity_version: 2` and `numerics: strict-fp32@1` |
| `projects/examples/spec009/mil-v2-cpu.yaml`, `mil-v2-mps.yaml` | Engineering-only `mil-experiment-config/2` examples |

### Modified production files

| File | Change |
|---|---|
| `domain/execution.py` | `execution-profile/2` (enforced key sets, digest domain-tagged by schema, so `/1` digests are unchanged); `NumericsAttestation`; `HardwareValidationAuthorization`; CUDA gating with authorization; legacy CUDA refusal; outcomes `started` and `contaminated`; `physical_device` and `require_same_device_continuation` (Q-N7) |
| `domain/errors.py` | `NUMERICAL_POLICY`, `NUMERICAL_PREFLIGHT`, `NUMERICAL_POLICY_VIOLATION`, `NUMERICAL_CONTEXT_CONFLICT`, `NUMERICAL_CONTEXT_RESTORE`, `PROCESS_CONTAMINATED`, `NONDETERMINISTIC_OPERATION`, `CROSS_DEVICE_CONTINUATION`, `LEGACY_EXECUTION_REFUSED` (a subclass of `DeviceUnavailableError`) |
| `plugins/models/runtime_profile.py` | Enforced numerics only from a **current** attestation; a stale or foreign one is refused |
| `plugins/models/torch_runtime.py` | `TorchEncoder.verify_numerics()`; missing deterministic kernels raise a typed error |
| `plugins/mil/torch_models.py`, `plugins/mil/__init__.py` | v2 `isolated_rng`; `verify_numerics()`; two-step host conversion for v2 (F-1). v1 path unchanged |
| `plugins/embedding/operations.py`, `plugins/embedding/streaming.py` | Identity and numerics validation; legacy CUDA refusal; the strict context around encoder creation through finalize; check before every commit and before finalize; `started` and `contaminated` provenance; Q-N7 continuation check |
| `application/mil_training.py` | `experiment(numerics=, authorization=)`; `train(authorization=)` with context, checks, v2 RNG isolation, contamination provenance; legacy CUDA refusal |
| `ports/__init__.py` | `NumericalContextProvider`, `NumericalExecution`; the observer accepts an attestation; the MIL factory accepts `isolated_rng` |
| `bootstrap.py` | Load-time validation of declared identities; numerical context provider wired into MIL |
| `infrastructure/mil_config.py` | `mil-experiment-config/2`, validated at load time. `/1` is unchanged and cannot select `exact@2` |
| `cli.py` | v2 configuration passed through; v2-only summary keys (v1 output unchanged) |

### Tests

**New:** 71 local tests and 8 hardware test definitions:
- `tests/unit/test_numerical_context.py` (25);
- `tests/unit/test_mil_rng_isolation.py` (10);
- `tests/integration/test_numerics_v2_pipeline.py` (10);
- `tests/integration/test_numerics_mil_v2.py` (7);
- `tests/integration/test_declarative_v2.py` (19);
- `tests/integration/test_numerics_hardware.py` (8, H1–H8, BLOCKED BY HARDWARE);
- `tests/numerics_goldens.py` with the pinned fixture `tests/fixtures/spec009/goldens-v2-enforced.json`.

**Modified existing tests, each by design and listed so the reviewer can check them (§9):**
- `test_dependency_rules.py`: allowlist gains `plugins/models/numerics.py`;
- `test_execution_profile.py`: the B6 check is narrowed;
- `tests/execution_support.py`: `FakeObserver` accepts an attestation; `make_profile_v2` added;
- `test_storage_format_preservation.py`: one test appended.

### Documents

Spec 009-003 (status and §13 decisions), TASK-009-003, ADR-009A D10, ADR-009B D10, ADR-009C D9, SPEC-009 status.

## 3. Numerical execution context: lifecycle and ordering

```text
preflight (clean process, device, autocast off, CUDA: CUBLAS_WORKSPACE_CONFIG + init state)
 → acquire (single owner: pid, thread, policy, device; same-thread same-config nests)
 → save → apply (new API, parent→child) → read back + verify  ── mismatch: restore, raise, nothing ran
 → [embedding] encoder load + probe → verify dtypes → attestation → enforced profile → identity
   → prior provenance → STARTED record → open store → continuation check → check()
   → encode … check() before EVERY commit … → check() → finalize (publish)
 → [MIL] attestation → profile == declared → claim → model + dtypes → check()
   → epochs … check() after each … → check() → save (publish) → release claim
 → release: final check; restore parent→child; verify restore
      restore failed: artifact already validated and published → provenance CONTAMINATED,
      process contaminated (every further workload refused, v1 included), typed error raised
 → success provenance written after release
```

- **Publication.** It never precedes a validation that could still fail: the last `check()` is immediately before `finalize` or `save`.
- **Restore failure.** It never invalidates the published artifact (execution integrity), but it does contaminate the process. A contaminated process runs nothing further (`ProcessContaminatedError`).
- **Settings applied** (all read back): every `fp32_precision` level set to `ieee` (global; `cuda.matmul`; `cudnn` with `conv` and `rnn`; `mkldnn` with `matmul`, `conv` and `rnn`); `float32_matmul_precision == highest` (read only); deterministic algorithms on, warn-only off; autocast off on CPU and on the device; SDPA flash, mem-efficient and cuDNN off, math on. For CUDA additionally: cuDNN benchmark off, cuDNN deterministic on, and `CUBLAS_WORKSPACE_CONFIG` recorded.
- **Legacy APIs.** The legacy `allow_tf32` accessors and `set_float32_matmul_precision` are never called. Verified on torch 2.14: a partially set hierarchy makes the legacy getters raise, so every level is set explicitly.
- **Limits** (spec §3.3), stated plainly:
  - a setting changed by non-participating code and reverted between two checks is **undetectable**;
  - other threads in the process see the strict settings while the context is active;
  - the mitigation is one workload per process, enforced by Unit 004.
- **Fork.** A child forked during an active context is contaminated at once. Tested with `os.fork`.

## 4. RNG isolation (v2 only, Q-N4)

**Design**
- Each model owns its CPU and selected-device generator states.
- Initialization and every step fork exactly `(CPU, selected device)`, set the model's states, and capture them only if the step succeeds.
- Only the CPU generator and the selected device's generator are seeded; `torch.manual_seed` is never called.
- Evaluation and prediction draw nothing (tested).

**Randomness audit**
- Torch RNG (initialization, dropout) is the only stochastic source in MIL training. Bag subsampling and batch order are SHA-256 ranks.
- No Python `random`, NumPy RNG or data loader is involved.
- UNI inference uses no RNG.
- No isolation is claimed for any other source.

**Evidence (P3 promoted)**

| Case | Weights | Result |
|---|---|---|
| v2 CPU: solo × 2, interleaved, disturbed | `29e86bfb…` everywhere | isolated |
| v2 MPS: solo × 2, interleaved, disturbed | `3212502d…` everywhere | **isolated** (was `fdf39bc2…` / `700c9c6a…` in v1) |
| v2 CPU vs v1 CPU | identical | seeding equivalence |
| v1 MPS | interleaved ≠ solo | legacy defect preserved and characterized |
| Real CUDA | — | BLOCKED BY HARDWARE (H5) |

## 5. CUDA deterministic preflight and the launch contract

**Launch contract** (Unit 004 must implement it):
- The launcher sets `CUBLAS_WORKSPACE_CONFIG ∈ {":4096:8", ":16:8"}` in the worker's environment **before the process starts**.
- The worker's first CUDA use happens inside a numerical context.

**What the preflight verifies, and what it does not**
- It verifies that the value is valid *now*, and that, if CUDA was already initialized, an earlier context verified the same value before that initialization.
- It does **not** claim that reading `os.environ` proves the variable existed at interpreter start.
- Unverifiable states are refused: CUDA initialized before any context, or the value changed.
- Operations without a deterministic kernel raise `NondeterministicOperationError`, with no warn-only mode and no fallback.

**Gates**
- Production CUDA v2 remains disabled.
- Authorized engineering validation passes the gate and then requires real hardware: tested here up to `DeviceUnavailableError`, before any patch read.

## 6. Execution-profile integration

| Requirement | Evidence |
|---|---|
| Attestations only from successful enforcement | The observer refuses stale, inactive and foreign-device attestations; attestation is refused after a violation or release (tests) |
| Enforced profile bound before the store opens or the claim is taken | §3 ordering; E3 tests: the strict CPU and MPS profiles are `execution-profile/2`, `source = runtime-observed`, `status = enforced` |
| Observed and enforced never mix | Distinct store ids and experiment identities (pipeline, MIL and golden tests) |
| Synthetic profiles cannot authorize production | `require_qualified`: CUDA needs a runtime source, enforced numerics and an authorization |
| Resume and reuse compatibility | A resume derives the same identity under a fresh context. A violation leaves an `INTERRUPTED` store (chunk 0 committed, chunk 1 refused) with records `started` and `failed: NUMERICAL_POLICY_VIOLATION`. The resume finishes with the clean run's content digest. Checkpoint reuse matches by identity, including the profile |
| Provenance independent of identity | Unchanged from Unit 002. Q-N7 is enforced *from* provenance, never through identity |

**Q-N7, the four cases**

| Case | Status |
|---|---|
| 1. Independent WSIs on equivalent GPUs | Separate stores; allowed by identity (Unit 002) |
| 2. Resuming a partial store on another device | Refused: `same-physical-device@1`. A refused attempt is recorded but is not evidence of authorship. A partial store without provenance is refused as unverifiable. Unit 005 decides any relaxation from evidence |
| 3. Interrupted MIL training | No training-state resume exists; training restarts from the beginning under the claim |
| 4. Reusing a published checkpoint | Allowed by identity. It is reuse, not resume |

## 7. Declarative v2 configuration (I-9, Q-N5)

**Pipelines**
- `pipelines/wsi-patch-embedding-uni.v2.yaml` loads beside v1, and the v1 and C2-bound files are byte-identical (tested against the binding).
- Load-time validation (`bootstrap.validate_declared_identity`) refuses:
  - v2 without `strict-fp32@1`;
  - a CUDA device;
  - `numerics` without v2;
  - an unknown policy or version.
- A bad pipeline file fails when it is loaded, with the file and stage named.

**MIL configuration**
- `mil-experiment-config/2` requires `identity: {version: 2, numerics: strict-fp32@1}`, `exact@2` and `training.device ∈ {cpu, mps}`.
- `/1` is unchanged and cannot select `exact@2`. The smoke configuration still loads as v1.

**Engineering examples:** CPU and MPS MIL configurations; the UNI v2 pipeline (CPU by default, `embed.device=mps` override).

**Contract for Unit 004:** declared v2 definitions plus a placement per worker, an authorization only from the reviewed registry, and the launch environment of §5.

## 8. Finding F-1 (pre-existing, significant): v1 MIL validation on MPS uses unwritten buffers

**What happens.** On torch 2.14 MPS, `tensor.to("cpu", torch.float64)` returns an **unwritten buffer**, because MPS has no float64. The result is zeros normally, and NaN once deterministic algorithms fill uninitialized memory.

**Verified:**
- the combined conversion gives `[0.0, 0.0]`, or `[nan, nan]` under determinism;
- the two-step `.to("cpu").to(torch.float64)` gives the correct values;
- float32 conversions are unaffected, so UNI embeddings, including the smoke run's MPS embeddings, are correct.

**Impact on v1.** `TorchMILModel._output` used the combined call. **v1 MIL training on MPS** therefore computed **validation logits and attention weights as zeros**, which makes validation loss, metrics and early-stopping selection unreliable.

**Not affected**
- Final evaluation and prediction, which always run on CPU (`INFERENCE_DEVICE`).
- The smoke E2E MIL run, which used CPU.
- The C2 plan, which uses MPS only for UNI.

**Action taken**
- v2 uses the two-step conversion: strict MIL training on MPS now passes, and its scores match CPU.
- v1 is unchanged, as Q-N4 requires, and a characterization test pins the defect.

**Decision (2026-12-03): refuse new v1 MIL training on MPS.** This is implemented; see §14.

## 9. Deviations and changes to existing tests

| Item | Why |
|---|---|
| `test_dependency_rules.py`: allowlist gains `plugins/models/numerics.py` | It is a torch runtime module, like `torch_runtime.py`, and every importer loads it lazily. The rule's intent is unchanged |
| `test_execution_profile.py::test_unit_002_production_code_never_claims_enforcement` narrowed | Planned in spec 009-003 §7. The invariant is now "only `domain/execution.py` and `plugins/models/numerics.py` may produce `NumericsStatus.ENFORCED`". Selecting the policy by name is legitimate |
| `tests/execution_support.py` (`FakeObserver`, `make_profile_v2`) | Port signature change (attestation). Synthetic enforced profiles for tests |
| `require_qualified` checks CUDA before the schema of enforced numerics | It keeps a committed Unit 002 assertion unchanged; both orders refuse |
| `_train_claimed` takes positional parameters | A committed Unit 002 test patches it with a positional stub |
| Failure provenance in v2 MIL only after protected work begins | It preserves Unit 002 §8: refusals before any work are typed errors, not records |
| H1–H8 bodies are definitions (skip with their purpose) | They need hardware and an authorization. Unit 005 completes them on NVIDIA |
| The authorization text was truncated (§0 note) | Restrictions were carried over from the previous gates |

## 10. Test evidence

| Check | Result |
|---|---|
| `ruff check`, `ruff format --check` | Pass (260 files) |
| `mypy` (strict, 182 files) | Pass |
| Unit 003 tests | 71 passed (CPU and MPS), plus 1 golden test; 8 H tests BLOCKED BY HARDWARE |
| Full suite, default environment | **952 passed, 65 skipped**, 0 failed. Baseline at `3faa19d`: 879 / 57 |
| Full suite, SurGen roots | **953 passed, 64 skipped**, 0 failed (baseline 880 / 56) |
| Unit 001 stress (100 trials) and hard-kill | **13 passed** |
| Unit 002 tests | All pass; v2 goldens (`goldens-v2.json`) reproduced |
| Golden digests | v1 (`73fd6fc`), Unit 002 v2 and the new enforced goldens all reproduce |
| Smoke E2E, read-only | Pass; tree and all 200 hashes unchanged |
| C2 binding, regenerated | `14fd2818…3039`, identical; every bound file unchanged |
| BLOCKED BY HARDWARE in the suite | 12: the existing CUDA test, 3 T16, 8 H |

**Count reconciliation.** The default suite grew from 879 to 952 passing tests, that is by 73:
- 71 new Unit 003 tests (25 + 10 + 10 + 7 + 19);
- 1 appended golden test;
- 1 new parametrized case of the existing `test_pipeline_documents_round_trip_and_validate`, which now also covers `wsi-patch-embedding-uni.v2.yaml`.

The skips grew from 57 to 65: the 8 H tests. A collect-only comparison against `3faa19d` confirmed that no test was removed.

### Acceptance matrix (spec §10 and §12)

| Rows | Status |
|---|---|
| R1–R5 (RNG; CPU and MPS) | **PASS** |
| N1–N6 (context, nesting, conflicts, fork, verification, violations, autocast, dtypes, policy) | **PASS** |
| P1 (CUDA preflight, pure) | **PASS** |
| P2 (nondeterministic operation) | **PASS** for the typed wrapping; the real kernel is BLOCKED BY HARDWARE (H6) |
| E1–E5 (profiles, integration, violation and resume, MIL reuse) | **PASS** |
| G1 (goldens), G2 (Units 001 and 002 regressions), L1 (v1 sets no flag; legacy CUDA refused) | **PASS** |
| H1–H8 | **BLOCKED BY HARDWARE** |

## 11. Remaining limitations

1. **CUDA is untested.** Contexts, cuBLAS, cuDNN determinism, SDPA math on CUDA, RNG on CUDA, and the authorization path beyond the gate are all unverified (Unit 005).
2. **Check-point detection only.** Changes reverted between checks are undetectable (Q-N9). One workload per process is a Unit 004 requirement.
3. **The launch environment cannot be proven from inside the process.** The preflight refuses unverifiable states instead.
4. **Fixture encoder on MPS.** Strict MPS extraction was exercised with the fixture encoder only. UNI on MPS under strict settings is untested here (no weights used), as is the effect of SDPA math pinning on UNI memory and throughput (H8).
5. **Deterministic algorithms on MPS** passed for the fixture encoder and attention MIL. Other models may raise `NondeterministicOperationError` (fail closed).
6. **F-1 is open for v1** (§8).
7. **Process contamination is per process.** Recovery means starting a new worker process (Unit 004).

## 12. Recommended G9-NUMERICS decision

**APPROVE WITH CONDITIONS,** for strict numerics on the CPU/MPS engineering environment.

Basis:
- the enforcement, attestation, RNG isolation, preflight and declarative contracts are implemented and tested;
- every golden set is preserved;
- every CUDA path fails closed, or reaches only the authorized engineering gate.

Proposed conditions:
1. **CUDA:** H1–H8 are executed on NVIDIA hardware in Unit 005, under a registry authorization, before any CUDA claim.
2. **F-1:** decided (fix v1 or refuse new v1 MPS MIL training) before any v1 MPS MIL training is used.
3. **Unit 004:** implements the launch contract (§5) and one workload per worker process.
4. **Defaults:** v2 remains engineering-only and the default stays v1 until explicitly authorized (I-4, I-5).

Units 004–005 stay unauthorized. Multi-GPU execution stays **NO-GO**. C2 stays paused, Phase D unstarted, and nothing is committed or pushed.

## 13. Gate decision: G9-NUMERICS (2026-12-03)

**APPROVED WITH CONDITIONS.** CPU/MPS engineering validation is accepted. CUDA, Linux and multi-GPU certification remain pending.

| # | Condition (G9-NUMERICS, 2026-12-03) |
|---|---|
| N-1 | H1–H8 become executable hardware tests and run on NVIDIA in Unit 005 |
| N-2 | Real UNI strict-numerics execution remains unverified |
| N-3 | Enforced profiles attest runtime settings, not hardware-level numerical equivalence |
| N-4 | The default `identity_version` remains 1 |
| N-5 | v2 remains engineering-only |
| N-6 | Production CUDA remains prohibited |
| N-7 | Cross-device continuation remains prohibited until explicitly validated and approved |
| N-8 | Interrupted MIL training restarts from the beginning |
| N-9 | Checkpoint reuse is not training resume |
| N-10 | Unit 004 enforces one active workload per worker process |
| N-11 | Contaminated workers are terminated |
| N-12 | CUDA environment variables are supplied before worker launch |

## 14. Consolidation (2026-12-03)

### 14.1 F-1 resolved: new v1 MIL training on MPS is refused

**The refusal**
- `refuse_legacy_mps_mil_training` (domain) raises `LegacyExecutionRefusedError` (`LEGACY_EXECUTION_REFUSED`) from `MILTrainingService.train`, **before** any claim, lock, model creation or training.
- The v2 two-step conversion fix is kept, and so is the characterization test that pins the original v1 defect.

**Preserved**
- v1 CPU training and v1 CPU inference and evaluation (tested).
- MPS embedding extraction: float32 conversions are unaffected.
- Every legacy identity, reader and verification.

**Historical artifacts.** Any v1 MIL checkpoint trained on MPS before this change may have been **selected on unreliable validation metrics**: validation logits and attention were zeros. No such checkpoint is part of SPEC-008 (the smoke E2E MIL ran on CPU). No historical artifact was modified, and nothing was retrained.

**Regression test:** `test_new_v1_mps_training_is_refused_before_any_claim` covers the refusal (no checkpoint root is created), followed by v1 CPU training and evaluation in the same service.

### 14.2 Publication lifecycle verified

| Event | Outcome | Process | Evidence |
|---|---|---|---|
| Violation detected **before** publication (any check up to the one immediately before `finalize`/`save`) | Run fails; nothing compliant published (store `INTERRUPTED`, no checkpoint); provenance `failed: NUMERICAL_POLICY_VIOLATION` | **Clean**: settings restored; the worker may continue | `test_a_violation_before_publication_never_contaminates` (embedding), `test_a_violation_during_training_publishes_nothing` (MIL), `test_a_violation_before_publication_fails_without_contaminating` (unit) |
| Violation detected **at release, after** a validated publication (`mark_published` is called right after `finalize`/`save` or on reuse) | The artifact stays: it was validated by a passing check immediately before publication, and nothing was computed afterwards. The run raises; provenance `contaminated: NUMERICAL_POLICY_VIOLATION` | **Contaminated**: no further workload, v1 included | `test_a_violation_after_publication_keeps_the_store_and_contaminates_the_worker`, `test_a_violation_after_publication_keeps_the_checkpoint_and_contaminates`, `test_a_violation_after_publication_contaminates_the_worker` |
| **Restore failure** after a validated publication | The artifact stays; provenance `contaminated: NUMERICAL_CONTEXT_RESTORE` | **Contaminated** | `test_restore_failure_after_publication_contaminates_the_process`, `test_a_failed_restore_contaminates_the_process` |

- **No schema or storage contract changed.** The `contaminated` outcome was introduced earlier in Unit 003, before this commit.
- **Test-bug fix found during this review.** Two tests used `monkeypatch.undo()`, which also reset the fixture-patched contamination flag and made one "not contaminated" assertion vacuous. They now restore only the patched method, and assert the flag first.

### 14.3 Final consolidation evidence (2026-12-03)

**Test runs**

| Check | Result |
|---|---|
| `ruff check`, `ruff format --check`, strict `mypy` (182 files) | Pass |
| Full suite, default environment | **958 passed, 65 skipped**, 0 failed. The earlier 952/65 plus the 6 consolidation tests: F-1 (1), post- and pre-publication lifecycle (2 embedding, 1 MIL, 2 unit) |
| Full suite, SurGen roots | **959 passed, 64 skipped**, 0 failed |
| Unit 001 stress (100 trials) and hard-kill | **13 passed** |
| Golden digests | v1, Unit 002 v2 and the Unit 003 enforced goldens all reproduce |
| C2 binding, regenerated | `14fd2818…3039`, identical; every bound file unchanged |

**Smoke E2E artifacts, read-only.** The opt-in test passes: 5 stores finalized, both checkpoints equal, tree unchanged during the test. The Unit 001 baseline listing, kept in a session scratchpad, was **lost** between sessions, so the 200-file hash comparison against it could not be repeated today. This is an **evidence-retention gap** (recorded in `.claude/reports/009-verification-record.md` §1). The following is partial evidence only and **not equivalent** to that comparison:
- no entry of the run directory is newer than the run itself (2026-11-11);
- the run's own `steps.sha256` re-verifies 10 of 11 entries. The eleventh, `projects/cohorts/surgen-msi/cohort.yaml`, differs because that file was committed in its final form on 2026-11-13 (`e8d3d2f`, D-11/D-12), after the smoke run hashed its working draft. It is unchanged throughout SPEC-009 and is not C2-bound;
- a fresh listing (200 files, SHA-256 `a680a938…`) was captured for later comparisons. It was persisted in Unit 004 as `.claude/reports/evidence/009-smoke-e2e-listing-a680a938.sha256` (amended 2026-12-03 under the Unit 004 authorization; the original wording called the partial evidence "equivalent").

**A false alarm, resolved.** A `_verification` directory that seemed to have vanished from `smoke_e2e/` belongs to `surgen-msi/embeddings/`. It is intact and unmodified since 2026-11-04.
