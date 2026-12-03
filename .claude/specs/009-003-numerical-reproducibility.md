# SPEC-009 Unit 003 — Numerical Reproducibility

**Status:** Approved for implementation with conditions (2026-12-01); implemented. Gate G9-NUMERICS is **PENDING**. The review decisions are in §13; the report is `.claude/reports/009-003-numerical-reproducibility.md`.
**Parent:** SPEC-009 §10, Unit 003 (gaps G6, G7, G8)
**Decisions it implements:** ADR-009B (strict FP32; D1–D9, D8a–D8c), ADR-009A (profile fields), ADR-009C (preservation)
**Depends on:**
- Unit 001 (`bfd6837`): locks, claims, staged publication;
- Unit 002 (`3faa19d`): v2 identities, execution profiles, provenance;
- G9-IDENTITY conditions I-1 … I-11.

**Task:** `.claude/prompts/009-003-numerical-reproducibility.md` (TASK-009-003)

## 1. Problem (verified in the code and on torch 2.14.1)

| Gap | Today | Evidence |
|---|---|---|
| G8 strict FP32 | Nothing sets or verifies TF32. On torch 2.14, `cudnn.conv.fp32_precision` and `cudnn.rnn.fp32_precision` default to **`tf32`**. UNI's `patch_embed.proj` is a `Conv2d`. Mixing the legacy setters (`allow_tf32`) with the new API makes legacy getters raise `RuntimeError` | Readiness report 1.4; probes P1 and 2026-12-01 |
| G6 accelerator RNG | `TorchMILModel` uses `fork_rng(devices=[])` and `get_rng_state()`, which cover the CPU only. `torch.manual_seed` inside the fork reseeds every device globally. Dropout on an accelerator draws from that device's global generator. `F.dropout` accepts no generator | Readiness probe P3: MPS weights change when the work is interleaved or disturbed |
| G7 CUDA determinism | `torch.use_deterministic_algorithms(True)` is applied around MIL steps, but `CUBLAS_WORKSPACE_CONFIG` is never set or checked, so cuBLAS raises late and untyped. UNI inference does not enable deterministic algorithms; it only records the flag. cuDNN `benchmark` and `deterministic` are never set | `plugins/mil/torch_models.py`, `plugins/models/torch_runtime.py` |
| Profiles | Unit 002 records numerics as `observed` / `unenforced`, and refuses every CUDA v2 request | Unit 002 §5.4 and §5.5 |

## 2. Scope

**In scope**
- A process-wide `NumericalContext` shared by UNI extraction and MIL training (§3).
- The `strict-fp32@1` policy (§4).
- Accelerator RNG isolation for MIL (§5).
- The deterministic CUDA preflight (§6).
- The observed→enforced profile transition (§7).
- Declarative v2 configuration (§8, condition I-9).
- The legacy v1 execution policy (§9).
- Tests (§10), including NVIDIA hardware tests that are BLOCKED BY HARDWARE here.

**Out of scope**
- TF32, FP16, BF16 and AMP.
- The orchestrator (Unit 004).
- Running on NVIDIA hardware (Unit 005).
- Changing the default identity version (I-4).
- Any change to SPEC-008 or C2-bound files.

**Not lifted by this unit (I-6).** CUDA v2 execution stays refused at the pipeline and service entry points. Unit 003 implements and tests the enforcement path; Unit 005 lifts the refusal, under a separate authorization, after hardware validation (Q-N1).

## 3. Numerical execution context (`plugins/models/numerics.py`, torch-only)

### 3.1 Lifecycle and ownership

```text
with NumericalContext(policy=STRICT_FP32_V1, device="cuda:1") as ctx:   # or cpu / mps
    ...                     # load the model, probe, encode or train
    ctx.check()             # at every batch / epoch boundary and before every commit or publish
    attestation = ctx.attestation()   # enforced NumericsProfile, only while verified
```

| Phase | Behaviour |
|---|---|
| **Preflight** (nothing changed yet) | Device available. Policy supported for the device kind. torch exposes the new `fp32_precision` API. Autocast disabled for the device type and for CPU. CUDA: the §6 preflight. Any failure raises `NumericalPreflightError` (`NUMERICAL_PREFLIGHT`) |
| **Acquire** | A module-level registry (behind a `threading.Lock`) holds at most **one** active context per process: owner thread, policy, device key, depth |
| **Save** | Every setting the policy controls (§4.2), read through the **new** API only, plus `warn_only` and autocast state |
| **Apply** | New API only, from parent to child: global, backend, operator (§4.2). `torch.use_deterministic_algorithms(True, warn_only=False)`. CUDA: `cudnn.benchmark = False`, `cudnn.deterministic = True` |
| **Verify** | Read every setting back. Any mismatch, or any exception from a getter (for example the legacy/new API mixing error), restores the saved values and raises `NumericalPolicyError` (`NUMERICAL_POLICY`). Execution never starts unverified |
| **Attest** | `ctx.attestation()` returns `NumericsProfile(policy="strict-fp32@1", status=enforced, settings=<read-back values>)`. It is refused after a violation and outside the active window |
| **Check** | `ctx.check()` re-reads everything. Any difference makes the context **sticky-violated** and raises `NumericalPolicyViolationError` (`NUMERICAL_POLICY_VIOLATION`) |
| **Release** | Final `check()`; then restore the saved values in reverse order through the same API; then verify the restoration. A restore failure raises `NumericalContextRestoreError`, chained to any body exception. A body exception always propagates; restoring happens in `finally` |

### 3.2 Nesting and concurrency

| Situation | Result |
|---|---|
| Same thread, same policy and same device, entered again (for example the encoder probe inside an extraction) | Re-entrant: depth + 1, no re-apply; verified on entry; only the outermost exit restores |
| Same thread, different policy or device | `NumericalContextConflictError` (`NUMERICAL_CONTEXT_CONFLICT`); the active context is untouched |
| Another thread enters while a context is active (any policy) | `NumericalContextConflictError`. The settings are process-global, so two numerical workloads never share a process (parallelism is by process, Unit 004) |
| Exit from a non-owner thread | `NumericalContextConflictError` |
| After `fork` | The child does not own the context (pid check, as for the Unit 001 locks); any use raises |

### 3.3 Limits of protecting process-global settings (stated, not solved)

1. **External code is only detected at check points.** Code that does not take part in the context (a third-party library, another thread, a C extension) can change a flag between two checks.
   - A change that persists is **detected** at the next `check()`; the run fails closed and nothing compliant is published.
   - A change that is **reverted before the next check** is **undetectable**. Batches computed meanwhile may have run under other settings.
2. **Side effects on other threads.** Other threads of the process see the strict settings while the context is active. This is a side effect on them, not a protection.
3. **Settings outside the policy.** The context guards only the settings listed in §4.2. Other global state (SDPA backend selection, thread counts) is either pinned explicitly (§4.3) or recorded in the profile but not guarded.
4. **Mitigation.** One numerical workload per process, using dedicated worker processes (Unit 004), and checks before every commit and publication. Nothing makes in-process protection airtight.

### 3.4 "Never publish as compliant when enforcement failed"

| Point | Rule |
|---|---|
| Embedding chunk | `ctx.check()` runs immediately **before every `commit_chunk`**. A violation raises before the commit, so the chunk is not committed |
| Embedding finalize | `ctx.check()` immediately before `finalize`. A violation leaves the store `INTERRUPTED`; it is never finalized |
| MIL epoch and publication | `ctx.check()` after every epoch and before `save()`. A violation means no checkpoint is published (Unit 001 staging is discarded) |
| Provenance | Every failure is recorded with `outcome = failed` and the error code (Unit 002 path) |

## 4. `strict-fp32@1`

### 4.1 Meaning

`fp32` means IEEE single precision for matrix multiplication, convolution and recurrent operators, on every backend, with no implicit reduced precision.

### 4.2 Controlled settings (new API only; legacy `allow_tf32` setters never called)

| Setting | Target | Device kinds |
|---|---|---|
| `torch.backends.fp32_precision` | `ieee` | all |
| `torch.backends.cuda.matmul.fp32_precision` | `ieee` | all (set explicitly, so no level inherits `none`) |
| `torch.backends.cudnn.fp32_precision` / `.conv` / `.rnn` | `ieee` | all (the default for `conv` and `rnn` is `tf32`) |
| `torch.backends.mkldnn.fp32_precision` / `.matmul` / `.conv` / `.rnn` | `ieee` | all (oneDNN on CPU can use reduced precision) |
| `torch.get_float32_matmul_precision()` | read back as `highest` (never set through the legacy setter) | all |
| `torch.are_deterministic_algorithms_enabled()` / `is_deterministic_algorithms_warn_only_enabled()` | `True` / `False` | all |
| `torch.backends.cudnn.benchmark` / `.deterministic` | `False` / `True` | cuda |
| `CUBLAS_WORKSPACE_CONFIG` | `:4096:8` or `:16:8` (§6) | cuda |
| `torch.is_autocast_enabled(<device type>)`, `torch.is_autocast_enabled("cpu")` | `False` | all |

Every level is set explicitly. This avoids inheritance ambiguity, and it keeps the legacy getters consistent, since partially set hierarchies make them raise.

### 4.3 Tensor dtype and autocast requirements

- Only `Precision.FP32` is accepted under the policy; other precisions raise `NumericalPolicyError`. Encoder descriptors already reject FP16 and BF16.
- **On entry** to protected execution, the encoder and MIL adapters verify that every parameter and buffer of the module is `float32` and on the selected device.
- Inputs are converted to `float32` before the forward pass, and outputs are `float32` (already so in `TorchEncoder` and `TorchMILModel`). A non-`float32` tensor reaching the forward raises.
- Autocast must be disabled on entry and at every check. No `torch.autocast` block is opened anywhere in protected code.
- **Scaled dot-product attention:** under the strict policy on CUDA, `torch.nn.attention.sdpa_kernel` pins the **math** backend for the UNI forward pass. The pinned backend is recorded in the profile (Q-N3: math only, or math plus efficient after hardware evidence).

### 4.4 Recording

- The read-back values form `NumericsProfile.settings` of the enforced profile.
- The enforced key set is larger than Unit 002's observed set (mkldnn levels, the cuDNN backend level, `warn_only`, autocast, the SDPA backend). Unit 003 therefore introduces **`pathology-ai.execution-profile/2`**.
- `/1` stays readable, keeps its key sets, and continues to describe the Unit 002 observed artifacts (Q-N2).

## 5. Accelerator RNG isolation (MIL; `plugins/mil/torch_models.py`)

### 5.1 Design

**Per-model state.** Each model keeps its own state: `(cpu_state, device_state | None)`, where the device is the selected `cuda:<i>` or `mps`.

**Initialization**
- `fork_rng(devices=[i], device_type=<kind>)`: for CPU, `devices=[]`.
- Seed the **CPU** generator only (`torch.default_generator.manual_seed(seed)`) and the **selected** device generator only (`torch.cuda.default_generators[i].manual_seed(seed)`, or `torch.mps.manual_seed(seed)`).
- Build the module, then capture both states. The fork restores every external state on exit.
- `torch.manual_seed`, which reseeds all devices, is never called.

**Each training step**
- Fork the same `(CPU, selected device)` generators.
- Set the model's saved states, run the step, and capture the new states.
- The fork restores the external states, also on exceptions. A failed step does not advance the model's saved state.

**Unrelated devices are never touched.** Only the selected device is forked and seeded.

**Evaluation and prediction** use no randomness (`eval` mode, no dropout) and need no fork. A test checks that they consume no RNG.

**Concurrency.** RNG state is process-global per device, and `fork_rng` is not thread-safe. Protected training therefore runs only inside the `NumericalContext`, whose single-owner rule (§3.2) excludes concurrent training in the same process. Nested forks in the same thread are stack-safe.

### 5.2 v1 preservation

- The new RNG path is used **only for v2 experiments**. v1 `TorchMILModel` behaviour, and therefore every v1 checkpoint, is unchanged (Q-N4).
- On CPU, v1 and v2 seeding produce the **same** CPU generator state. v2 CPU training is therefore expected to be bit-identical to v1 CPU training for the same configuration, which is a regression test.
- On MPS and CUDA, v2 differs from v1 by design: v1 depends on unrelated work, as P3 showed.

### 5.3 Readiness P3, promoted

The P3 scenarios become permanent regression tests (§10 R1–R5):
- solo × 2;
- interleaved with a second model;
- disturbed by unrelated CPU and device draws.

All must give identical weights for v2 on CPU and MPS, and on CUDA in Unit 005. A **characterization test** pins the v1 MPS defect, so that a change to legacy behaviour cannot happen unnoticed (Q-N4).

## 6. Deterministic CUDA preflight (G7)

| Requirement | Rule |
|---|---|
| `CUBLAS_WORKSPACE_CONFIG` | Must be `:4096:8` or `:16:8`, **present in the process environment at interpreter start** (captured when `plugins.models.numerics` is imported) and unchanged at context entry. cuBLAS reads it when its handle is created, which is effectively the first cuBLAS call. A value set later cannot be trusted. Missing, invalid or changed raises `NumericalPreflightError` |
| Initialization order | The env var at process start, then `NumericalContext` entry (preflight, apply, verify), **then** model load and probe, then the identity and profile, then the store or claim, then any patch read or training step. The launcher (Unit 004) sets the variable. The library never sets it |
| Deterministic algorithms | `use_deterministic_algorithms(True, warn_only=False)` for both UNI and MIL (review decision Q12). No silent fallback |
| cuDNN | `benchmark = False`, `deterministic = True`; read back |
| Unsupported deterministic operations | torch raises `RuntimeError` for operations without a deterministic implementation. The adapters wrap it as `NondeterministicOperationError` (`NONDETERMINISTIC_OPERATION`), fail closed, and record failed provenance. There is no warn-only mode and no fallback |
| Effective verification | Everything in §4.2, re-read at every check |
| CUDA already initialized | Allowed only if the env var was present at interpreter start. Otherwise refused, because handles created earlier may predate the configuration |

## 7. Integration with v2 execution profiles

| Requirement | Design |
|---|---|
| `enforced` only from successful enforcement | `NumericsProfile(status=enforced)` is produced **only** by `NumericalContext.attestation()` while the context is active, verified and not violated. The observer takes the attestation as a parameter (`observe(device, frameworks, attestation=…)`), checks that the attestation's context is the active one, and reports its read-back values. The static test (Unit 002 B6) is narrowed: `numerics.py` and the domain are the only places allowed to mention `ENFORCED` / `strict-fp32@1` |
| Synthetic observers cannot authorize production | `require_qualified` refuses CUDA unless `source == runtime-observed` **and** the numerics are enforced. Synthetic profiles stay engineering-only, with a limitation |
| Profile reflects the effective settings | The settings are the attestation's read-back values, not the policy's targets |
| Identity binds the enforced profile before protected execution | The order is §6 "Initialization order". The v2 run identity or experiment identity is computed from the enforced profile **before** the store is opened or the claim is taken |
| Failed enforcement leaves nothing compliant | §3.4 |
| Resume and reuse | An enforced profile has a different digest from an observed one, so different identities. A resume re-enters the context and must derive the **same** identity, which proves the same enforced profile. Checkpoint reuse is by identity, which includes the profile. Observed (Unit 002) and enforced artifacts can never be resumed into or reused as each other |
| Operational provenance | Unchanged from Unit 002: never digested |
| Default | `identity_version = 1` stays the default (I-4) |

## 8. Declarative v2 configuration (condition I-9)

The C2-bound files (`pipelines/wsi-patch-embedding-uni.v1.yaml`, `pipelines/wsi-tissue-patch-extraction.v1.yaml`) are never edited.

**Embedding pipelines**
- New, separately versioned definitions, for example `pipelines/wsi-patch-embedding-uni.v2.yaml` (`wsi-patch-embedding-uni@2.0.0`) and `pipelines/wsi-patch-embedding.v2.yaml`.
- Their `embed` stage declares `identity_version: 2` and `numerics: strict-fp32@1`.
- The registry loads them beside v1, and v1 digests are unchanged.

**MIL**
- A new `pathology-ai.mil-experiment-config/2` adds `identity_version`, `numerics` and `placement` to the validated schema. Config `/1` is unchanged and stays v1-only.

**Validation**, at load time with typed errors:
- `identity_version = 2` requires `numerics = strict-fp32@1` and an `exact@2` dataset;
- `numerics` without `identity_version = 2` is refused;
- CUDA devices are refused until the Unit 005 authorization (I-6);
- unknown keys are refused.

**CLI.** `pathology-ai-embed` and `pathology-ai-mil` accept the v2 definitions and configurations. Their summaries print the profile ref, the numerics status and the provenance record location.

(Q-N5: whether I-9 belongs in Unit 003 or in a separate unit before 004.)

## 9. Legacy (v1) execution policy

**v1 is unchanged** (I-10). v1 readers, digests and verification are untouched, and no new numerical semantics are applied to v1 runs.

**Known v1 hazards on accelerators (documented, not silently changed)**

| v1 path | Hazard |
|---|---|
| UNI on CUDA | `fp32` label while cuDNN convolutions run in TF32; no deterministic settings; unverified (AC-012) |
| MIL on CUDA | No `CUBLAS_WORKSPACE_CONFIG`, so `use_deterministic_algorithms(True)` fails late and untyped. Plus the RNG defect |
| MIL on MPS with dropout > 0 | RNG not isolated (P3) |
| UNI on MPS (used by the smoke E2E run) | No RNG involved; MPS has no TF32. No new hazard identified; it stays allowed |

**Proposed restriction (needs explicit approval, Q-N6).** Refuse v1 execution on **CUDA**, for UNI and MIL, with `LegacyExecutionRefusedError` (`LEGACY_EXECUTION_REFUSED`), pointing to v2 `strict-fp32@1`.
- This changes no v1 artifact and no CPU or MPS behaviour.
- It is a change of legacy behaviour, so it is **not** implemented without approval.
- The alternative is to keep v1 CUDA, flagged with `cuda-numerics-unverified` (ADR-009B D9).

v1 MIL on MPS with dropout: keep it, with a recorded limitation `legacy-accelerator-rng-not-isolated` (Q-N4).

## 10. Test matrix (this host: CPU and MPS)

| ID | Test | Area |
|---|---|---|
| R1 | v2 CPU: solo × 2, interleaved, disturbed give identical weights | RNG |
| R2 | v2 MPS: same as R1 (P3 promoted) | RNG |
| R3 | External CPU and MPS RNG states are identical before and after init, train step and evaluation; unrelated devices are not reseeded | RNG |
| R4 | An exception inside a train step restores the external states and does not advance the model state | RNG |
| R5 | v2 CPU weights equal v1 CPU weights for the same configuration (seeding equivalence); v1 MPS defect characterization | RNG, legacy |
| N1 | Context apply, verify and restore on normal exit; restore after a body exception; verified restoration | Context |
| N2 | Nested same-config context is re-entrant; nested different device or policy raises a conflict; a second thread raises a conflict; non-owner exit; use after fork | Context |
| N3 | Read-back mismatch (simulated by a setter that does not stick) is refused, restored, and nothing executes | Context |
| N4 | External change between checks (new and legacy setter) is a sticky violation: no commit, no finalize, no publish, failed provenance | Violation |
| N5 | Autocast enabled at entry or during the run is refused; non-`float32` parameters or inputs are refused | Dtype |
| N6 | Invalid or unsupported policy or precision raises typed errors | Policy |
| P1 | CUDA preflight (pure function, testable here): missing, invalid and changed `CUBLAS_WORKSPACE_CONFIG`; CUDA initialized without the start-time var | Preflight |
| P2 | Nondeterministic operation under the policy (a CPU op without a deterministic kernel, if one exists; otherwise BLOCKED BY HARDWARE) gives a typed error and no fallback | Preflight |
| E1 | Enforced profile only from an active, verified context; attestation refused after a violation or exit; observed ≠ enforced digest | Profiles |
| E2 | Synthetic enforced CUDA profile refused for execution; incomplete or unsupported profiles refused | Profiles |
| E3 | v2 CPU and MPS enforced extraction end to end: enforced identity bound before the store opens; failure before open leaves no store | Integration |
| E4 | Violation mid-extraction gives an interrupted store with no finalize; a resume with a fresh context derives the same identity and finalizes; content equals the uninterrupted run | Resume |
| E5 | MIL: violation in an epoch gives no checkpoint; reuse requires the same enforced profile; an observed-profile experiment is never reused as an enforced one | Reuse |
| G1 | v1 goldens (`73fd6fc`) and Unit 002 v2 goldens reproduce; new enforced-profile goldens pinned | Goldens |
| G2 | Unit 001 stress and hard-kill suites; every Unit 002 test | Regression |
| L1 | v1 runs set no numerical flag (spy on the setters) | Legacy |

## 11. NVIDIA hardware tests (all BLOCKED BY HARDWARE here; Unit 005)

| ID | Test | Expected | Kind |
|---|---|---|---|
| H1 | Real UNI, CUDA strict vs CPU, same patches (synthetic tiles, no WSI) | Per row: relative L2 error ≤ 1e-5 (median) and ≤ 1e-4 (max); cosine ≥ 0.99999. The TF32 deviation is reported alongside, to show that strictness matters | **tolerance** |
| H2 | Repeated UNI extraction, same GPU, same profile | content digest identical | **bitwise** |
| H3 | Repeated MIL training, same GPU, same profile | `weights.bin` SHA-256 and predictions identical | **bitwise** |
| H4 | Equivalent GPUs (same profile), UNI and MIL | Measured and reported. Bitwise equality expected but **not assumed** (I-8). A mismatch is reported, never silently accepted (Q-N7) | measured |
| H5 | RNG isolation on CUDA: R1–R4 on `cuda:i`; unrelated `cuda:j` not reseeded | bitwise | **bitwise** |
| H6 | Deterministic preflight on a real context: P1 and P2 with real cuBLAS | typed errors, no fallback | behaviour |
| H7 | SIGKILL during strict CUDA extraction, then resume (Unit 001 K1 on CUDA) | identical content digest | **bitwise** |
| H8 | Performance: strict + deterministic vs default (TF32, benchmark) throughput on UNI and MIL | Reported ratio; informational, no threshold (Q-N8) | measurement |

**Bitwise vs tolerance.**
- *Bitwise* means byte-identical outputs: content digest or SHA-256 equality. It is required only for repeated runs under the same profile on the same device.
- *Tolerance* means equivalence within stated bounds. It applies only across device kinds (CUDA vs CPU).
- Cross-GPU equivalence (H4) is measured, and it determines Q-N7.
- The proposed tolerances are initial values, to be calibrated and recorded on hardware in Unit 005.

## 12. Acceptance (G9-NUMERICS)

- R1–R5, N1–N6, P1, E1–E5, G1, G2 and L1 pass on this host.
- P2 passes or is BLOCKED BY HARDWARE.
- H1–H8 are BLOCKED BY HARDWARE, never reported as passed.
- Both full suites green, ruff and strict mypy clean.
- v1 and Unit 002 goldens unchanged; C2 binding and smoke artifacts unchanged.
- No CUDA v2 execution is reachable outside the hardware tests until Unit 005 is authorized (I-6).
- The default identity version is unchanged (I-4).

## 13. Architecture review decisions (2026-12-01)

| # | Decision (architecture review, 2026-12-01) | Implemented as |
|---|---|---|
| Q-N1 | Controlled CUDA v2 path for **engineering hardware validation** (Unit 005), distinct from **production scientific execution** (prohibited until G9-GPU-VALIDATION and a scientific authorization). No unrestricted bypass flag | `HardwareValidationAuthorization` (purpose `engineering-hardware-validation`), loaded only from the reviewed registry `projects/spec009/hardware-validation-authorizations.yaml` (empty). It is passed explicitly (pipeline extra, `train(authorization=…)`), and the artifacts it produces carry an engineering-validation limitation |
| Q-N2 | `execution-profile/2` approved; `/1` preserved; observed never rewritten into enforced; enforced ≠ observed identity | `/2` holds enforced `strict-fp32@1` torch numerics only; `/1` unchanged, with digests domain-tagged by schema; golden-tested distinct identities |
| Q-N3 | CUDA SDPA math backend; effective backend bound to the profile; no silent fallback | Flash, mem-efficient and cuDNN SDPA disabled, math enabled, on every device kind; the four flags are bound in the profile and guarded by every check |
| Q-N4 | v1 MIL RNG preserved; v2-only isolation | `isolated_rng` on v2 only; v1 MPS defect characterized by tests |
| Q-N5 | Declarative v2 in Unit 003 | `pipelines/wsi-patch-embedding-uni.v2.yaml`; `mil-experiment-config/2`; load-time validation; engineering examples in `projects/examples/spec009/` |
| Q-N6 | Fail-closed refusal of **new** v1 CUDA extraction and training; v1 reading and verification preserved | `LegacyExecutionRefusedError` (a `DeviceUnavailableError`) before the encoder is created or training starts |
| Q-N7 | No placement in identity; four cases distinguished; cross-device continuation of a partial store unauthorized until Unit 005 validates it; initial policy requires verified bitwise equivalence | `same-physical-device@1`, enforced from operational provenance (never identity). Strict sessions write a `started` record that survives SIGKILL. MIL has no training-state resume; checkpoint reuse is reuse |
| Q-N8 | Measurement-based performance, no thresholds | H8 defined: throughput, peak accelerator and host memory, strict, deterministic and SDPA overheads |
| Q-N9 | Check points accepted; checks before work, after computation, before publication; Unit 004 enforces one workload per process | `check()` before work, before every chunk commit, after every MIL epoch, immediately before `finalize` / `save`; limits stated in §3.3 |
