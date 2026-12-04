# ADR-009B — Strict FP32 Precision

**Status:** Accepted with conditions. G9-ARCHITECTURE was approved with conditions on 2026-11-29, and the review decisions are incorporated below. Implementation is authorized for SPEC-009 Unit 001 only.
**Date:** 2026-11-27
**Related:** SPEC-009 (Unit 003), ADR-009A (the numerics fields of the execution profile), ADR-006 (explicit precision, no AMP), ADR-007 (MIL determinism); readiness report 009 (G6, G7, G8; matrix 1.4, 1.5, 3.3, 3.4)

## Context

SPEC-006 declares precision explicitly (`fp32`), and the descriptors reject FP16 and BF16. Nothing, however, controls the *math mode*:

- On torch 2.14 the defaults are `cuda.matmul.fp32_precision = none` (IEEE in practice) and **`cudnn.conv.fp32_precision = tf32`**.
- UNI (ViT-L/16) has one convolution, `patch_embed.proj`. On an Ampere or newer GPU, a run labelled `fp32` would compute its patch embedding in TF32, and its manifest would not say so.
- `TorchEncoder` records `deterministic_algorithms`, but not the TF32 state.

**MIL determinism holds on CPU only.**
- `fork_rng(devices=[])` and `get_rng_state()` capture only the CPU generator, so dropout on an accelerator uses the global device generator. The probe showed weights changing on MPS when other work ran in the same process.
- `torch.use_deterministic_algorithms(True)` on CUDA needs `CUBLAS_WORKSPACE_CONFIG`, which nothing sets or checks.

**Measured on torch 2.14.1 (this host):**
- After the new `fp32_precision` API has been used for some flags but not all, *reading* a legacy flag (`torch.backends.cudnn.allow_tf32`) raises a `RuntimeError` about mixed APIs.
- A legacy *write* is still accepted, and silently resets the new-API value.

These flags are global to the process.

## Decisions

### D1 — FP32 means strict IEEE FP32

`Precision.FP32` means IEEE single precision for every matrix multiplication, convolution and recurrent operator, with no implicit TF32 on any device. On CUDA this is enforced, not assumed.

### D2 — Scope: UNI extraction and MIL training

The policy applies to:
- every `TorchEncoder` batch, and the load-time probe;
- every MIL training, evaluation and prediction step.

The CPU path also runs inside the context, so that the recorded settings are uniform across devices. On CPU the flags have no numerical effect.

### D3 — One numerical context, using only the new API

A single implementation, `NumericalContext`, lives in a runtime module of `plugins/`, shared by models and MIL. On entry it:
1. saves every flag it is about to change;
2. sets, **through the new `fp32_precision` API only**: `torch.backends.fp32_precision`, `cuda.matmul`, `cudnn.conv` and `cudnn.rnn` to `ieee`. All operator families are set, so that the legacy getters stay consistent and do not raise;
3. sets `torch.set_float32_matmul_precision("highest")`, `cudnn.benchmark = False`, `cudnn.deterministic = True` and `torch.use_deterministic_algorithms(True)`;
4. **reads every flag back** and fails with a typed `NumericalContextError` if any value differs from the one requested.

On exit (normal or exceptional) it restores the saved values in reverse order.

The legacy `allow_tf32` setters are never used.

### D4 — Record the effective settings

**What is recorded.** The values read back in D3 step 4 form the `numerics` part of the ADR-009A execution profile:
- `math_mode` (`ieee`), each per-operator precision, `float32_matmul_precision`;
- `cudnn_benchmark`, `cudnn_deterministic`, `deterministic_algorithms`;
- on CUDA, `cublas_workspace_config`.

**Where it goes.** Into the embedding runtime report, the v2 store identity (through the profile digest), the MIL v2 experiment runtime and the checkpoint limitations.

**Re-verification.** The flags are re-read at every batch boundary (encoder) and every epoch boundary (MIL). If anything has changed them, for example a third-party library using the legacy setters, the run fails with a typed `ModelInferenceError`. The changed values are never recorded as if they were the intended ones.

### D5 — Global state is restored safely, and conflicts are refused

**Ownership**
- The context is process-wide and owned by an explicit holder object.
- Entering it again with the *same* configuration from the same holder is reentrant (a depth counter); only the outermost exit restores.
- A module-level lock serializes entry and exit.

**Refusals.** Each raises the typed `NumericalContextConflictError`:
- a second holder entering with a *different* configuration while a context is active, from any thread;
- any attempt to leave the context from a thread that does not own it.

**Exceptions**
- Restoring happens in `finally`.
- If restoring itself fails, the error is raised. It is chained to the original exception and never swallowed.

### D6 — The accelerator RNG is isolated (MIL)

**Fork and restore**
- Training forks and restores the generator of the model's *own* device (`cuda:<index>` or `mps`) together with the CPU generator.
- The per-model generator state holds both, and `torch.manual_seed` is never called in a way that reseeds devices globally.

**Contract.** Equal seed, data, configuration and execution profile give bit-identical weights, whatever else runs in the process.

### D7 — Deterministic CUDA preflight

**Check.** Before the first CUDA allocation, a requested `cuda` device requires `CUBLAS_WORKSPACE_CONFIG` to be `:4096:8` or `:16:8`. Otherwise a typed `DeviceUnavailableError` names the variable, before any patch is read or any batch runs.

**Responsibility.** The launcher of Unit 004 sets the variable for its workers. The library never sets it itself, because it only takes effect if set before the CUDA context starts.

### D8 — Out of scope: TF32, FP16, BF16

- No TF32 precision value is introduced.
- FP16 and BF16 stay rejected by the current descriptors.
- A future reduced-precision mode needs its own ADR, its own `Precision` value and its own profile version. It is never a variant of `fp32`.

### D8a — Review decisions (2026-11-29)

- **Q12:** deterministic algorithms (D3 step 3) are **required** for the new CUDA UNI execution contract, not only for MIL. Unit 005 measures the performance impact. Any later relaxation needs its own decision.
- **Q13:** if the effective numerical settings, as read back, violate the approved contract, the run fails closed with a typed error. Flags are never silently re-applied.

### D8b — Boundary with SPEC-009 Unit 002 (2026-11-30)

**What Unit 002 defines.** The numerics fields (`NumericsProfile`: policy, status, and per-runtime settings) are defined in Unit 002 and recorded with `status = observed` and `policy = unenforced`. Unit 002 changes no flag, RNG or determinism setting.

**What only Unit 003 may produce.** `status = enforced` and `policy = strict-fp32@1`. A test checks that no other production code mentions them.

**Until then:**
- every CUDA v2 request is refused before any work;
- CPU and MPS v2 artifacts carry the `numerics-unenforced` limitation (engineering validation only).

### D8c — G9-IDENTITY conditions (2026-12-01)

- Observed numerical profiles are never treated as enforced (I-7).
- CUDA v2 execution stays prohibited until the enforcement contract is implemented and hardware validation is authorized (I-6).
- Equivalent profiles do not establish bitwise numerical equivalence (I-8).

### D10 — Unit 003 review decisions (2026-12-01)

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

**Lifecycle ordering.**
- A publication (finalize or save) happens only after a passing check, and before the context is released.
- If restoring the settings fails after a publication, the artifact stays valid (its execution was verified), but the process is contaminated: provenance records `outcome = contaminated`, and no further workload runs in that process, v1 included.

### D11 — G9-NUMERICS conditions and publication lifecycle (2026-12-03)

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

- A violation detected before publication fails the run and leaves the process clean.
- A violation found at release after a validated publication, or a restore failure, contaminates the worker. The published artifact stays valid, and the outcome is recorded as `contaminated`.

### D9 — CUDA remains unverified until it has been tested

Until G9-GPU-VALIDATION is approved:
- every result produced on CUDA carries the limitation `cuda-numerics-unverified (SPEC-009 G9-GPU-VALIDATION pending)` in its manifest or checkpoint limitations;
- every CUDA test is reported as BLOCKED BY HARDWARE.

## Consequences

### Benefits

- An `fp32` label is true on every device.
- Results record the numerics they were actually computed with.
- MIL determinism holds on accelerators under the same contract as on CPU.

### Trade-offs

- Strict FP32 and deterministic algorithms are slower on CUDA than TF32 or benchmark mode.
- Some operations may have no deterministic CUDA kernel. They then fail closed, and need an explicit decision.
- Process-global flags forbid running two differently configured numerical workloads in one process. That is intentional; parallelism comes from processes (Unit 004).

## Deferred

- TF32, FP16 and BF16 modes.
- Per-operation tolerance budgets across GPU models.
- Deterministic guarantees for multi-GPU collective operations (none are used).

## Acceptance

Accept with G9-ARCHITECTURE. Unit 003 is accepted at G9-NUMERICS, with these conditions:
- on CPU and MPS: flags restored after normal exit and after an exception, conflicts refused, settings read back and recorded, P3 identical;
- the CUDA items listed in D9 stay BLOCKED BY HARDWARE until Unit 005.

The review decisions Q12–Q13 are recorded in D8a and in SPEC-009 §17. Nothing in this ADR is implemented in Unit 001.

## Implementation note — Unit 004 (2026-12-03)

No decision of this ADR changes. The orchestration launch contract (N-10 … N-12):
- **What the supervisor sets for every worker.** `CUBLAS_WORKSPACE_CONFIG` (`:4096:8` or `:16:8`); `NVIDIA_TF32_OVERRIDE=0`; pinned thread variables (`OMP`, `MKL`, `OPENBLAS`, `VECLIB`, `NUMEXPR`); `PYTHONHASHSEED=0`; `CUDA_VISIBLE_DEVICES` set to the slot's UUID (empty for CPU and MPS workers).
- **What it removes.** `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` and `PYTORCH_ENABLE_MPS_FALLBACK`.
- **Process discipline.** Workers are executed, never forked; the supervisor never imports torch (tested). One job runs per process. A contaminated worker reports, exits and is never reused; a valid artifact published before the contamination still completes its job, recorded as an incident.
