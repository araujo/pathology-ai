# Report: Multi-GPU Readiness — Engineering Validation (Step 1–3)

**Date:** 2026-11-26
**Baseline:** `main` at `73fd6fc8dca910257705bb7bedc25c29060f647e` (identical to `origin/main`, 0 ahead / 0 behind, clean tree)
**Scope:** readiness assessment only. No production code changed, no WSI downloaded, no cohort extraction or training, nothing committed or pushed. **Phase C2 remains paused** (2/5 pinned) and **Phase D was not started**.
**Outcome:** **NOT READY for multi-GPU execution.** Single-worker behaviour is sound: resume after SIGKILL is bit-identical and independent WSIs parallelise correctly. Running several GPU workers at once breaks five contracts (§4). Each is reproducible on this machine with synthetic fixtures. Every test that needs NVIDIA hardware is **BLOCKED BY HARDWARE**.

> Engineering validation only. Every fixture is synthetic, and no result here has scientific or clinical meaning.

---

## 1. Environment inventory

| Item | Value |
|---|---|
| Host | Apple M4 Pro (arm64), 12 CPU cores, 16-core GPU (Metal 4), 24 GiB unified memory |
| OS | macOS 27.2.1 (build 26B131) |
| Free disk | 52 GiB of 460 GiB (89 % used) |
| Python | 3.12.13 (`.venv`, managed by uv 0.11.17) |
| PyTorch | 2.14.1, built **without CUDA** (`torch.version.cuda = None`) |
| Devices | CPU: yes. MPS: available and built. CUDA: not available, 0 devices. `nvidia-smi`: absent |
| `torch.distributed` | available; Gloo yes, **NCCL no** |
| Other packages | timm 1.0.30, numpy 2.5.4, openslide-python 1.4.6 (bin 4.0.1.2), huggingface-hub 2.2.0, pytest 9.1.1 |
| TF32 defaults (this torch) | `cuda.matmul.allow_tf32=False`, `float32_matmul_precision=highest`, **`cudnn.allow_tf32=True`, `cudnn.conv.fp32_precision=tf32`** |

**Consequence:** no CUDA, multi-GPU or NCCL code path can run here. CUDA behaviour was inferred by reading the code, plus an MPS proxy where the code path is the same (§3, area 3).

## 2. Baseline test results

| Run | Result |
|---|---|
| `pytest` (default environment) | **719 passed, 53 skipped** in 154 s |
| `pytest tests/integration/test_surgen_cohort_manifest.py` with `PATHOLOGY_AI_SURGEN_UPSTREAM` / `_LEGACY` set | 3 passed |
| Full suite with the SurGen roots set | **720 passed, 52 skipped** in 157 s (exactly the recorded baseline) |

### 2.1 Reconciliation with the recorded baseline (720 / 52)

The one-test difference is the opt-in rebuild test `test_manifest_v1_rebuilds_from_the_pinned_sources`. It runs only when both SurGen source-root variables are set, so 719 + 1 = 720 and 53 − 1 = 52. Every SPEC-008 report since C1 records 719/53 in the default environment. **No regression.** Recommendation: record the environment with each test count.

### 2.2 Skipped tests and why (53)

| Group | Count | Reason |
|---|---|---|
| Real-WSI reader conformance and integration (`PATHOLOGY_AI_WSI_FIXTURE_CZI` / `_SVS` unset) | 49 | The opt-in real-image fixtures are not configured |
| In-memory reference reader `UNSUPPORTED` cases | 2 | By design |
| SurGen manifest rebuild | 1 | Source roots unset (§2.1) |
| **CUDA** `test_cuda_inference_matches_cpu_within_tolerance` (`tests/unit/test_torch_encoders.py:296`) | **1** | `CUDA not available: AC-012 unverified` |

There is **one** explicit CUDA test. Two more tests behave differently depending on whether CUDA is present. They pass here only *because* CUDA is absent, so a CUDA host would not exercise the same assertion:

- `test_unavailable_device_fails_before_any_patch_read` (`tests/integration/test_foundation_pipeline.py:231`) skips itself when CUDA is available.
- `test_device_and_precision_selection_fail_closed` (`tests/unit/test_torch_encoders.py:192`) skips its CUDA assertion when CUDA is available.

Neither one has a counterpart for the CUDA-present case (for example, `cuda:N` with N ≥ `device_count()`).

## 3. Test matrix

**Status legend.**
- **PASS:** executed here and behaved as required.
- **FAIL:** executed here (synthetic fixtures), and the behaviour violates a multi-GPU requirement.
- **NOT IMPLEMENTED:** the capability or test does not exist yet. It is specified in §5.
- **BLOCKED BY HARDWARE:** needs NVIDIA GPUs. It was not run, and it is **not** counted as passed.

The probes (P1–P7) are scratch scripts outside the repository. They import the suite's own fixtures (`tests/contract/test_embedding_store.make_header`, `tests/mil_support.cohort`, `tests/embedding_support.tissue_slide`, `_service` / `_experiment`). Where a probe changes timing, it does so by patching the module inside its own process; it never edits a file. §5 restates each probe as a proposed regression test.

### Area 1 — CUDA FP32 precision and TF32

| ID | Test | Status | Evidence |
|---|---|---|---|
| 1.1 | Device and precision selection fail closed (`test_device_and_precision_selection_fail_closed`, `test_unknown_precision_is_rejected`, `test_device_parsing_is_explicit`) | PASS | 5 passed |
| 1.2 | MPS matches CPU within `atol=1e-4` (fixture encoder) | PASS | MPS proxy only |
| 1.3 | CUDA matches CPU within `atol=1e-4` (`test_cuda_inference_matches_cpu_within_tolerance`) | **BLOCKED BY HARDWARE** | Skipped (AC-012 unverified) |
| 1.4 | The TF32 state is set explicitly and recorded with every embedding run | **NOT IMPLEMENTED** | P1: nothing in `plugins/models/torch_runtime.py` sets or records `allow_tf32` or `fp32_precision`. The torch 2.14 default is `cudnn.conv.fp32_precision=tf32`. UNI (ViT-L/16) has one `Conv2d`, `patch_embed.proj`, so on Ampere or newer GPUs a run labelled `fp32` would compute its patch embedding in TF32 |
| 1.5 | Strict FP32 on CUDA: TF32 off, two CUDA runs bit-identical, CUDA vs CPU within tolerance | **BLOCKED BY HARDWARE** (and NOT IMPLEMENTED) | Needs 1.4 first |

### Area 2 — Device identity and embedding compatibility across GPU workers

| ID | Test | Status | Evidence |
|---|---|---|---|
| 2.1 | The device is bound unless a policy relaxes it (`test_device_is_bound_unless_a_policy_explicitly_relaxes_it`, CPU vs MPS) | PASS | 7 passed in the identity/compatibility group |
| 2.2 | Bags embedded on `cuda:0` and `cuda:1` can form one MIL dataset under the default policy | **FAIL** | P2: the raw device string enters `EmbeddingRunIdentity` (`domain/embedding.py:818`). `cuda`, `cuda:0` and `cuda:1` give three different store ids and three different `EXACT` keys. `MILDatasetService.build(policy=EXACT)` refuses with "differs … in device". The only workaround is `EXACT_ANY_DEVICE`, which also accepts CPU/MPS/CUDA mixes that were measured as tolerance-equal only (report 006). That is too permissive to be the multi-GPU answer |
| 2.3 | The identity names the physical hardware: GPU model, compute capability, CUDA/cuDNN/driver versions | **NOT IMPLEMENTED** | Only the device *string* is recorded. With `CUDA_VISIBLE_DEVICES`, two workers that both say `cuda` on different physical GPUs (possibly different models) get the *same* identity and the same store id. That leads straight into area 4 |
| 2.4 | The MIL experiment identity is the same on any worker GPU | **FAIL** | P2: `ExperimentSpec.runtime` binds only the kind (`cuda`), but `TrainingConfig.device` (with its ordinal) is also part of the digest. `cuda`, `cuda:0` and `cuda:1` give three different `pai-milexp-…` identities, so duplicate detection (area 7) is bypassed whenever the same experiment lands on another GPU |
| 2.5 | `cuda:N` with N ≥ `device_count()` fails closed before any patch is read | **BLOCKED BY HARDWARE** | The code path exists (`torch_runtime.py:89`, `mil/torch_models.py:55`) but is unreachable without CUDA |

### Area 3 — MIL deterministic execution on CUDA

| ID | Test | Status | Evidence |
|---|---|---|---|
| 3.1 | CPU: seeded initialization, reproducible training and prediction, fresh processes reproduce checkpoints | PASS | 5 passed (`test_mil_models.py`, `test_mil_training.py`) |
| 3.2 | Generator isolation, CPU | PASS | P3: training alone, interleaved with a second model, and interleaved with unrelated `torch.rand` draws all give identical weights |
| 3.3 | Generator isolation on a non-CPU device (MPS proxy for CUDA) | **FAIL** | P3 on MPS: alone `3212502d…` twice, interleaved `fdf39bc2…`, disturbed `700c9c6a…`. `torch.random.fork_rng(devices=[])` and `get_rng_state()` in `plugins/mil/torch_models.py:153,248` only capture the **CPU** generator. Dropout on an accelerator draws from that device's global generator. CUDA takes exactly the same code path, so results depend on what else ran in the process. In addition, `torch.manual_seed` inside the fork reseeds the device generator globally (a leak) |
| 3.4 | MIL on CUDA under `torch.use_deterministic_algorithms(True)` | **BLOCKED BY HARDWARE** | Expected failure: cuBLAS needs `CUBLAS_WORKSPACE_CONFIG=:4096:8` (or `:16:8`) before the CUDA context starts. Nothing sets or checks it, so the first matmul should raise a `RuntimeError` that surfaces as an untyped error rather than a typed preflight failure |
| 3.5 | Two CUDA trainings on one GPU are bit-identical; across GPU models within a declared tolerance | **BLOCKED BY HARDWARE** | Needs 3.3 and 3.4 fixed first |

### Area 4 — Concurrent writes to the same embedding store

The store documents "exactly one writer per store. There is no lock" (`infrastructure/embedding_store.py:31`). These tests measure what happens when a multi-worker scheduler violates that.

| ID | Test | Status | Evidence |
|---|---|---|---|
| 4.1 | Single-writer store contract (overlap, repeat, unwritten commits, corruption, policies, identity mismatch) | PASS | 18 passed (`tests/contract/test_embedding_store.py`) |
| 4.2 | A write/commit interleave with different bytes in one chunk is detected | PASS (detected) | P4-B: A's commit raises `EmbeddingStoreCorruptError: chunk 1 changed between write and commit`; B's commit wins. The store stays consistent |
| 4.3 | A committed chunk is never rewritten by a second handle | **FAIL** | P4-A: B opened the store, inspected it, then wrote and committed chunk 0 *after* A had committed it, with different bytes. **No error**: B's stale `_committed` cache let it overwrite committed rows and replace A's record. This violates "committed rows are never rewritten" |
| 4.4 | Creation race: two workers create the same store | **FAIL** | P4-C: B passes the "no header" check; A creates the store and commits chunk 0; B then calls `_allocate` (`open_memmap(mode="w+")` truncates the file). Result: `state=corrupt`, "chunk 0: stored rows fail their SHA-256" |
| 4.5 | Uncontrolled race: 2 processes, same store, all chunks, identical rows | **FAIL** | P4-D: in **20/20** trials one worker crashed with an untyped `FileNotFoundError` at `_write_coords` (`embedding_store.py:675`). Both workers use the same fixed temp name `.level0.npy.tmp`, and the second `os.replace` finds it gone. `_atomic_write` has the same fixed-name pattern (`.header.json.tmp`, `.NNNNNNNN.json.tmp`). Final stores were consistent only because the rows were identical |

### Area 5 — Independent processing of multiple WSIs

| ID | Test | Status | Evidence |
|---|---|---|---|
| 5.1 | Fresh processes reproduce the digests (`test_fresh_processes_reproduce_the_digests`, `…_cpu_torch_embeddings`) | PASS | |
| 5.2 | 4 concurrent workers, 4 distinct synthetic WSIs, one shared store root | PASS | P5: 4 distinct stores, all finalized and verified. Store id, content digest and run identity are identical to a sequential run. Wall time 4.6 s sequential, 1.6 s concurrent |
| 5.3 | One worker per GPU over distinct WSIs | **BLOCKED BY HARDWARE** | |
| 5.4 | Deterministic assignment of a slide list to N workers, with aggregated provenance | **NOT IMPLEMENTED** | `pathology-ai-embed` processes one `--file` / `--image-id` per call. There is no worker, shard or scheduler concept in the code |

### Area 6 — Interrupted-worker recovery and embedding-store resume

| ID | Test | Status | Evidence |
|---|---|---|---|
| 6.1 | Resume after reader, encoder, store or finalize failure | PASS | 16 passed (`test_embedding_pipeline.py`, `test_foundation_pipeline.py`, `test_mil_checkpoints.py`) |
| 6.2 | SIGKILL mid-extraction (no Python cleanup), then resume in a new process | PASS | P6, 3 trials, killed after 3, 7 and 11 of 22 chunks: `state=interrupted`, 0 corrupt, no temp leftovers. The resume reads only the missing patches (145/113/81), reports `patches_resumed` 24/56/88, and is **identical** to the clean run (store, content, run identity) |
| 6.3 | Tell an interrupted store (dead worker) from one in progress (live worker) | **NOT IMPLEMENTED** | No owner, lease or lock exists, so a recovering worker cannot know whether the original is still alive. Combined with 4.3, a resume started while the original still runs can overwrite its committed rows |
| 6.4 | Kill on CUDA mid-batch (device context lost, pinned memory), then resume | **BLOCKED BY HARDWARE** | |

### Area 7 — Duplicate MIL experiment execution

| ID | Test | Status | Evidence |
|---|---|---|---|
| 7.1 | A sequential rerun reuses the verified checkpoint (`test_rerun_reuses_…`, P7-a) | PASS | 4 passed; P7-a: `(trained, reused=False)` then `(reused=True)` |
| 7.2 | Two concurrent workers, same experiment, same checkpoint root (CPU, identical results) | **FAIL** | P7-b: **6/6** trials. Both workers trained (duplicate compute; there is no claim on the experiment), and one crashed with an untyped `FileNotFoundError` on the shared `.weights.bin.tmp` (`infrastructure/mil_artifacts.py:57`). The surviving checkpoint verified |
| 7.3 | Racing saves with *different* results (what cross-GPU non-determinism produces) | **FAIL** | P7-c, order A.weights → B.weights → B.descriptor → A.descriptor: **neither writer raised**, the final checkpoint fails `weights.bin fails its SHA-256`, and rerunning the experiment fails with `CheckpointIntegrityError`. The experiment is blocked until someone intervenes by hand. `save()`'s check-then-write (`mil_artifacts.py:197-216`) is not atomic across processes |
| 7.4 | The same experiment on two GPUs is recognised as a duplicate | **FAIL** | Follows from 2.4 (the device ordinal is in the identity) |

### Summary

| Status | Count |
|---|---|
| PASS | 12 |
| FAIL | 9 |
| NOT IMPLEMENTED | 4 |
| BLOCKED BY HARDWARE | 7 |

## 4. Architectural and implementation gaps

| Gap | Severity | Description | Where |
|---|---|---|---|
| **G1** No writer exclusion on embedding stores | High | One-writer-per-store is documented but not enforced. With multiple workers, identity collisions (G3) and resume-while-running (6.3) make that assumption unsafe. Failures 4.3 and 4.4 lose committed data without any error | `infrastructure/embedding_store.py` (`NumpyEmbeddingStoreProvider.open`, `_allocate`, `_committed` cache) |
| **G2** Fixed temporary file names | High | `.<name>.tmp` is shared by every writer, so concurrent writers collide and raise untyped `OSError`s | `embedding_store._atomic_write`, `_write_coords`; `mil_artifacts._atomic_write` |
| **G3** Device identity granularity | High | The raw device string (with its ordinal) is part of embedding identity and the `EXACT` key, yet the physical GPU model and capability are not. The ordinal is operational (like a batch size), the GPU model is scientific, and today it is the other way round. Bags from two GPUs of one node cannot be mixed under `EXACT`; two different GPU models can collide as `cuda` | `domain/embedding.py` (`EmbeddingRunIdentity.device`), `domain/mil.py` (`EmbeddingCompatibility`) |
| **G4** MIL experiment identity binds the device ordinal | Medium | `TrainingConfig.device` is part of `ExperimentSpec`, so the identity varies with the GPU a worker landed on | `domain/mil_training.py` |
| **G5** No experiment claim, and a non-atomic checkpoint save | High | Duplicate trainings run in full, and racing saves can leave a permanently corrupt checkpoint without any writer seeing an error | `application/mil_training.train`, `DirectoryCheckpointStore.save` |
| **G6** Accelerator RNG not isolated in MIL | High (scientific) | The determinism contract holds on CPU only; on CUDA/MPS, dropout depends on other work in the process | `plugins/mil/torch_models.py` |
| **G7** CUDA determinism preflight missing | Medium | `CUBLAS_WORKSPACE_CONFIG` is not set or checked, so the expected failure is untyped and late | `plugins/mil/torch_models.py`; MIL CLI/bootstrap |
| **G8** FP32/TF32 policy neither enforced nor recorded | High (scientific) | `fp32` on CUDA would silently use TF32 in cuDNN convolutions (UNI `patch_embed.proj`), and the embedding manifest would not say so. The backend flags are process-global | `plugins/models/torch_runtime.py`, encoder identity and runtime report |
| **G9** No multi-worker orchestration | Medium | There is no deterministic slide-to-worker assignment, per-GPU launcher or aggregated run provenance. Each worker today is one CLI call per slide | `cli.py`, `application/` |
| **G10** CUDA test coverage and reporting | Medium | One CUDA test, skipped by `skipif`; two tests change meaning on a CUDA host; no marker separates "blocked by hardware" from "passed"; no GPU runner | `tests/`, `pyproject.toml` |

Points that are **not** gaps: resume after a hard kill, independent multi-WSI processing and corruption detection all work as specified.

## 5. Recommended implementation sequence and acceptance criteria

The order removes data-loss risks first, then makes identities correct, then makes numbers trustworthy, and only then adds orchestration. Steps 1–5 can all be developed and verified on this Mac (CPU/MPS). Steps 6 and 8 need NVIDIA hardware.

**Contract impact to decide at architecture review:**
- Steps 3 and 5 change identity digests. A schema or policy version bump is needed so that existing CPU/MPS stores (smoke_e2e, any C2 output) keep their identities.
- Neither step may change patching, the UNI profile, the split or any SPEC-008 protocol value.

### Step 1 — Unique temp names and typed I/O errors (G2)
Change: temp names `.<name>.<pid>.<random>.tmp`, with leftover temps from dead writers cleaned up on open.
Acceptance:
- P4-D and P7-b rerun 20 times with 0 untyped exceptions.
- No `.tmp` left after a clean run.
- The SIGKILL test (6.2) still passes.

### Step 2 — Exclusive writer lock per embedding store (G1, 6.3)
Change: a non-blocking `fcntl.flock` on `<root>/<store_id>.lock`, taken *before* the header check and held for the life of a writable handle. Contention raises a new typed `EmbeddingStoreBusyError`. The kernel releases the lock when the process dies, which also answers 6.3 (if the lock can be taken, the old worker is dead). Read-only `open_existing` takes no lock. Local POSIX filesystems only, as today; NFS stays out of scope and is documented.
Acceptance:
- P4-A, P4-C and P4-D become regression tests. The second writer fails with `EmbeddingStoreBusyError` before touching any file.
- Committed chunks are never modified (hash before and after).
- After SIGKILL of the holder, a new writer acquires the lock and the resume is identical to the clean run.
- All 18 store contract tests still pass.

### Step 3 — Device identity normalization (G3) — needs an ADR
Change:
- The ordinal (`cuda:N`) becomes operational: it is recorded in provenance and the runtime report, but kept out of `EmbeddingRunIdentity` and the `EXACT` key.
- The identity binds the device *kind* plus a hardware descriptor: GPU name, compute capability, and the CUDA, cuDNN and driver versions (CPU/MPS: platform and chip).
- Policy versions are bumped (`exact@2`). `EXACT_ANY_DEVICE` remains the explicit cross-kind relaxation.
Acceptance:
- Synthetic headers with `cuda:0` and `cuda:1` on the same hardware descriptor give the same store id and key.
- Different GPU models, or CPU vs CUDA, give different keys under `exact@2`.
- Existing `exact@1` stores still read and verify unchanged.
- On a 2-GPU host: bags from both GPUs form one dataset under `exact@2` (BLOCKED BY HARDWARE until then).

### Step 4 — Experiment claim and atomic checkpoint publication (G5)
Change:
- `train()` takes an exclusive lock on `<checkpoints>/<experiment>.lock` before `find()` and holds it through `save()`. A second worker gets a typed `ExperimentBusyError`; whether it waits or skips is an operator option.
- `save()` writes weights and descriptor into a private staging directory, verifies it, then publishes it with one directory rename.
Acceptance:
- P7-b: exactly one training runs, and the other worker gets `ExperimentBusyError` or `reused=True`.
- P7-c cannot produce a corrupt checkpoint: either one consistent checkpoint or a typed `ExperimentConflictError`.
- All MIL checkpoint contract tests still pass.

### Step 5 — MIL experiment identity without the ordinal (G4), with Step 3
Change: normalize `TrainingConfig.device` to its kind inside `ExperimentSpec`; the runtime carries the hardware descriptor from Step 3.
Acceptance:
- `cuda:0` and `cuda:1` give one experiment identity; `cpu` and `cuda` differ.
- P2 becomes a regression test.
- Old identities are preserved through a version field.

### Step 6 — MIL determinism on accelerators (G6, G7)
Change:
- Fork and restore the RNG of the model's own device (CUDA by index, MPS) along with the CPU generator, without reseeding devices globally.
- A typed preflight fails before training when CUDA is requested and `CUBLAS_WORKSPACE_CONFIG` is not in `{":4096:8", ":16:8"}`.
- Record the deterministic settings in the checkpoint limitations.
Acceptance:
- P3 on MPS: alone, interleaved and disturbed give identical weights. This is verifiable here.
- On CUDA: the same, plus two runs bit-identical on one GPU, and a missing env var raises the typed error before any batch (BLOCKED BY HARDWARE).

### Step 7 — FP32 / TF32 policy (G8) — needs an ADR
Change:
- For `fp32`, set IEEE FP32 explicitly (`cudnn.conv.fp32_precision="ieee"`, `cuda.matmul.fp32_precision="ieee"`) for the encoder's and the MIL model's work, scoped by a context manager like `_deterministic`.
- Record the effective math mode in the runtime report and, on CUDA, in the identity.
- Any TF32 mode would be a separately named precision, never the default.
Acceptance:
- Unit test (here): the context sets and restores the flags, and the runtime report contains them.
- On CUDA: `fp32` runs report `ieee`; CUDA vs CPU agrees within `atol=1e-4` (1.3); two CUDA runs are bit-identical (BLOCKED BY HARDWARE).
- CPU/MPS identities are unchanged.

### Step 8 — Multi-worker orchestration (G9)
Change:
- Deterministic assignment of an ordered slide list to N workers (for example, a stable hash or round-robin over the manifest order).
- One process per GPU (`CUDA_VISIBLE_DEVICES` per worker, with the ordinal recorded).
- Per-slide outcomes aggregated into one run record.
- Built on Steps 2–3. No change to per-slide semantics.
Acceptance:
- On CPU with N = 1, 2 and 4 workers over synthetic slides: identical store ids and content digests to sequential runs, and every slide exactly once.
- Killing one worker leaves its slides resumable by any other worker.
- On a 2-GPU host: the same, with mixed-GPU bags accepted under `exact@2` (BLOCKED BY HARDWARE).

### Step 9 — Test infrastructure (G10), alongside Step 1
Change:
- Register `cuda` and `multi_gpu` pytest markers whose skips print `BLOCKED BY HARDWARE`.
- Add CUDA-present counterparts to the two CUDA-absent-only tests (`cuda:N` out of range).
- Promote probes P2–P7 into `tests/` as regression tests (the failing ones go in with the fix that makes them pass).
- Define a GPU-runner job.
Acceptance:
- `pytest -m "cuda or multi_gpu"` on this Mac reports every such test as skipped with the hardware reason.
- The suite total stays green.
- Test counts are reported together with their environment (§2.1).

## 6. Not done, by constraint

- No production code changed; no tests added to the repository (the probes are scratch scripts).
- No WSI downloaded; no full-cohort extraction or MIL training (only synthetic fixtures of at most 64 rows per bag).
- C2 untouched and paused; Phase D not started; nothing committed or pushed.

**Awaiting architecture review** before any implementation, in particular the two ADR decisions (Step 3 device identity, Step 7 FP32 policy) and the version-bump strategy for existing stores.
