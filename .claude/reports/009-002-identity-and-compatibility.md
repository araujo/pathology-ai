# Report: SPEC-009 Unit 002 — Identity and Compatibility

**Date:** 2026-11-30
**Authorization:** architecture review of 2026-11-30, "Unit 002 approved for implementation with conditions". The decisions Q-A1 … Q-A10 are recorded in the Unit 002 spec §11.
**Design:** `.claude/specs/009-002-identity-and-compatibility.md`. **Task:** `.claude/prompts/009-002-identity-and-compatibility.md`.
**Baseline:** `bfd6837` (Unit 001, G9-STORAGE approved with conditions). All changes are uncommitted.
**Outcome:** **Implemented and verified on macOS (CPU and MPS host).**
- v2 identities, `exact@2`, execution profiles, version dispatch and append-only provenance are in place.
- Every v1 digest and behaviour is preserved, and both full suites are green.
- All CUDA and multi-GPU checks are **BLOCKED BY HARDWARE**, and every CUDA v2 request fails closed by design.

**G9-IDENTITY: APPROVED WITH CONDITIONS** by the architecture reviewer on 2026-12-01, for the validated CPU/MPS engineering environment and synthetic compatibility tests. Real CUDA and multi-GPU validation remain pending. The conditions are in §13.

> A shared compatibility profile means "observed under one declared configuration". It is **not** evidence of bitwise numerical equivalence between physical devices, and nothing here claims strict FP32 or deterministic CUDA execution. Those belong to Unit 003 and Unit 005.

---

## 1. Environment

| Item | Value |
|---|---|
| Host | Apple M4 Pro, macOS 27.2.1 (26B131), arm64, local APFS, AC power, `caffeinate -dimsu` |
| Software | Python 3.12.13, torch 2.14.1 (no CUDA), numpy 2.5.4 (Accelerate BLAS) |
| Devices | CPU and MPS observed for real. **No NVIDIA hardware and no Linux host**: CUDA observation (driver, cuBLAS, device properties) is implemented but **unverified** |
| Constraints kept | No WSI download, no real extraction or training, no SurGen retraining, synthetic fixtures only. C2 paused, Phase D not started, roadmap preserved, nothing committed |

## 2. Files changed

### New production files

| File | Purpose |
|---|---|
| `domain/execution.py` | `ExecutionProfile`, `NumericsProfile`, `ExecutionPlacement`, `ExecutionProvenance`; completeness; `require_qualified` / `refuse_unenforceable`; domain-separated digests |
| `plugins/models/runtime_profile.py` | `RuntimeProfileObserver`: the only production source of profiles. Under `plugins/models/`, because the dependency rules allow torch only there |
| `infrastructure/provenance_log.py` | Append-only provenance records, verified on read |

### Modified production files

| File | Change |
|---|---|
| `domain/embedding.py` | `EmbeddingRunIdentityV2`, `EmbeddingManifestV2`, `/2` schema constants. The header accepts either identity, and the schema must agree with the identity type |
| `domain/mil.py` | `EXACT_V2`; `EmbeddingCompatibilityV2`; `compatibility_of` (version-checked dispatch); `EmbeddingCompatibility.of` refuses v2 bags |
| `domain/mil_training.py` | `ExperimentSpecV2`, `CheckpointDescriptorV2`; `require_accepts` moved, unchanged, into a shared helper |
| `domain/errors.py` | `ExecutionProfileError` (`EXECUTION_PROFILE_INVALID`), `…IncompleteError` (`…INCOMPLETE`), `…UnqualifiedError` (`…UNQUALIFIED`) |
| `ports/__init__.py` | `RuntimeObserver`, `ProvenanceRecorder`, `EmbeddingBagPayloadV2`; checkpoint port and `finalize` accept both versions. `EmbeddingBagPayload` is unchanged (v1) |
| `infrastructure/embedding_store.py` | Header dispatch by schema; manifest/header version agreement; provenance recorder; `finalize` accepts both versions |
| `infrastructure/mil_artifacts.py` | Checkpoint descriptor dispatch by schema; provenance recorder |
| `plugins/embedding/operations.py` | `identity_version` (default 1); CUDA v2 refused before the encoder is created; profile observed and qualified before the store opens; v2 identity and manifest; provenance on success and on failure |
| `application/mil_training.py` | `experiment(identity_version=…)` with overloads (the v1 return type is unchanged); `train(placement=…)`; profile-vs-observation check; v1/v2 dataset cross-refusal; provenance; v2 inference profile notes |
| `application/mil_dataset.py` | Uses `compatibility_of` |
| `bootstrap.py` | Wires `RuntimeProfileObserver` into the MIL services |
| `cli.py` | Handles the experiment union in its summary; the v1 output is unchanged |

### Tests

**New**
- `tests/unit/test_execution_profile.py`: 60 tests.
- `tests/contract/test_identity_v2.py`: 26 tests.
- `tests/integration/test_identity_v2_pipeline.py`: 11 tests.
- `tests/integration/test_mil_identity_v2.py`: 7 tests.
- `tests/integration/test_identity_v2_hardware.py`: 3 tests, marked `cuda` / `multi_gpu`.
- Support: `tests/execution_support.py` (synthetic profiles, `FakeObserver`, v2 bag writer), `tests/identity_goldens.py`, and the pinned fixture `tests/fixtures/spec009/goldens-v2.json`.

**Extended:** `tests/integration/test_storage_format_preservation.py`, by two appended tests. **No existing test line was removed or changed.**

### Documents

- Unit 002 spec: status, §5.1 final schema, §5.3, §8 provenance, §11 decisions.
- TASK-009-002: status and §9.
- ADR-009A D9, ADR-009B D8b, ADR-009C D7.
- SPEC-009: status and gate table.

### Unchanged

- SPEC-008 and every file listed in `c2-binding.json`.
- Every pipeline YAML. No shipped pipeline declares `identity_version`, so production pipelines remain v1.
- `.claude/architecture/project-roadmap.md`.

## 3. Final execution-profile schema (`pathology-ai.execution-profile/1`)

| Field | CPU | MPS | CUDA | Observed from |
|---|---|---|---|---|
| `source` | ✔ | ✔ | ✔ | `runtime-observed`, or `synthetic-test` (test observers only) |
| `device_kind` | ✔ | ✔ | ✔ | the requested device |
| `isa` | ✔ | ✔ | ✔ | `platform.machine()` |
| `isa_features` | ✔ | ✔ | ✔ | numpy SIMD baseline and dispatch; `torch.backends.cpu.get_cpu_capability()` |
| `os_family` | ✔ | ✔ | ✔ | `platform.system()` |
| `os_version` | — | ✔ full version + build (Q-A5) | — | `sysctl kern.osproductversion`, `kern.osversion` |
| `accelerator_model` | CPU brand | Apple chip | exact GPU string (Q-A10) | `sysctl` / `/proc/cpuinfo`; device properties `.name` |
| `compute_capability` | — | — | ✔ | device properties `major.minor` |
| `frameworks` | ✔ incl. numpy (Q-A8) | ✔ | ✔ | `importlib.metadata` |
| `blas` | ✔ numpy + torch | — | — | numpy build configuration; torch `BLAS_INFO` |
| `thread_config` | ✔ (Q-A4) | — | — | configured settings: torch intra/inter-op threads; `MKL/OMP/OPENBLAS/VECLIB` variables (not measured parallelism) |
| `cuda_runtime` | — | — | ✔ | `torch.version.cuda` |
| `cudnn` | — | — | ✔ | `torch.backends.cudnn.version()` |
| `cublas` | — | — | ✔ as loaded (Q-A7) | `cublasGetProperty` on the single loaded `libcublas` (Linux) |
| `nvidia_driver` | — | — | ✔ (Q-A6, Q9) | `/proc/driver/nvidia/version` and `nvidia-smi`, which must agree |
| `numerics` | ✔ | ✔ | ✔ | read back only: policy `unenforced`, status `observed` |

**Rules**
- A field that does not apply is `null` or `()`; one that applies must be present. Anything else is `ExecutionProfileError`.
- `"unknown"` anywhere makes the profile incomplete, and it is refused (`EXECUTION_PROFILE_INCOMPLETE`).

**Observed vs enforced**
- `NumericsProfile.status = observed` means the values were read, and no guarantee is made.
- Only Unit 003 may produce `enforced` / `strict-fp32@1`. A static test checks that no other production code mentions them.

**Real observations on this host**
- CPU (torch): complete, `pai-execprof-188b78e7…` (BLAS `accelerate`, threads 8/12, NEON features).
- CPU (numpy only): complete, `pai-execprof-c249e670…`.
- MPS: complete, `pai-execprof-bf55cf63…` (`os_version = "27.2.1 (26B131)"`).

## 4. Canonical identity examples (pinned in `goldens-v2.json`)

The synthetic CUDA profile used in tests, in canonical form, abbreviated:

```json
{"accelerator_model":"NVIDIA A100-SXM4-80GB","blas":[],"compute_capability":"8.0","cublas":"12.4.5",
 "cuda_runtime":"12.4","cudnn":"90100","device_kind":"cuda","frameworks":[["numpy","2.5.4"],["torch","2.14.1"]],
 "isa":"x86_64","isa_features":[...],"numerics":{"policy":"unenforced","settings":[...],"status":"observed"},
 "nvidia_driver":"550.54.15","os_family":"linux","os_version":null,
 "schema_version":"pathology-ai.execution-profile/1","source":"synthetic-test","thread_config":[]}
```

| Identity | Value | How it is derived |
|---|---|---|
| CUDA / CPU / MPS profile refs | `pai-execprof-c61fbf84…` / `6e670b47…` / `ed1aa1f7…` | `digest({"domain": "pathology-ai.execution-profile/1", "profile": …})` |
| v2 pipeline store (169 patches) | `pai-emb-299b5b5f0d6aa1f1e6b64a06ab10c139` | `digest({"domain": "pathology-ai.embedding-run-identity/2", "identity": …})` |
| The same slide under v1 | `pai-emb-3987f7e472373cd25bbedff98a60c04f` | unchanged v1 digest |
| Content digest, v1 and v2 | `214965a9e5d8e0af…` (identical) | v2 changes the identity only, never the embedding bytes |
| v2 synthetic bag / `exact@2` key | `pai-emb-f857fdad…` / `pai-embkey-3eb7396c…` | key: `digest({"domain": "pathology-ai.embedding-compatibility/2", …})` |
| v2 experiment | `pai-milexp-498d9a2f423158a6b1f37d39771872ce` | domain `pathology-ai.mil-experiment-identity/2`; prefix kept (Q-A1) |
| v2 checkpoint id | `pai-milckpt-28a12629333914b60cc028b23fa124dd` | domain `pathology-ai.mil-checkpoint-identity/2` |

## 5. Version-dispatch behaviour

| Reader | `/1` | `/2` | Unknown | Cross-presented |
|---|---|---|---|---|
| Store header (`header_from_body`) | v1 parser, unchanged | v2 parser (profile decoded and validated) | `EmbeddingStoreIncompatibleError` | v2 body labelled `/1`, or v1 body labelled `/2`: `EmbeddingStoreCorruptError` |
| Embedding manifest (finalized verification) | must be `/1` for a `/1` store | must be `/2` for a `/2` store | — | mismatch: `EmbeddingStoreCorruptError` |
| Checkpoint descriptor | `CheckpointDescriptor` | `CheckpointDescriptorV2` | `CheckpointIncompatibleError` | the digest and type round-trip fail |
| Compatibility | `exact@1`, `exact-any-device@1` accept v1 only | `exact@2` accepts v2 only | unknown policy refused (as before) | `EmbeddingCompatibilityError ("… bags only")` |
| MIL experiment | identity version 1 needs a v1-policy dataset | identity version 2 needs an `exact@2` dataset | `identity_version` ∉ {1, 2} refused | `EmbeddingCompatibilityError ("… never mixed")` |

**Mixing and migration.** v1 and v2 never mix in one dataset, under any policy (tested). Nothing migrates or rewrites an artifact.

## 6. Operational provenance design

- **What it is.** `ExecutionPlacement` holds the requested device and ordinal, physical UUID, PCI bus, `CUDA_VISIBLE_DEVICES`, hostname, worker id, pid and driver. It is not a field of any identity, key, manifest, dataset or checkpoint.
- **Where it is persisted.** One `ExecutionProvenance` document per execution, at `<root>/.provenance/<artifact identity>/<UTC>.<pid>.<token>.json`:
  - published with `link`, never replaced;
  - verified on read (digest, and filed under the identity it names);
  - never written inside an artifact directory.
- **What a record holds.** The artifact identity, the run identity or checkpoint id, the profile ref, the placement, the outcome (`created` / `resumed` / `reused` / `trained` / `failed`), the error code and timestamps.
- **Failures.** They are recorded whenever the artifact identity is known. Recording never masks the original error.
- **Evidence.**
  - Three executions of one store (a failed run, a resume, a reuse) keep three records with their own workers.
  - Two MIL workers (`trained`, `failed: EXPERIMENT_BUSY`, `reused`) keep three records.
  - Thirty records for one identity are all retained.
- **No leakage (T14).** Different hostnames, workers and pids give byte-identical `header.json` and `manifest.json`, the same store ids, bag information and embedding identity, and no placement string in any digested file. Equivalent CUDA ordinals give the same run identity, `exact@2` key, experiment identity and claim lock path.

## 7. Acceptance criteria and test evidence

| ID | Requirement | Result | Evidence |
|---|---|---|---|
| T1 | Equivalent GPUs with different ordinals | **PASS** (synthetic) | Same profile, store id, key, experiment identity and claim lock; placements differ |
| T2 | Different GPU models (H100 vs A100, A100-SXM vs A100-PCIE) | **PASS** | Different identities and keys; the dataset build names `accelerator_model` |
| T3 | Compute capability, driver, CUDA runtime, cuDNN, cuBLAS, torch, numpy | **PASS** | Each field alone changes the digest and is named |
| T4 | CPU vs MPS vs CUDA | **PASS** | Three distinct identities and keys; datasets refused, naming `device kind` |
| T5 | Stable canonical serialization | **PASS** | Pinned canonical JSON and digests; decode round-trip; fresh-process equality; unsorted input refused |
| T6 | Missing or unknown fields | **PASS** | Every applicable field and pair as `unknown` gives `INCOMPLETE`; inapplicable or missing fields refused; two incomplete profiles never qualify |
| T7 | CUDA v2 refused before Unit 003 | **PASS** | Embedding: refused before encoder creation, observation, store or patch read (`cuda`, `cuda:0`, `cuda:1`). MIL: refused before observation, claim or training. Even an `enforced` CUDA profile is refused. Static no-enforcement check |
| T8 | Legacy v1 verification | **PASS** | v1 goldens reproduced; every existing test unchanged and green; smoke artifacts verified read-only |
| T9 | Mixed v1/v2 datasets | **PASS** | Refused under `exact@1`, `exact-any-device@1` and `exact@2` |
| T10 | MIL duplicate detection across equivalent workers | **PASS** (CPU stand-in) | One identity; the second worker gets `ExperimentBusyError`, then `reused`; one checkpoint. Real multi-GPU training: **BLOCKED BY HARDWARE** |
| T11 | Golden preservation | **PASS** | v1 goldens (captured at `73fd6fc`) and v2 goldens reproduced |
| T12 | Version dispatch | **PASS** | §5 |
| T13 | Profile vs placement | **PASS** | A different observed profile is refused before the claim (nothing written); a placement of the wrong kind is refused |
| T14 | Provenance never digested; multiple records | **PASS** | §6 |
| T15 | Default unchanged | **PASS** | Without `identity_version` the run is v1, equal to the golden, and writes no provenance |
| T16 | Real CUDA / multi-GPU | **BLOCKED BY HARDWARE** | 3 tests skipped with `BLOCKED BY HARDWARE: needs … (0 available)` |
| — | Real CPU observer, end to end | **PASS** | Runtime-observed complete CPU profile; content equal to v1; engineering-only limitation |

### Validation runs

| Check | Result |
|---|---|
| `ruff check`, `ruff format --check` | Pass (248 files) |
| `mypy` (strict, 173 files) | Pass |
| Unit 002 tests | 104 passed, 3 BLOCKED BY HARDWARE; plus 2 new format-preservation tests |
| Full suite, default environment | **879 passed, 57 skipped**, 0 failed. Baseline at `bfd6837`: 773 / 54. +106 new tests; +3 hardware skips |
| Full suite, SurGen roots | **880 passed, 56 skipped**, 0 failed (baseline 774 / 53) |
| Unit 001 regression: `stress` at 100 trials and `hardkill` | **13 passed** (13 min 29 s) |
| Golden digests | v1 and v2 reproduced (`test_storage_format_preservation.py`) |
| Smoke E2E, read-only | Pass. The tree and all 200 file hashes are identical to the Unit 001 baseline listing |
| C2 binding regenerated | `14fd2818…3039`, identical; every bound file unchanged |
| BLOCKED BY HARDWARE in the suite | 4: the existing CUDA test and 3 T16 tests |

## 8. Before/after golden digests

| Set | Before | After |
|---|---|---|
| v1 (`goldens-v1.json`, captured at `73fd6fc`) | contract store `pai-emb-3971566e…`, pipeline store `pai-emb-3987f7e4…`, experiment `pai-milexp-b2273ef3…`, checkpoint `pai-milckpt-882092c8…`, SPEC-008 documents byte-identical to their pins | **identical** |
| v2 (`goldens-v2.json`, new with Unit 002) | — | §4. Captured twice, identical; reproduced in the suite |

## 9. Remaining runtime observation limitations

1. **CUDA observation has not run anywhere.** Device properties, the driver (`/proc` and `nvidia-smi` agreement) and cuBLAS (`cublasGetProperty` through `/proc/self/maps`) are implemented but unverified (Unit 005).
2. **cuBLAS needs Linux.** On a host where the loaded library cannot be located, or where more than one `libcublas` is loaded, the result is `unknown` and the profile is refused (Q-A7). Observing cuBLAS runs one tiny matmul on the selected device. It changes no setting, but it is GPU work.
3. **The driver needs both sources to agree.** If only one source exists it is used; if they disagree the result is `unknown`. A host without either refuses CUDA profiles.
4. **The CPU thread configuration is configuration, not measured BLAS parallelism** (condition I-3). It is never presented as the effective per-call parallelism inside BLAS. numpy BLAS threads are represented by the controlling variables only; `threadpoolctl` was not added (no new dependency).
5. **CPU model on Linux ARM.** `/proc/cpuinfo` may lack a `model name`, giving `unknown`, so the profile is refused. This is conservative and may need a source per platform.
6. **Profiles are observed once per run.** A change to flags or the environment mid-run is not detected in Unit 002; Unit 003's batch-boundary re-verification covers numerics.
7. **v2 through the CLI.** It is not exposed. v2 is reachable only through an in-memory pipeline definition or the service API, by design until G9-NUMERICS (Q-A3).

## 10. Unit 003 integration requirements

1. **Produce `enforced`.**
   - `NumericsProfile(policy="strict-fp32@1", status="enforced")` is produced only inside the ADR-009B numerical context, with values read back.
   - It must cover the exact key sets in `TORCH_NUMERICS` and `CUDA_NUMERICS`; changing those sets requires a new profile version.
   - The observer must report the context-applied values. It must not re-derive them.
2. **Relax the CUDA refusal in exactly two places.**
   - `refuse_unenforceable` and the CUDA branch of `require_qualified`.
   - Only when enforcement is active **and** `CUBLAS_WORKSPACE_CONFIG` satisfies ADR-009B D7.
   - Keep `cuda-numerics-unverified` until G9-GPU-VALIDATION.
3. **Do not reuse v2 identities silently.** Enforcing numerics changes `numerics.status`, and therefore every v2 identity. CPU and MPS v2 artifacts produced now (observed) must not be treated as equivalent to enforced ones; the digests already guarantee that.
4. **Extend the static check.** Unit 003 becomes the only production module allowed to mention `ENFORCED` / `STRICT_FP32`.
5. **Defaults.** Switching the default to v2 is a separate decision after G9-NUMERICS (Q-A3).

## 11. Deviations from the plan

| Plan | Deviation | Reason |
|---|---|---|
| Observer in `plugins/runtime_profile.py` | `plugins/models/runtime_profile.py` | The architecture rules allow torch only in `plugins/models/` and `plugins/mil/` |
| v2 selectable through configuration overrides | In-memory pipeline definition or service API only | The runner accepts overrides only for declared keys, and the shipped pipelines (two of them C2-bound) are not edited. Consistent with Q-A3 |
| `EmbeddingBagPayload` widened | A separate `EmbeddingBagPayloadV2` | v1 consumers never receive a v2 manifest unknowingly, and existing tests stay unchanged |
| v2 manifest digest domain-separated | Document digest kept (`digest(body)`); the schema field separates it | The store and bag source compare the manifest digest with `digest(body)`. Identities (run, key, experiment, checkpoint) are domain-separated, as Q-A1 requires |

## 12. Recommended G9-IDENTITY decision

**APPROVE WITH CONDITIONS,** for v2 identities and compatibility on the validated macOS / CPU / MPS environment.

Basis:
- T1–T15 pass; v1 is preserved byte for byte;
- every CUDA path fails closed;
- provenance is persisted without leaking into identities.

Proposed conditions:
1. **CUDA:** the observer (driver, cuBLAS, device properties) is validated on NVIDIA hardware in Unit 005; until then, T16 stays BLOCKED BY HARDWARE.
2. **CPU and MPS v2:** artifacts stay engineering-only (Q-A9), and the default stays v1 until G9-NUMERICS (Q-A3).
3. **Unit 003:** must meet §10 before any CUDA v2 execution.

Units 003–005 stay unauthorized. Multi-GPU execution stays **NO-GO**. C2 stays paused, Phase D unstarted, and nothing is committed.

## 13. Gate decision: G9-IDENTITY (architecture review, 2026-12-01)

**APPROVED WITH CONDITIONS.** Unit 002 is accepted for the validated CPU/MPS engineering environment and synthetic compatibility tests. Real CUDA and multi-GPU validation remain pending. G9-STORAGE remains approved under its recorded conditions.

| # | Condition |
|---|---|
| I-1 | Validate the CUDA runtime observer on real NVIDIA hardware in Unit 005 |
| I-2 | Linux-only cuBLAS observation is accepted for the initial target environment |
| I-3 | The CPU thread configuration must not be presented as measured BLAS parallelism |
| I-4 | `identity_version = 1` stays the default until explicitly authorized otherwise |
| I-5 | CPU and MPS v2 artifacts stay engineering-only until G9-NUMERICS is approved |
| I-6 | CUDA v2 execution stays prohibited until the numerical enforcement contract is implemented and the relevant hardware validation is authorized |
| I-7 | Observed numerical profiles must never be treated as enforced profiles |
| I-8 | Equivalent execution profiles do not establish bitwise numerical equivalence |
| I-9 | Declarative v2 configuration must be supported and validated before Unit 004 orchestration |
| I-10 | All v1 artifacts, identities and compatibility policies are preserved |
| I-11 | Version-domain separation is described accurately: separate hash domains make an accidental v1/v2 match require a SHA-256 collision. It is not claimed to be mathematically impossible |

**Wording correction (I-11).**
- Earlier text said that v1 and v2 digests "can never" collide. It now says what domain separation actually provides: an accidental match would need a SHA-256 collision.
- Corrected in ADR-009A D9, the Unit 002 spec, and the docstrings of `domain/embedding.py`, `domain/execution.py` and `tests/execution_support.py`. These are wording changes only.

**Test-count reconciliation.** The default suite grew from 773 to 879 passing tests, that is by 106:
- 104 Unit 002 tests: 60 in `test_execution_profile.py`, 26 in `test_identity_v2.py`, 11 in `test_identity_v2_pipeline.py`, 7 in `test_mil_identity_v2.py`;
- 2 tests appended to the existing `test_storage_format_preservation.py`: `test_v2_goldens_reproduce` (T11) and `test_v1_and_v2_identities_never_coincide` (version-domain separation on the pinned goldens).

The skips grew from 54 to 57: the 3 T16 tests in `test_identity_v2_hardware.py`, reported as BLOCKED BY HARDWARE.
