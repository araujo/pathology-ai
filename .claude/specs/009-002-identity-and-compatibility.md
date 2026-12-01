# SPEC-009 Unit 002 — Identity and Compatibility

**Status:** Implemented and accepted. **G9-IDENTITY: APPROVED WITH CONDITIONS** (2026-12-01; conditions I-1 … I-11 in SPEC-009 §12), for the CPU/MPS engineering environment and synthetic compatibility tests. The review decisions are in §11; the final schema is in §5.1, and the report is `.claude/reports/009-002-identity-and-compatibility.md`.
**Parent:** SPEC-009 §10, Unit 002 (gaps G3, G4)
**Decisions it implements:** ADR-009A (device identity; D8: Q9, Q10, Q11), ADR-009C (versioning and preservation)
**Depends on:** Unit 001, accepted at G9-STORAGE (commit `bfd6837`). Its locks, claims and staged publication are reused unchanged
**Feeds:** Unit 003, which populates and enforces the numerics fields defined in §5.4
**Task:** `.claude/prompts/009-002-identity-and-compatibility.md` (TASK-009-002)

## 1. Problem (from the readiness report and the code)

| Ref | Today (v1) | Consequence |
|---|---|---|
| G3 | `EmbeddingRunIdentity.device` holds the raw string (`cpu`, `mps`, `cuda`, `cuda:N`). It enters the store id and the `exact@1` key | `cuda:0` and `cuda:1` bags cannot be mixed. Two `cuda` workers on different physical GPUs, possibly different models, collide on one identity. The GPU model is not recorded at all |
| G4 | `ExperimentSpec` digests `TrainingConfig.device`, ordinal included, plus `runtime = (device kind, torch version)` | The same experiment gets a different identity on each GPU, so the Unit 001 claim cannot detect duplicates across GPUs |
| — | Every identity is `digest(to_canonical(dataclass))`, over **all** field names and values | Adding or renaming a field changes every v1 digest. v2 needs **new types**, not edited v1 types |
| — | `EmbeddingManifest.device` holds the raw string. MIL dataset records bind `embedding_manifest_digest`, and the dataset digest enters the experiment identity | Any ordinal in a digested document propagates into experiment identities. Provenance must stay out of **every** digested document |

## 2. Principles (binding for this unit)

1. **v1 is frozen.**
   - The v1 dataclasses, digests, parsers, error messages and `exact@1` / `exact-any-device@1` semantics are not edited.
   - The Unit 001 goldens (`tests/fixtures/spec009/goldens-v1.json`) must still reproduce.
2. **v2 is explicit.**
   - New types and new schema identifiers.
   - A v2 artifact is produced only when a run explicitly requests identity version 2.
   - **The default stays v1** until a separate decision (Q-A3).
3. **There are three tiers** (ADR-009A D1):
   - the scientific identity (what was computed);
   - the computational compatibility profile (whether results may be deduplicated or mixed);
   - operational provenance (where it ran), which is never digested into anything that feeds an identity.
4. **Fail closed.**
   - An incomplete profile, an unknown schema, a v1/v2 mix, or a CUDA profile whose numerical policy is not enforced raises a typed error.
   - No v2 artifact is created in any of those cases.
5. **Observed, not configured.** Every profile value comes from the runtime that actually executes the numerics, never from configuration.

## 3. Identity versioning

### 3.1 Schema identifiers

| Artifact | v1 (unchanged) | v2 (new) | Change |
|---|---|---|---|
| Embedding store header and run identity | `pathology-ai.embedding-store/1` | `pathology-ai.embedding-store/2` | `device` → `device_kind` + `execution_profile` |
| Embedding manifest | `pathology-ai.embedding-manifest/1` | `pathology-ai.embedding-manifest/2` | `device` → `device_kind` + `execution_profile` |
| Chunk record, content digest | `embedding-chunk/1`, `embedding-content/1` | unchanged | — |
| MIL experiment identity | `ExperimentSpec` (no schema field) | `ExperimentSpecV2`, `schema_version = pathology-ai.mil-experiment/2` | Device kind only; `execution_profile` replaces `runtime` |
| MIL checkpoint descriptor | `pathology-ai.mil-checkpoint/1` | `pathology-ai.mil-checkpoint/2` | `experiment: ExperimentSpecV2` |
| MIL dataset, split, prediction | `mil-dataset/1`, `mil-split/1`, `slide-prediction/1` | **unchanged** (Q-A2) | A dataset declares `compatibility_policy = exact@2`, which fixes the bag version |
| Execution profile | — | `pathology-ai.execution-profile/1` | New (§5) |
| Compatibility policy | `exact@1`, `exact-any-device@1` | `exact@2` | New (§6) |

### 3.2 Types

v2 types are **separate frozen dataclasses**:
- `EmbeddingRunIdentityV2`, `EmbeddingManifestV2`, `ExperimentSpecV2`, `CheckpointDescriptorV2`, `ExecutionProfile`, `NumericsProfile`, `ExecutionPlacement`.
- Each carries its `schema_version` as a field, and v2 digests are domain-separated (§11, Q-A1). Domain separation means two digests are computed over structurally different inputs, so equal digests would require a SHA-256 collision. It does not make a collision mathematically impossible.
- `EmbeddingStoreHeader` keeps its class. Its `identity` field becomes `EmbeddingRunIdentity | EmbeddingRunIdentityV2`, with `schema_version` deciding which; the store schema and the identity type must agree, or `InvalidManifestError` is raised.
- `to_canonical` of a v1 header is byte-identical to today's, which the goldens test.

**Identifier formats**
- Store ids keep the form `pai-emb-<32 hex>`, and experiment identities keep `pai-milexp-<32 hex>` (Q-A1).
- Unit 001 claim, lock and staging paths therefore work unchanged.
- The schema field inside the digest makes v1 and v2 ids disjoint, and readers dispatch on the header, never on the id.

### 3.3 Version dispatch and backward-compatible deserialization

| Reader | Dispatch rule |
|---|---|
| `header_from_body` (store) | Reads `body["schema_version"]`: `/1` uses the existing v1 parser, unchanged; `/2` uses the new v2 parser; anything else raises `EmbeddingStoreIncompatibleError("unsupported store schema …")`. The v1 parser never accepts a v2 body, and the reverse also holds. The digest round-trip check stays for both |
| Embedding manifest | Same rule on `schema_version`. A store's manifest must have the same major version as its header (`/1` with `/1`, `/2` with `/2`), or `EmbeddingStoreCorruptError` is raised |
| `DirectoryCheckpointStore._descriptor` | Peeks at `body["schema_version"]` before `decode`: `mil-checkpoint/1` decodes `CheckpointDescriptor`, `/2` decodes `CheckpointDescriptorV2`, anything else raises `CheckpointIncompatibleError` |
| `NumpyBagSource.describe` | Returns `EmbeddingBagInfo` with `run: EmbeddingRunIdentity \| EmbeddingRunIdentityV2` and a `store_schema` field |
| `decode()` (generic) | Unchanged. Dispatch happens *before* it, so it never sees an ambiguous union |

**Writers**
- v1 writers are unchanged.
- A v2 writer is selected only by an explicit `identity_version: 2` in the embedding operation configuration or the MIL experiment configuration. Missing or `1` means v1.

**No migration.** No code path converts, re-hashes or rewrites an artifact between versions (ADR-009C D3).

## 4. Scientific identity (unchanged in content)

v2 identities keep **every** v1 scientific and training field:
- **Embedding:** image, source integrity, scene, plan, patch manifest, records, encoder identity (with its runtime package versions and batch size), input contract, transforms, precision.
- **MIL:** name, task, model, the full `TrainingConfig` (seed, epochs, batch, optimizer, early stopping, bag policies, clipping, class weighting), dataset reference and digest, split digest, compatibility policy and key, loss.

The only change is the device:
- **Embedding:** `device: str` becomes `device_kind: DeviceKind`, plus `execution_profile: ExecutionProfile`.
- **MIL:** in `ExperimentSpecV2`, `training.device` must be a bare kind (`cpu`, `mps`, `cuda`); `cuda:1` is refused with a typed error. The worker's actual device is passed separately as the *placement* (§7). `runtime` is replaced by `execution_profile`, which contains the device kind and the framework versions that `runtime` held.

## 5. Computational compatibility profile (`pathology-ai.execution-profile/1`)

### 5.1 Schema (as implemented, `domain/execution.py`)

```text
ExecutionProfile                          (`pathology-ai.execution-profile/1`)
  source              "runtime-observed" | "synthetic-test" (test observers only; digested,
                      so a synthetic profile never equals a runtime one)
  device_kind         "cpu" | "mps" | "cuda"
  isa                 platform.machine()                                   all kinds
  isa_features        sorted pairs: numpy.simd_baseline, numpy.simd_dispatch,
                      torch.cpu_capability (when torch executes numerics)  all kinds
  os_family           platform.system().lower()                            all kinds
  os_version          MPS: "<macOS product version> (<build>)", e.g. "27.2.1 (26B131)" (Q-A5)
  accelerator_model   CPU brand string | Apple chip | exact GPU model string (Q-A10)
  compute_capability  CUDA "major.minor"
  frameworks          sorted (package, version) of the numerics packages; numpy always (Q-A8)
  blas                CPU: sorted (framework, BLAS backend): numpy build config, torch BLAS_INFO
  thread_config       CPU: sorted configured thread settings: env MKL/OMP/OPENBLAS/VECLIB thread
                      variables and torch intra/inter-op thread counts (Q-A4); configuration,
                      not measured BLAS parallelism
  cuda_runtime        CUDA: torch.version.cuda
  cudnn               CUDA: torch.backends.cudnn.version() (the loaded library)
  cublas              CUDA: cublasGetProperty of the single libcublas this process loaded (Q-A7)
  nvidia_driver       CUDA: /proc/driver/nvidia/version and nvidia-smi; they must agree (Q-A6)
  numerics            NumericsProfile (§5.4)
```

**Fields**
- Fields that do not apply to a device kind must be `null`, or `()` for pairs. Fields that apply must be present.
- `"unknown"`, in any field, any pair or any numerics setting, makes the profile incomplete.

**Digests**
- `digest = sha256(canonical({"domain": "pathology-ai.execution-profile/1", "profile": …}))`.
- `ref = "pai-execprof-" + digest[:32]`.

### 5.2 CUDA fields (as required by the review)

| Field | Source | Tier |
|---|---|---|
| `device_kind = cuda` | parse of the requested device | compatibility |
| `accelerator_model` (exact GPU model) | device properties `.name` of the **selected** device | compatibility (Q10) |
| `compute_capability` | device properties `.major` / `.minor` | compatibility (Q10) |
| PyTorch version | `framework` | compatibility |
| CUDA runtime version | `torch.version.cuda` | compatibility |
| cuDNN version | `torch.backends.cudnn.version()` | compatibility |
| cuBLAS version | `importlib.metadata` of `nvidia-cublas-cu*`, else `torch-bundled` | compatibility (conservative; Q-A7) |
| NVIDIA driver version | `/proc/driver/nvidia/version` on Linux; NVML `nvmlSystemGetDriverVersion` through `ctypes` as a fallback; otherwise `unknown` | compatibility **and** recorded in provenance (Q9). Equal strings are required; relaxing that needs measured evidence and approval |
| Numerical execution policy | `numerics` (§5.4) | compatibility |

### 5.3 CPU and MPS profiles: Q11 resolution, amended by the review (Q-A4, Q-A5, Q-A8)

The review asked for the minimum *conservative* profile. Conservative means that two runs are declared compatible only when nothing known to change floating-point results differs.

| Field | CPU | MPS | Why it is bound |
|---|---|---|---|
| `device_kind` | `cpu` | `mps` | Different kernels |
| `isa` | yes | yes | SIMD paths differ (NEON vs AVX2/AVX-512) |
| `accelerator_model` | CPU brand string | Apple chip name | Different vector units and GPU generations |
| `os_family` | yes | yes | Different system math libraries |
| `os_version` | null | **complete macOS version and build** (Q-A5) | MPS kernels ship with the OS |
| `framework` | yes | yes | Kernel implementations |
| `blas` | **yes** (numpy and torch backends) | `()` | Accelerate, MKL and OpenBLAS reduce differently |
| `thread_config` | **yes** (configured thread settings, Q-A4) | `()` | Parallel reduction order. The MIL docstring states bit-identity only for equal thread counts (Q-A4) |
| `numerics` | yes | yes | §5.4 |

**Provenance only, not compatibility:**
- the Python version, and the Linux kernel version;
- the hostname, total memory, and core count beyond the thread configuration.

**Always compatibility:** `numpy` is part of every profile (Q-A8).

### 5.4 Numerics fields (defined here; populated and enforced by Unit 003)

```text
NumericsProfile
  policy                     "strict-fp32@1" (ADR-009B)  |  "unenforced"
  status                     "enforced" (Unit 003 context active; flags read back and equal to policy)
                             | "observed" (values read, no policy applied)
  fp32_precision_global      torch.backends.fp32_precision
  matmul_fp32_precision      torch.backends.cuda.matmul.fp32_precision        (CUDA; else null)
  cudnn_conv_fp32_precision  torch.backends.cudnn.conv.fp32_precision         (CUDA; else null)
  cudnn_rnn_fp32_precision   torch.backends.cudnn.rnn.fp32_precision          (CUDA; else null)
  float32_matmul_precision   torch.get_float32_matmul_precision()
  cudnn_benchmark            "true" | "false"                                  (CUDA; else null)
  cudnn_deterministic        "true" | "false"                                  (CUDA; else null)
  deterministic_algorithms   "true" | "false"
  cublas_workspace_config    CUBLAS_WORKSPACE_CONFIG as observed               (CUDA; else null)
```

For a numpy-only encoder, every torch field is null and `policy` is `"unenforced"`.

**In Unit 002:**
- `status` is always `"observed"` and `policy` always `"unenforced"`, with the values read back as they are.
- Unit 002 **never** writes `"enforced"` or `"strict-fp32@1"`, and makes no strict-FP32 or deterministic-CUDA claim.
- Unit 003 is the only code allowed to produce `status = "enforced"`, from inside the ADR-009B numerical context.

### 5.5 Completeness and qualification

| Rule | Behaviour |
|---|---|
| C1 | A profile with **any** applicable field equal to `"unknown"` is *incomplete*. v2 writers refuse it with `ExecutionProfileIncompleteError` (code `EXECUTION_PROFILE_INCOMPLETE`), naming the fields. No v2 artifact is created, and `unknown` is **never** treated as equal to `unknown` |
| C2 | A **CUDA** profile qualifies for a v2 artifact only with `numerics.status == "enforced"` and `numerics.policy == "strict-fp32@1"`. Otherwise `ExecutionProfileUnqualifiedError` (code `EXECUTION_PROFILE_UNQUALIFIED`) is raised: "the CUDA numerical policy is not enforced (SPEC-009 Unit 003)". In Unit 002 every CUDA v2 request therefore fails closed |
| C3 | CPU and MPS v2 artifacts are allowed with `status = "observed"`, for tests and engineering validation. They carry the limitation `numerics-unenforced (SPEC-009 Unit 003 pending)`. Because `numerics` is part of the digest, later enforced runs get different identities and never mix with these (Q-A9) |
| C4 | Results produced on CUDA keep ADR-009B D9's `cuda-numerics-unverified` limitation until G9-GPU-VALIDATION |

## 6. `exact@2`

`EmbeddingCompatibilityV2.of(identity_v2)` binds:
- policy `exact@2`;
- the encoder identity;
- the input-spec fingerprint;
- the model transforms (source adaptations excluded, as in v1);
- the precision;
- the device kind;
- `execution_profile.digest`.

| Case | Result |
|---|---|
| Equal profiles (for example `cuda:0` and `cuda:1` of one model, driver and runtime) | Equal keys, so the bags mix |
| Any profile field differs | Different keys. `describe_difference_v2` names the differing profile fields (for example "execution profile: accelerator_model, nvidia_driver") |
| A v1 bag passed to `exact@2`, or a v2 bag passed to `exact@1` or `exact-any-device@1` | `EmbeddingCompatibilityError` ("policy exact@2 accepts embedding-store/2 bags only"). A dataset never mixes v1 and v2 |
| `exact-any-device` for v2 | Not provided (ADR-009A D6) |

## 7. MIL experiment identity v2

- `ExperimentSpecV2.identity = short_digest(spec, "milexp")`. It has the same prefix, so Unit 001 claims, locks and staging are unchanged.
- **Equivalent workers produce identical specs.** Two workers on `cuda:0` and `cuda:1` with equal profiles get the same identity. The Unit 001 claim then makes the second one BUSY while the first trains, or `reused=True` afterwards. Duplicate detection across equivalent GPUs works.
- **Placement is provenance.** `MILTrainingService.train(experiment, dataset, split, *, placement: str | None = None)`:
  - `placement` (for example `cuda:1`) must have the experiment's device kind, and selects the device;
  - it is recorded in `TrainingOutcome.placement` (`ExecutionPlacement`: device string, physical UUID, PCI bus id, `CUDA_VISIBLE_DEVICES`, hostname, worker id, pid, driver);
  - it is never part of a descriptor or an identity.
- **Profile check at training time.** The service builds the observed profile for the placement and refuses to train if it differs from `experiment.execution_profile` (`EmbeddingCompatibilityError` naming the fields). An experiment declared for one profile can never be silently trained on another.
- **Checkpoints.** `CheckpointDescriptorV2` has the same fields as v1, with `experiment: ExperimentSpecV2` and schema `mil-checkpoint/2`. It holds no provenance, so bit-identical weights trained on equivalent GPUs have the same checkpoint id. The file set is unchanged: `weights.bin` and `checkpoint.json`.
- **Inference stays on CPU** (`INFERENCE_DEVICE`). As in v1, a differing runtime is recorded as a limitation ("reproducible within numerical tolerance only").

## 8. Operational provenance (persisted, auditable, never digested)

| Requirement (review §4) | Design |
|---|---|
| Never affects identity or compatibility | `ExecutionPlacement` (requested device and ordinal, physical UUID, PCI bus, `CUDA_VISIBLE_DEVICES`, hostname, worker id, pid, driver) is not a field of any identity, key, manifest, dataset or checkpoint. Tested: identical header and manifest bytes, bag info and dataset inputs across placements (T14) |
| Persisted and auditable | One `ExecutionProvenance` document per execution (`pathology-ai.execution-provenance/1`, `{"body", "digest"}`), at `<root>/.provenance/<artifact identity>/<UTC>.<pid>.<token>.json`. It is beside the artifact root, never inside an artifact directory |
| Linked to the artifact identity | The record names the store id or experiment identity, the run identity or checkpoint id (when known) and the profile ref. Readers verify the digest and that the record is filed under the identity it names |
| Never overwritten or lost | Each record is a new, uniquely named file published with `link` (no replace). Concurrent or repeated executions append |
| Available for failed runs | Failures after the identity is known (for example a reader error, or `EXPERIMENT_BUSY`) are recorded with `outcome = failed` and the error code. Recording never masks the original error. Refusals before an identity exists (CUDA, incomplete profile) are typed errors with no record |
| Volatile copies | Embedding runs also report placement in `EmbeddingMetrics.encoder_resources`; MIL runs in `TrainingOutcome.placement` |

## 9. Acceptance criteria (G9-IDENTITY)

Every hardware-dependent assertion is tested on this host through an injected `RuntimeObserver` (a port), with synthetic device properties. The same assertions against real devices are marked `cuda` / `multi_gpu`, so that they are reported as **BLOCKED BY HARDWARE**.

| ID | Requirement | Test |
|---|---|---|
| T1 | **Equivalent GPUs, different ordinals:** `cuda:0` and `cuda:1` with equal synthetic properties give equal profile digests, v2 store ids, `exact@2` keys and experiment identities, while their placements differ | unit + contract |
| T2 | **Different GPU models**, for example `NVIDIA A100-SXM4-80GB` vs `NVIDIA H100 80GB HBM3`, and `A100-SXM4` vs `A100-PCIE`: different digests; the dataset build refuses, naming `accelerator_model` | contract |
| T3 | **Different compute capability, driver, CUDA runtime, cuDNN, cuBLAS or torch version:** each one alone changes the digest, and the error names the field | parametrized |
| T4 | **CPU vs MPS vs CUDA:** three distinct profiles; `exact@2` refuses every pairwise mix; no v2 any-device policy exists | contract |
| T5 | **Stable canonical serialization:** a fixed synthetic profile has a pinned canonical JSON and pinned digests; constructing it from permuted inputs gives the same canonical form; it round-trips through the v2 parsers; it is identical in a fresh process | unit + subprocess |
| T6 | **Missing or unknown fields:** each applicable field set to `"unknown"` gives `ExecutionProfileIncompleteError` and creates no file; a non-applicable field set to anything but null is refused; two incomplete profiles never compare as compatible | parametrized |
| T7 | **Unenforced numerics:** a CUDA v2 request with `status = "observed"` gives `ExecutionProfileUnqualifiedError` before any patch is read; `observed` vs `enforced` profiles have different digests; Unit 002 code never emits `enforced` (static check plus test) | contract |
| T8 | **Legacy v1 verification:** the Unit 001 goldens reproduce; the opt-in smoke E2E check passes and creates nothing; every existing v1 test passes unchanged; a v1 header dispatches to the v1 parser; `exact@1` behaves exactly as before | existing + format test |
| T9 | **Mixed v1/v2 datasets are rejected** in both directions, and under every policy | contract |
| T10 | **MIL duplicate detection across equivalent workers:** two services with observers for `cuda:0` and `cuda:1` (equal properties) derive one experiment identity; while one holds the claim, the other gets `ExperimentBusyError`; afterwards it reuses. Real CUDA training is **BLOCKED BY HARDWARE**; the identity and claim path is tested with CPU training under a fake equal-CUDA observer, which is allowed only in tests | contract |
| T11 | **Golden preservation:** v1 goldens unchanged; v2 goldens (synthetic profile) captured and pinned in `goldens-v2.json` | format test |
| T12 | **Version dispatch:** an unknown store, manifest or checkpoint schema gives a typed incompatibility error; a v1 parser fed a v2 body, or the reverse, is refused; header and manifest major versions must agree | contract |
| T13 | **Profile vs placement at training time:** an experiment declared for profile P but run on observed profile Q is refused before training, naming the fields | contract |
| T14 | **Provenance never digested:** changing every `ExecutionPlacement` field leaves all v2 identities, keys, manifests, dataset digests, descriptors and checkpoint ids unchanged; the v2 manifest contains no ordinal | contract |
| T15 | **Default unchanged:** without `identity_version: 2`, every artifact is v1 and byte-identical to the goldens | format test |
| T16 | **Real hardware (BLOCKED BY HARDWARE):** two identical NVIDIA GPUs give equal profiles; a different model is refused; the real driver, cuDNN and cuBLAS values are observed (not `unknown`) | `cuda` / `multi_gpu` markers |

**Gate evidence:**
- ruff, strict mypy and both full suites green;
- the Unit 001 stress and hard-kill suites still green;
- C2 binding regenerated identical;
- smoke artifacts unchanged.

## 10. Out of scope

- Enforcing numerical flags or the RNG (Unit 003).
- Any launcher or scheduler (Unit 004).
- Changing the default identity version.
- Migrating v1 artifacts.
- Equivalence classes across GPU SKUs or driver ranges (Q9: these need evidence).
- Datasets of other tissues (roadmap; a separate future specification).
- Any change to SPEC-008 protocol values or C2-bound files.

## 11. Architecture review decisions (2026-11-30)

| # | Decision | Implemented as |
|---|---|---|
| Q-A1 | Preserve the prefixes, but enforce explicit version-domain separation in canonical digests | Every v2 identity, key and checkpoint id is `digest({"domain": "<schema>/2", …})`; v1 digests are unchanged. Tested: `test_v2_digests_are_domain_separated_from_v1`, `test_v1_and_v2_identities_never_coincide` |
| Q-A2 | Keep dataset and split `/1` only while their structure and semantics are unchanged | Unchanged structure. `exact@2` is a new value of the existing digested `compatibility_policy` field, and the bag version follows from the policy. Any future change to either contract gets an explicit new version |
| Q-A3 | Keep `identity_version = 1` as the default until G9-NUMERICS | Default 1 everywhere. No shipped pipeline declares the key, so v2 is reachable only through an explicit in-memory definition or the service API |
| Q-A4 | Bind the effective CPU thread configuration | `thread_config` (torch thread pools plus BLAS/OpenMP variables): the configured settings, not measured BLAS parallelism |
| Q-A5 | Bind the complete macOS version, with patch and build, for MPS | `os_version = "27.2.1 (26B131)"` |
| Q-A6 | Driver from runtime facilities or `nvidia-smi`; no new dependency; missing or ambiguous fails closed | `/proc/driver/nvidia/version` and `nvidia-smi`; disagreement or absence gives `unknown`, so the profile is refused |
| Q-A7 | The cuBLAS actually used; never inferred from the CUDA version | `cublasGetProperty` on the single loaded `libcublas` (Linux); otherwise `unknown`, so the profile is refused. Limitation: unobservable on non-Linux hosts |
| Q-A8 | Include NumPy in the profile | Always in `frameworks`; also its SIMD and BLAS configuration |
| Q-A9 | CPU and MPS v2 only for engineering tests and validation | Every v2 artifact with observed numerics carries the `numerics-unenforced … engineering validation only` limitation |
| Q-A10 | Exact runtime GPU model strings; no heuristic equivalence | `torch.cuda.get_device_properties(i).name`, whitespace-trimmed only |
