# ADR-009A — Device Identity and Hardware Compatibility

**Status:** Accepted with conditions. G9-ARCHITECTURE was approved with conditions on 2026-11-29, and the review decisions are incorporated below. Implementation is authorized for SPEC-009 Unit 001 only.
**Date:** 2026-11-27
**Related:** SPEC-009 (Unit 002), ADR-009B, ADR-009C, ADR-005, ADR-006, ADR-007; readiness report 009 (G3, G4; matrix 2.2–2.4)

## Context

Two identities currently carry the device:

**Embedding runs.** `EmbeddingRunIdentity.device` holds the raw device string: `cpu`, `mps`, `cuda` or `cuda:<N>`.
- The store id and the `exact@1` compatibility key are derived from it.
- As a result, bags embedded on `cuda:0` and on `cuda:1` of the same node get different store ids, and `exact@1` refuses to mix them.
- Meanwhile, two workers that both run on `cuda` under different `CUDA_VISIBLE_DEVICES` values, possibly on different GPU models, get the *same* identity.
- The accelerator model is not recorded anywhere.

**MIL experiments.** The MIL `ExperimentSpec` binds `runtime = {device: <kind>, runtime.torch}`, but `TrainingConfig.device` also enters the digest, ordinal included. So the same experiment gets a different identity on each GPU.

**Existing workaround.** `exact-any-device@1` accepts any mix of devices: CPU, MPS and CUDA. Report 006 measured CPU and MPS agreeing only within a tolerance. That policy is a recorded study decision, not a basis for multi-GPU execution.

## Decisions

### D1 — Three tiers, with separate concerns

| Tier | Purpose | Digested into |
|---|---|---|
| **Scientific identity** | What was computed | Scientific digest: patches, encoder and weights, input contract, transforms, precision. For MIL: dataset, split, model, loss, training configuration with the device **kind** only |
| **Computational compatibility** | Whether two results may be deduplicated or mixed | The execution profile's compatibility digest (D2). It enters v2 store ids, v2 experiment identities and `exact@2` keys |
| **Operational provenance** | Where and how the computation ran | Nothing. Recorded in run provenance, runtime reports and the v2 checkpoint provenance record |

### D2 — Versioned execution profile `pai-exec-profile/1`

A new domain value object, `ExecutionProfile`, with a schema identifier and a version. It has two parts:
- a **compatibility** part, which is digested;
- a **provenance** part, which is recorded but not digested.

A profile is built by a runtime adapter from values **observed** at run time. It is never built from configuration. It is computed once per encoder or model instance and is identical for every batch of that instance.

**Compatibility fields** (they affect numerics or the choice of kernels):

| Field | CPU | MPS | CUDA |
|---|---|---|---|
| `device_kind` | `cpu` | `mps` | `cuda` |
| `accelerator_model` | *defined in the Unit 002 review (Q11)* | *defined in the Unit 002 review (Q11)* | Exact product name from `torch.cuda.get_device_properties().name` (Q10) |
| `accelerator_capability` | *Q11* | *Q11* | Compute capability `major.minor` (Q10) |
| `os_numerics` | *Q11* | *Q11*; the earlier proposal was the macOS major version | — |
| `framework` | torch version | torch version | torch version |
| `accelerator_runtime` | — | — | `torch.version.cuda`, cuDNN version, **NVIDIA driver version** (Q9) |
| `numerics` | ADR-009B numerical settings, as read back | same | same |

**Provenance-only fields** (never digested):
- GPU ordinal, physical UUID, PCI bus id, `CUDA_VISIBLE_DEVICES`;
- total device memory, hostname, worker id, pid;
- the NVIDIA driver version is **also** recorded here, as provenance. It is in addition bound by the compatibility profile (Q9);
- Python version and OS kernel or patch level (apart from the macOS major version for MPS);
- timings and peak memory.

**Already bound elsewhere:**
- Encoder and runtime package versions (torch, timm) stay part of `EncoderIdentity`, as they are today.
- The profile repeats `framework` so that MIL, which has no encoder identity, is covered as well.

**Equivalence rule.** Two profiles are compatible exactly when their compatibility digests are equal. There is no fuzzy matching and no table of "equivalent models" in this ADR. Any future equivalence class (for example, two SKUs of one GPU) needs its own ADR and a new profile version.

### D3 — The ordinal is operational

`cuda:<N>` selects a device and is recorded as provenance. It never enters any identity or key:
- v2 embedding run identity: `device` is replaced by `device_kind` plus `execution_profile` (the compatibility digest);
- v2 experiment identity: `TrainingConfig.device` is normalized to its kind inside the identity, and `runtime` carries the profile digest;
- v2 checkpoint: the ordinal and the rest of the provenance go into a provenance record **outside** the descriptor digest, so bit-identical weights trained on two GPUs have the same checkpoint id.

### D4 — `exact@2`

`exact@2` binds every field that `exact@1` binds apart from `device`, plus the profile compatibility digest:
- **Equivalent GPUs** (equal digest, for example `cuda:0` and `cuda:1` of the same model, driver and runtime): compatible.
- **Different accelerator models, kinds or numerical settings:** incompatible. The error names the differing profile fields.

`exact@2` applies only to v2 bags (ADR-009C D4).

### D5 — `exact@1` is frozen

The code, semantics, keys and error messages of `exact@1` do not change. It keeps validating v1 bags and datasets exactly as before.

### D6 — `exact-any-device` is not the multi-GPU solution

`exact-any-device@1` stays an explicit, recorded relaxation for v1 studies. No default, no orchestrator and no CLI path selects it on its own.

A v2 counterpart, if one is ever needed, needs its own decision record.

### D7 — Observation, not trust

The profile records what the runtime reports. On CUDA, the product name and compute capability come from the device properties of the device that was actually selected. They do not come from configuration or `nvidia-smi`. If a field cannot be observed, it is recorded as `unknown`, and `unknown` is compatible only with `unknown` from the same profile version.

### D8 — Review decisions (2026-11-29)

- **Q9:** the initial CUDA profile requires equivalent driver versions (equal strings), and also records the driver in provenance. Relaxing this, for example to a driver range, needs measured evidence and explicit approval.
- **Q10:** the exact GPU product name **and** the compute capability are both bound.
- **Q11:** the CPU and MPS compatibility fields are not decided here. They are defined during the Unit 002 architecture review; the CPU and MPS rows of D2 are placeholders until then.

### D9 — Unit 002 review decisions (2026-11-30)

- **Q-A1:** the `pai-emb-` and `pai-milexp-` prefixes are kept. Every v2 digest is domain-separated (`{"domain": "<schema>/2", …}`), so v1 and v2 identities are computed over structurally different inputs; a match would require a SHA-256 collision. This is domain separation, not a claim that collisions are mathematically impossible.
- **Q-A4:** CPU profiles bind the configured thread settings. These are configuration, not measured BLAS parallelism.
- **Q-A5:** MPS profiles bind the complete macOS version and build.
- **Q-A6:** the driver comes from runtime facilities and `nvidia-smi`. A missing or ambiguous observation fails closed.
- **Q-A7:** cuBLAS is the version actually loaded, never inferred from the CUDA version. If it is unobservable, the profile is refused.
- **Q-A8:** NumPy is part of every profile.
- **Q-A10:** exact runtime GPU model strings, and no heuristic equivalence.
- **Placement is provenance.** It is persisted append-only and linked to the artifact identity (SPEC-009 Unit 002 §8).
- **No bitwise claim.** A shared compatibility profile is never presented as proof of bitwise numerical equivalence between physical devices.

### D10 — Enforced profiles (Unit 003, Q-N2, Q-N3)

- `execution-profile/2` describes enforced `strict-fp32@1` torch numerics, including the bound SDPA backend flags. `/1` stays unchanged, for observed numerics.
- The profile digest is domain-tagged by its own schema, so `/1` digests are unchanged.
- Synthetic profiles never authorize CUDA execution.

## Consequences

### Benefits

- Equal GPUs of one node deduplicate, resume and mix correctly, and the scheduler can place any slide on any equivalent GPU.
- A heterogeneous GPU pool can never mix silently.
- The provenance still answers "which physical GPU", which is needed for incident analysis.

### Trade-offs

- Binding the exact product name is conservative. A100-SXM and A100-PCIe, for example, are treated as incompatible, even when their numerics might agree.
- Binding the driver version means that a driver update produces new identities, until measured evidence justifies relaxing it (Q9).
- A torch, CUDA or cuDNN upgrade produces new identities, and the upgraded runs recompute their stores.
- MPS identities change with each macOS major version.

## Deferred

- Equivalence classes across GPU SKUs.
- Cross-host compatibility claims beyond profile equality.
- A v2 `exact-any-device` policy.
- Profiles for other accelerators (ROCm, XPU).

## Acceptance

Accept with G9-ARCHITECTURE. Implementation (Unit 002) is accepted at G9-IDENTITY, with these conditions:
- every v1 identity and key is reproduced unchanged by golden tests;
- `cuda:0` and `cuda:1` with equal profiles give equal v2 identities, tested on synthetic profiles here and on hardware in Unit 005.

The review decisions Q9–Q11 are recorded in D8 and in SPEC-009 §17.

## Implementation note — Unit 004 (2026-12-03)

No decision of this ADR changes. Orchestration applies it as follows:
- **Physical GPUs are identified by UUID.** UUIDs are normalized to `GPU-<lowercase uuid>`, so nvidia-smi and torch spellings compare equal. Slots, allocation locks, pins and device-assignment checks use UUIDs, never ordinals. A worker sees exactly one GPU, as `cuda:0`; the ordinal never enters an identity (D-ordinal rule unchanged).
- **Q-N7 authorship, corrected (finding F-2).** A session refused for cross-device continuation is not authorship: neither its refusal record nor the STARTED record it wrote before the check counts (`domain.execution.authoring_records`). Without this, one refused attempt blocked every later resume on the authoring device. The refusal itself is unchanged.
