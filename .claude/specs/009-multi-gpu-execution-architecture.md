# SPEC-009 — Multi-GPU Execution Architecture

**Status:** Proposed.
- G9-ARCHITECTURE: **APPROVED WITH CONDITIONS** (2026-11-29). The conditions are incorporated in §7, §12, §14 and §17.
- G9-STORAGE: **APPROVED WITH CONDITIONS** (2026-11-29; conditions S-1 … S-9 in §12).
- G9-IDENTITY: **APPROVED WITH CONDITIONS** (2026-12-01; conditions I-1 … I-11 in §12).
- G9-NUMERICS: **APPROVED WITH CONDITIONS** (2026-12-03; conditions N-1 … N-12 in §12).
- G9-ORCHESTRATION: **APPROVED WITH CONDITIONS** (2026-12-04; conditions O-G1 … O-G6 in §12), for the validated macOS CPU/MPS engineering environment.
- Accepted: Units 001–004. Unit 004 is committed as `151304a` (accepted as the commit of record, Q-V13). Unit 005 (`.claude/specs/009-005-linux-multi-gpu-validation.md`) is split into 005-A (local safeguards and the executable hardware suite: **APPROVED 2026-12-04; commit `d5f6f75`**), 005-B (target-host inventory and execution: **Tier 1 inventory AUTHORIZED**; deployment and Tier 2 runtime inventory not authorized) and 005-C (Linux and progressive validation; hardware certification) (**not authorized**). Q-V5 … Q-V17 decided (spec 009-005 §11.0b). G9-GPU-VALIDATION is PENDING.
- **2026-12-06 (priority change):** `c8aa285` accepted as the published baseline; 005-B and 005-C **deferred until the researcher deployment phase**; F-B7 is a mandatory correction before hardware certification (§12, P-1 … P-4). SPEC-010 takes priority.
- **Multi-GPU execution: NO-GO.**
**Priority:** P1
**Dependencies:** SPEC-005 (embedding store), SPEC-006 (foundation-model runtime), SPEC-007 (MIL training and checkpoints), SPEC-008 (protocol values unchanged)
**Decisions:** ADR-009A (device identity and hardware compatibility), ADR-009B (strict FP32 precision), ADR-009C (identity versioning and artifact preservation)
**Assessment:** `.claude/reports/009-multi-gpu-readiness-report.md` (accepted as the engineering assessment)
**Baseline:** `main` at `73fd6fc8dca910257705bb7bedc25c29060f647e`
**Repository:** `pathology-ai`

## 1. Context

**Today the platform runs correctly with one worker:**
- An extraction resumes after a hard kill with bit-identical content.
- Independent WSIs can be processed in parallel processes.
- On CPU, MIL training is bit-reproducible.

**The readiness assessment found ten gaps (G1–G10) for running several GPU workers at once.** In summary:
- An embedding store and an experiment can each be written by two processes at once. Committed rows can be silently rewritten (P4-A), a creation race corrupts a committed chunk (P4-C), and racing checkpoint saves produce a checkpoint that fails verification (P7-c).
- Temporary file names are fixed, so concurrent writers raise untyped `OSError`s (P4-D: 20/20 trials; P7-b: 6/6 trials).
- The GPU ordinal is part of the embedding and experiment identities, while the GPU model is not recorded at all.
- On accelerators, the MIL random generator is not isolated (shown on MPS).
- `fp32` on CUDA would silently use TF32 for convolutions, including UNI's patch embedding.
- No multi-worker orchestration exists, and the CUDA code paths have no test coverage.

This specification defines the architecture that closes those gaps. It does so without changing any scientific protocol value, and without invalidating any existing artifact.

## 2. Objectives

1. Make every durable artifact safe against concurrent writers on one host: embedding stores, MIL checkpoints and write-once documents.
2. Separate scientific identity from computational compatibility and from operational provenance, so that equivalent GPUs produce compatible results and different accelerators are never silently mixed.
3. Make `fp32` mean strict IEEE FP32 on every device, and record the effective numerical settings with every result.
4. Make MIL training reproducible on accelerators under the same contract it already meets on CPU.
5. Run one worker per GPU on one Linux host, with deterministic assignment of work and no new infrastructure dependency.
6. Validate everything that depends on CUDA on real NVIDIA hardware before anything is declared GO.

## 3. Scope

### In scope

- Writer exclusion, atomic publication and typed errors for embedding stores, checkpoints and write-once documents (Unit 001).
- Versioned v2 identities with an execution profile, and the `exact@2` compatibility policy (Unit 002).
- The strict FP32 numerical context, accelerator RNG isolation and deterministic-CUDA preflight (Unit 003).
- A local, single-host, process-per-GPU launcher with deterministic work assignment (Unit 004).
- Linux and multi-GPU validation on NVIDIA hardware (Unit 005).
- Test infrastructure: `stress`, `cuda` and `multi_gpu` markers, and BLOCKED BY HARDWARE reporting (cross-cutting, starting in Unit 001).

### Out of scope

- Multi-node execution, distributed data parallel training, NCCL collectives and model parallelism.
- TF32, FP16, BF16 and automatic mixed precision.
- Network filesystems, object stores, and any external scheduler or broker (Redis, Celery, Kubernetes, Slurm).
- Migration, rewriting or recomputation of existing v1 artifacts.
- Any change to SPEC-008 protocol values, C2-bound files or the C2 run; Phase D.
- Performance tuning beyond what the acceptance criteria require.

## 4. Architectural principles

### P1 — Identity is scientific, compatibility is computational, provenance is operational
- An identity digests only what determines the result.
- Where a computation ran (GPU ordinal, UUID, host, worker, process) is provenance. It is recorded, but never digested into an identity.
- See ADR-009A.

### P2 — Fail closed and typed
- Every contention, conflict, lock and I/O failure surfaces as a `DomainError` subclass with a stable code.
- No raw `OSError` escapes the storage layer.

### P3 — One writer, enforced
- The documented single-writer assumption of SPEC-005 becomes an enforced exclusive lock.
- Every multi-writer interleaving ends in exactly one writer and typed refusals for the others.

### P4 — Publish atomically, never repair silently
- Readers see either nothing or a complete, verified artifact.
- Corrupt artifacts are reported and kept. They are never deleted or replaced automatically.

### P5 — Existing artifacts are immutable
- v1 stores, checkpoints, manifests and identities remain readable and verifiable byte for byte.
- New contracts get new versions, and v1 and v2 are never mixed implicitly. See ADR-009C.

### P6 — Strict numerics, recorded
- `fp32` is strict IEEE FP32 everywhere.
- The effective settings are read back and recorded, never assumed. See ADR-009B.

### P7 — Hardware claims need hardware
- Nothing that depends on CUDA counts as passed until it has run on NVIDIA hardware.
- Results produced on CUDA before G9-GPU-VALIDATION carry an explicit "unverified" limitation.

### P8 — Local and dependency-free
- Concurrency control uses only the standard library on a local POSIX filesystem (`fcntl.flock`, `rename`, `link`, `fsync`).

## 5. Decisions

| ADR | Decision summary |
|---|---|
| ADR-009A | A three-tier identity model. A versioned execution profile `pai-exec-profile/1` covers device kind, accelerator model and numerical settings. `exact@2` binds the profile and excludes the ordinal. `exact@1` is frozen. `exact-any-device` is never the multi-GPU default. The ADR names which software versions affect compatibility and which are provenance only |
| ADR-009B | `fp32` means IEEE FP32 with no implicit TF32, for UNI extraction and MIL training. One process-wide numerical context saves, sets, verifies and restores the global flags, and refuses conflicting concurrent contexts. TF32, FP16 and BF16 are out of scope. CUDA stays unverified until tested |
| ADR-009C | v1 artifacts are immutable and verifiable. New execution contracts produce v2 identities and schemas. No migration. v1 and v2 are never mixed implicitly. The smoke E2E artifacts and the C2 binding are preserved |

## 6. Identity model (detail in ADR-009A)

| Tier | Contents | Effect |
|---|---|---|
| Scientific identity | Patches, encoder and weights, input contract, transforms, precision; for MIL: dataset, split, model, training configuration with the device *kind* only | Says *what* was computed. Two results with equal scientific identity are the same experiment |
| Computational compatibility | The execution profile: device kind, accelerator model, numerical settings, and the software versions that affect numerics | Says whether two results may be mixed (`exact@2`) or deduplicated (v2 store id and experiment identity) |
| Operational provenance | GPU ordinal, UUID, PCI bus, hostname, worker id, pid, driver version, timings | Recorded in run provenance and runtime reports. Never digested into an identity |

## 7. Storage and concurrency model (Unit 001; detail in TASK-009-001)

**Locks**
- One lock file per embedding store: `<store_root>/.locks/<store_id>.lock`.
- One lock file per MIL experiment: `<checkpoint_root>/.locks/<experiment_identity>.lock`.
- Each is an exclusive, non-blocking `flock`, taken before anything is checked or created. It is held for the lifetime of the writable handle or of the training claim.
- The kernel releases it when the process exits for any reason, including SIGKILL.
- Lock files are never removed or replaced by the code.

**Temporary files**
- Every temporary name is unique (`.<name>.<pid>.<token>.tmp`) and created with `O_EXCL`.
- Abandoned temporaries are cleaned up only while the lock that covers them is held.

**Publication**
- A checkpoint is assembled in a private staging directory, verified there, and published with one directory rename. It never replaces anything that exists.
- A write-once document is published with `link` (no replace).

**Durability**
- *Atomic visibility* and *crash durability* are distinct guarantees, each obtained explicitly:
  - visibility comes from the `rename` or `link`;
  - durability comes from syncing the files before the rename and the directories after it.
- The order is documented in `infrastructure/durable.py` and `infrastructure/mil_artifacts.py`.

**Existing artifacts (review decision Q3)**
- Existing partial or corrupt artifacts are preserved as found.
- They raise a typed integrity error.
- They are never moved, deleted, replaced or repaired automatically. Recovery requires explicit authorization.

**Ownership across processes**
- `spawn`, `forkserver` and `exec` are supported.
- A `fork` child drops the inherited lock descriptor without unlocking. It can neither prolong nor release the parent's lock, and it does not own it.

**Readers**
- Read-only access takes no lock and creates no file.
- Only finalized or published state is consumable.
- Committed bytes never change while the protocol is followed.

**Readers**
- Readers verify the data, coordinates, chunk records, manifest and header together.
- They never return a manifest body that was not cross-checked in the same inspection.
- Recovery replaces files by `rename` and never truncates a file that a reader may have mapped.

**Formats**
- Store, checkpoint and document formats, bytes and identity digests stay unchanged in Unit 001.

## 8. Numerical model (Unit 003; detail in ADR-009B)

**The numerical context**
- A single process-wide `NumericalContext(device, precision=fp32)` sets the strict FP32 flags.
- It disables cuDNN benchmarking, enables deterministic algorithms, verifies the flags by reading them back, and restores the previous values on exit.
- A conflicting context in another thread of the same process is refused with a typed error.

**MIL training**
- MIL forks and restores the random generator of its *own* device, together with the CPU generator, and never reseeds devices globally.

**CUDA preflight**
- CUDA requires `CUBLAS_WORKSPACE_CONFIG ∈ {":4096:8", ":16:8"}` before the CUDA context starts. If it is missing, a typed error is raised before any batch runs.

## 9. Orchestration model (Unit 004)

> **As built (2026-12-03):** the detailed design in `.claude/specs/009-004-multi-worker-orchestration.md` supersedes this outline where they differ:
> - one freshly executed worker process per job (Q-O2), not one long-lived worker per GPU;
> - a SQLite WAL job ledger owned by a single supervisor (Q-O3);
> - host-wide GPU allocation locks keyed by UUID;
> - at-least-once execution; at most one finalized artifact per identity within its protected artifact namespace (one store root or checkpoint root, under Unit 001 locks and claims). Exactly-once execution is not claimed.
>
> The outline below is kept as the original plan.

**Launch**
- A local launcher starts one worker process per visible GPU with the `spawn` start method. Each worker gets its own `CUDA_VISIBLE_DEVICES`, and the physical ordinal and UUID are recorded as provenance.

**Assignment**
- Work is assigned deterministically from an ordered slide list.
- A store that reports busy is skipped and retried later. A failed slide is recorded, never silently dropped.

**Run record**
- One aggregated, append-only run record lists, for every slide, its outcome, worker and store id.

**Limits**
- Single host only. No broker, no daemon and no network filesystem.

## 10. Implementation units

| Unit | Title | Gaps | Depends on | Gate |
|---|---|---|---|---|
| 001 | Storage and Concurrency Safety | G1, G2, G5 (+ G10 start) | G9-ARCHITECTURE | G9-STORAGE |
| 002 | Identity and Compatibility | G3, G4 | 001 | G9-IDENTITY |
| 003 | Numerical Reproducibility | G6, G7, G8 | 002 (profile schema) | G9-NUMERICS |
| 004 | Multi-Worker Orchestration | G9 | 001, 002, 003 | G9-ORCHESTRATION |
| 005 | Linux and Multi-GPU Validation | All CUDA items | 004 | G9-GPU-VALIDATION |

### Unit 001 — Storage and Concurrency Safety

Full task: `.claude/prompts/009-001-storage-and-concurrency-safety.md`.

**Scope**
- Exclusive store writer lock and exclusive experiment claim.
- Unique temporary names, and cleanup only under the lock.
- Atomic checkpoint publication through staging; no-replace publication of write-once documents.
- Typed errors: `EMBEDDING_STORE_BUSY`, `EXPERIMENT_BUSY`, `STORAGE_LOCK`, `STORAGE_IO`.
- A defined reader contract.
- Regression, stress and hard-kill tests; the test markers.

**Acceptance**
- Probes P4-A/B/C/D and P7-b/c are promoted to tests and pass.
- Zero untyped exceptions over the repeated stress trials.
- Hard-kill recovery is identical to an uninterrupted run.
- Golden digests and formats are unchanged.
- The full suite, ruff and mypy are green.

**Not included:** any identity or numerics change.

### Unit 002 — Identity and Compatibility

**Detailed design:** `.claude/specs/009-002-identity-and-compatibility.md` (review decisions Q-A1 … Q-A10 in §11; Q11 resolved there). **Task:** `.claude/prompts/009-002-identity-and-compatibility.md`. Accepted at G9-IDENTITY with conditions I-1 … I-11.

**Scope**
- The `ExecutionProfile` (`pai-exec-profile/1`).
- v2 embedding run identity and store schema (`pathology-ai.embedding-store/2`, `embedding-manifest/2`), with the ordinal removed and the profile compatibility digest added.
- The `exact@2` policy.
- v2 MIL experiment identity: device kind only, profile digest in the runtime, ordinal moved to provenance.
- A checkpoint provenance record that sits outside the descriptor digest (`mil-checkpoint/2`).
- Refusal to mix v1 and v2.

**Acceptance**
- `cuda:0` and `cuda:1` with equal profiles give an equal v2 store id, `exact@2` key and experiment identity.
- Different accelerator models, or CPU vs CUDA, give different keys.
- Every v1 artifact and identity still verifies unchanged, and `exact@1` behaves exactly as before.
- Mixing v1 and v2 bags raises a typed error.
- P2 is promoted to a test.

**Not included:** setting numerical flags. The profile *records* fields that Unit 003 enforces; until then they hold the observed values.

### Unit 003 — Numerical Reproducibility

**Detailed design:** `.claude/specs/009-003-numerical-reproducibility.md`. **Task:** `.claude/prompts/009-003-numerical-reproducibility.md`. Accepted at G9-NUMERICS with conditions N-1 … N-12. Decisions Q-N1 … Q-N9 in its §13.

**Scope**
- The `NumericalContext` (strict FP32, flags read back and recorded, safe restore, conflict refusal) for UNI extraction and MIL.
- Accelerator RNG isolation in MIL.
- The CUDA determinism preflight.
- A limitation added to results produced on CUDA before G9-GPU-VALIDATION.

**Acceptance**
- P3 on MPS: training alone, interleaved and disturbed all give identical weights.
- The context restores its flags after normal exit and after an exception, and refuses a conflicting concurrent context.
- Recorded settings equal the flags actually read back.
- CPU and MPS outputs of v1-equivalent runs are unchanged within the existing tolerance tests.
- CUDA items are marked BLOCKED BY HARDWARE.

### Unit 004 — Multi-Worker Orchestration

**Detailed design:** `.claude/specs/009-004-multi-worker-orchestration.md`. **Task:** `.claude/prompts/009-004-multi-worker-orchestration.md`. **Accepted at G9-ORCHESTRATION with conditions O-G1 … O-G6 (2026-12-04)**; committed as `151304a`; report `.claude/reports/009-004-multi-worker-orchestration.md`. Decisions Q-O1 … Q-O8 in §12.

**Scope**
- A launcher CLI with process-per-device workers (spawn) and deterministic assignment.
- **Disk-capacity preflight and monitoring** (condition S-6):
  - before launch, refuse to start unless free space minus the planned writes stays above a declared reserve;
  - while running, monitor free space and stop workers at a safe point (between chunks) when the reserve would be crossed;
  - this mitigates R-1 (SIGBUS on a full disk during a mapped row write) and R-2.
- Busy-skip and retry; an aggregated run record.
- Recovery when a worker is killed.

**Acceptance**
- On CPU and MPS with N = 1, 2 and 4 workers over synthetic slides: every slide is processed exactly once, and store ids and content digests equal a sequential run.
- The disk preflight refuses a run whose planned writes would cross the reserve. The monitor stops workers cleanly, with no half-written chunk, when the reserve is crossed during a run (tested with a simulated free-space source).
- Killing a worker leaves its slides resumable by any other worker.
- No new dependency.

*Interpretation, as built:*
- "Any other worker" is bounded by N-7 / Q-N7: any worker **on the same physical device**. On CPU, that is any CPU worker on the host. On a GPU, it is a worker on the same GPU UUID; another device needs a separately validated and approved cross-device policy.
- "Exactly once" is read as artifact uniqueness: at most one finalized artifact per identity within its protected artifact namespace (one store root or checkpoint root, under Unit 001 locks and claims), identical to a sequential run. It is not a global exactly-once guarantee. Execution attempts are at-least-once and recorded.

### Unit 005 — Linux and Multi-GPU Validation

**Detailed design (proposed, 2026-12-04):** `.claude/specs/009-005-linux-multi-gpu-validation.md`. **Task:** `.claude/prompts/009-005-linux-multi-gpu-validation.md`. **Inventory:** `.claude/architecture/009-005-hardware-inventory-checklist.md`. **Runbook:** `.claude/architecture/009-agdx-deployment-runbook.md`. 005-A approved (`d5f6f75`); 005-B Tier 1 inventory authorized; 005-B deployment, Tier 2 and 005-C not authorized. Decisions Q-V1 … Q-V19 in the spec §11 (none open). The detailed design extends the outline below with the multi-user (O-G2), pidfd (O-G4), timing (O-G3) and input-integrity (O-G5) validation.

**Scope**
- **Linux certification is mandatory (condition S-1):** the whole Unit 001 suite, including stress and hard-kill, on local ext4 or xfs.
- Run the full suite and the `stress`, `cuda` and `multi_gpu` markers on a Linux host with at least two identical NVIDIA GPUs, and if possible one GPU of a different model.
- Run UNI on synthetic patches and a synthetic MIL cohort only. No WSI download, unless a separate authorization is given.

**Acceptance**
- `test_cuda_inference_matches_cpu_within_tolerance` passes.
- Strict FP32 is confirmed by the flags read back.
- Two CUDA runs on one GPU are bit-identical, and two equal GPUs give equal v2 identities and mixable bags.
- A different GPU model is refused under `exact@2`.
- MIL CUDA training is bit-identical across two runs, and the deterministic preflight refuses a missing `CUBLAS_WORKSPACE_CONFIG`.
- The stress and hard-kill tests pass on Linux.
- The "unverified" limitation is lifted only after this gate is approved.

## 11. Dependency graph

```
                   G9-ARCHITECTURE (SPEC-009, ADR-009A/B/C)
                              │
                              ▼
        ┌──────────── Unit 001 Storage & Concurrency ──► G9-STORAGE
        │                 (G1, G2, G5; G10 starts)
        │                     │
        │                     ▼
        │             Unit 002 Identity & Compatibility ──► G9-IDENTITY
        │                 (G3, G4; profile schema)
        │                     │
        │                     ▼
        │             Unit 003 Numerical Reproducibility ──► G9-NUMERICS
        │                 (G6, G7, G8; fills profile numerics)
        │                     │
        └─────────────────────┼──────────────┐
                              ▼              │
                  Unit 004 Multi-Worker Orchestration ──► G9-ORCHESTRATION
                          (G9; uses 001 locks, 002 identities, 003 context)
                              │
                              ▼
                  Unit 005 Linux & Multi-GPU Validation ──► G9-GPU-VALIDATION
                              │
                              ▼
                  Multi-GPU execution GO (all six gates APPROVED)

  G10 test infrastructure: starts in 001, extended in 002–004, executed on hardware in 005.
```

Units 002 and 003 are ordered because the execution profile (Unit 002) defines the fields that the numerical context (Unit 003) must fill. Each of Units 001–004 can be implemented and accepted on the current macOS host, apart from items marked BLOCKED BY HARDWARE.

## 12. Acceptance gates

| Gate | Covers | Approved by | Status |
|---|---|---|---|
| G9-ARCHITECTURE | SPEC-009, ADR-009A/B/C, the unit plan, TASK-009-001 | Architecture reviewer | **APPROVED WITH CONDITIONS** (2026-11-29); Unit 001 authorized |
| G9-STORAGE | Unit 001 report and tests | Architecture reviewer | **APPROVED WITH CONDITIONS** (2026-11-29); macOS / local POSIX only |
| G9-IDENTITY | Unit 002 (report 009-002) | Architecture reviewer | **APPROVED WITH CONDITIONS** (2026-12-01); CPU/MPS engineering and synthetic tests only |
| G9-NUMERICS | Unit 003 (CPU/MPS verified; CUDA items blocked) | Architecture reviewer | **APPROVED WITH CONDITIONS** (2026-12-03); CPU/MPS engineering only |
| G9-ORCHESTRATION | Unit 004 (report 009-004) | Architecture reviewer | **APPROVED WITH CONDITIONS** (2026-12-04); macOS CPU/MPS engineering environment; conditions O-G1 … O-G6 |
| G9-GPU-VALIDATION | Unit 005 on NVIDIA hardware | Architecture reviewer | **PENDING**. Unit 005-A APPROVED (2026-12-04; `d5f6f75`; report `009-005-A-implementation-report.md`). Unit 005-B Tier 1 inventory AUTHORIZED (2026-12-04; report `009-005-B-inventory-report.md`); 005-B deployment / Tier 2 and 005-C not authorized; every hardware test blocked (none executed) |

**G9-STORAGE conditions (2026-11-29)**

| # | Condition |
|---|---|
| S-1 | Linux certification remains mandatory in Unit 005 |
| S-2 | Pre-Unit-001 writers never share writable artifact roots with Unit 001 or later writers |
| S-3 | C2 stays paused; before any resume, bind the code revision and its transitive dependencies |
| S-4 | The SPEC-008 CSV write race is technical debt TD-1 (§18). SPEC-008 is not modified |
| S-5 | SIGBUS and disk exhaustion are operational risks R-1 and R-2 (§18) |
| S-6 | Disk-capacity preflight and monitoring are required in Unit 004 |
| S-7 | Permanent lock files are accepted; no automatic lock-file deletion |
| S-8 | SIGKILL recovery evidence is not proof of power-loss durability |
| S-9 | The changed Q3 checkpoint assertion is accepted |

**G9-IDENTITY conditions (2026-12-01)**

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

**G9-NUMERICS conditions (2026-12-03)**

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

**Unit 004 authorization decisions (2026-12-03)**

| # | Decision |
|---|---|
| Q-O1 | Single host approved; AGDX topology unconfirmed |
| Q-O2 | A fresh, independently launched process per job |
| Q-O3 | Supervisor-only ledger writes |
| Q-O4 | Bounded, configurable retries and backoff (BUSY 2–60 s, ≤ 30 min, uncounted; crash ≤ 2 retries after reconciliation; SIGBUS and disk exhaustion suspend; OOM, numerical, profile/device and authorization failures terminal or operator-blocked) |
| Q-O5 | No automatic corrupt-artifact discard; destructive recovery only by a separate, explicitly authorized administrative operation |
| Q-O6 | `STORAGE_CAPACITY` and `DEVICE_ASSIGNMENT_MISMATCH` approved |
| Q-O7 | Versioned, validated slide lists with input integrity binding |
| Q-O8 | CPU/MPS orchestration is engineering-only |

**Unit 004 architecture review (2026-12-03)**
- **Accepted:**
  - supervisor and worker in infrastructure; pure policies in `domain/orchestration.py`;
  - supervisor-only SQLite writes; a fresh process per workload;
  - GPU allocation and attempt-lock handoff;
  - at-least-once execution with immutable, verified publication;
  - new generations for terminal resubmission;
  - the F-2 correction; signal classification by name;
  - the evidence-retention record and the `a680a938` baseline, which is **not** a reconstruction of the lost Unit 001 evidence.
- **Completion conditions:**

| # | Condition | Status |
|---|---|---|
| O-C1 | Scientific input integrity (MIL inputs bound; no verification-to-consumption race) | **Accepted** (2026-12-04); job schema /2; see O-G5 |
| O-C2 | Wall-time enforcement through the safe cancellation lifecycle | **Accepted**; ledger schema /2; see O-G3 |
| O-C3 | Reconciliation proves the complete scientific binding | **Accepted** |
| O-C4 | Shared device-lock namespace for multi-user servers; fail closed | **Accepted**; real multi-user validation in Unit 005 (O-G2) |
| O-C5 | One admission authority per storage pool (enforced) | **Accepted**; see O-G2 |
| O-C6 | F-2: refused sessions never invalidate authoring sessions; ambiguity fails closed | **Accepted** |

**G9-ORCHESTRATION decision (2026-12-04): APPROVED WITH CONDITIONS**

Unit 004 is accepted for the validated macOS CPU/MPS engineering environment. O-C1 … O-C6 are accepted on the reported implementation and the final (round B) validation evidence. Production CUDA and scientific multi-GPU execution stay prohibited until G9-GPU-VALIDATION is approved.

**Explicitly approved implementation decisions**
- `JOB_WALL_TIME_EXCEEDED` and `DEVICE_LOCK_NAMESPACE`.
- Job schema `pathology-ai.job/2` and ledger schema `pathology-ai.ledger/2`, with explicit refusal of the uncommitted experimental `/1` job and ledger formats.
- Patch-plan recomputation during artifact reconciliation, without encoder execution.
- A single admission authority per filesystem.
- `private` and `shared` GPU lock namespace modes.
- The F-2 provenance correction.
- The durable evidence-retention policy.

**Conditions**

| # | Condition | Carried into |
|---|---|---|
| O-G1 | **Real hardware.** Real NVIDIA execution, Linux behaviour and multi-user coordination are validated in Unit 005. Simulated GPU tests are not hardware certification | Unit 005 (spec §5–§6) |
| O-G2 | **Shared namespace.** The supported managed multi-user deployment uses one operator-provisioned canonical GPU lock namespace. The storage admission authority uses a canonical namespace shared by every participating ledger on the same storage pool. Independent or wrongly configured namespaces defeat coordination. No protection is claimed against unrelated applications or deliberately non-participating processes. Unit 005 verifies the supported configuration with separate OS users | Unit 005 V09–V11; runbook §3 |
| O-G3 | **Timeout robustness.** Round A failure evidence is preserved (`evidence/009-004-completion/roundA-*.txt`). The wall-time tests are reviewed for timing sensitivity; where practical, explicit synchronization and worker readiness barriers replace short timing margins. Production timeout semantics are not changed to make tests pass | **Closed in Unit 005-A**: B-T01–B-T11 (injected clock, barriers, one real-clock test); the five margin tests retired under C-A3 with old-to-new traceability (005-A report §16); evidence preserved |
| O-G4 | **Process signalling.** The residual macOS signalling race (no pidfd; 1 s start-token resolution) is an engineering-environment limitation. Linux pidfd ownership and signalling are validated on the target host | Unit 005 V13 |
| O-G5 | **Scientific input integrity.** Every scientific input consumed by MIL is bound, and the extraction source cannot be bypassed through verification-to-consumption races | Residual **closed in Unit 005-A** (`infrastructure/source_binding.py`; A01–A10). Linux contract (C-A1, spec 009-005 §13): replacement isolated, in-place writes detected before commit/finalization, prevented for researchers by the required protected source namespace; Linux acceptance L01–L07 in Unit 005-C |
| O-G6 | **Evidence retention.** The `a680a938…` baseline is accepted as evidence from 2026-12-03 on. It is not a reconstruction of the lost Unit 001 baseline. The explanation of the historical `cohort.yaml` discrepancy stays qualified, because the exact working draft cannot be recovered. The smoke pipeline is not rerun and historical evidence is not reconstructed | Verification record §1–§3 |

**Unit 005-B decisions (TASK-009-005-B §2, 2026-12-04)**

| # | Decision |
|---|---|
| Q-V5 | The proposed H1 tolerance bounds are preserved. An exceeded bound is a validation finding and prevents approval of the affected compatibility profile until resolved |
| Q-V6 | Cross-GPU numerical equivalence is reported. Cross-device continuation remains prohibited unless approved through a separate ADR |
| Q-V8 | Committed hardware evidence uses salted hashes and placeholders. Raw inventory and the private salt are never committed |
| Q-V9 | Driver-difference refusal is accepted on unit-test evidence. The absence of real cross-driver validation is documented |
| Q-V12 | MIG, vGPU and container-based execution are outside the Unit 005 certification scope |
| Q-V14 | Performance is measured without arbitrary acceptance thresholds. Unexpected performance or resource behaviour is investigated |
| Q-V15 | The fresh-process-per-job architecture is kept. Reusable workers are deferred until real performance measurements justify a separate proposal |
| Q-V16 | WSI sources must reside on supported local filesystems. Remote source support is revisited in SPEC-010 |
| Q-V17 | Power-loss durability remains a documented limitation |

**Priority-change decisions (SPEC-010 review, 2026-12-06)**

| # | Decision |
|---|---|
| P-1 | Commit `c8aa285` is accepted as the current published baseline |
| P-2 | Units 005-B and 005-C are **deferred until the researcher deployment phase**. AGDX inventory is not a prerequisite for SPEC-010 or SPEC-011 development |
| P-3 | **F-B7** (hardware-harness GPU selection ignores `CUDA_VISIBLE_DEVICES`, campaign UUIDs and busy GPUs; report 009-005-B §6) is a **mandatory correction before hardware certification**. It is not resolved during SPEC-010 unless it directly blocks a required framework contract (assessed: it does not; report 010 §13) |
| P-4 | G9-GPU-VALIDATION remains **PENDING**. Deferral certifies nothing |

**Commit of record (2026-12-04).** The review asked for one local commit, *"SPEC-009: implement multi-worker orchestration and completion safeguards"*. On consolidation, Unit 004 was found already committed by the owner as `151304a` (*"Added infra specs"*, 2026-12-04) and pushed to `origin/main`.
- The content of `151304a` passed the consolidation checks (Unit 004 report §15.2).
- No history was rewritten and no force-push was made.
- The requested commit message could not be applied without rewriting a published commit.
- Q-V13 asks the reviewer to accept `151304a` as the Unit 004 commit of record.

**Evidence retention (2026-12-03).**
- The lost Unit 001 smoke listing is an evidence-retention gap. The partial evidence that remains is not equivalent to the original comparison.
- The durable baseline is `a680a938…`; its record is `.claude/reports/009-verification-record.md`.
- Gate evidence never depends only on scratchpads.

**Rules**
- No unit starts before its predecessor's gate is approved, and no gate is self-approved.
- Multi-GPU execution stays **NO-GO** until all six gates are approved.
- Approving a gate does not authorize any WSI download, cohort extraction, C2 resume or Phase D work. Each of those needs its own SPEC-008 authorization.

## 13. Validation vocabulary

Every report under this specification uses exactly these statuses:

- **PASS:** executed, and behaved as required.
- **FAIL:** executed, and violated a requirement.
- **NOT IMPLEMENTED:** the capability or test does not exist yet.
- **BLOCKED BY HARDWARE:** needs NVIDIA hardware, was not executed, and is never counted as passed.

Every test count is reported together with its environment (OS, devices, and which opt-in variables were set).

## 14. Constraints and governance

- **C2 resume (review decision Q7).** Phase C2 stays paused. Before any future resume, the approved code revision and the transitive implementation dependencies it executes (including `infrastructure/`, `plugins/` and `application/` code) must be explicitly bound. The current binding does not pin them.
- The SPEC-008 protocol values, the C2 binding (`c2-binding.json`, SHA-256 `14fd2818…3039`) and every file it lists are not modified.
- C2 stays paused and Phase D unstarted unless separately authorized.
- No WSI download, cohort extraction or real training is part of this specification. Tests use synthetic fixtures; opt-in checks of existing artifacts are read-only.
- No dependency on Redis, Celery, Kubernetes, Slurm or a network filesystem.
- All governance artifacts live under `.claude/`. No commit or push without explicit authorization.
- The single-writer assumption is stated in the docstring of `infrastructure/embedding_store.py` ("There is no lock: concurrent writers to one store are unsupported"), not in SPEC-005, whose §8 and §12 are silent on concurrency. Unit 001 replaces that docstring statement with the enforced lock contract. SPEC-005 is not edited; SPEC-009 §7 extends it once G9-STORAGE is approved.

## 15. Deliverables

| Unit | Report |
|---|---|
| — | `.claude/reports/009-multi-gpu-readiness-report.md` (done) |
| 001 | `.claude/reports/009-001-storage-and-concurrency-safety.md` |
| 002 | `.claude/reports/009-002-identity-and-compatibility.md` |
| 003 | `.claude/reports/009-003-numerical-reproducibility.md` |
| 004 | `.claude/reports/009-004-multi-worker-orchestration.md` |
| 005 | `.claude/reports/009-005-linux-multi-gpu-validation.md` |

Each unit's TASK is written only after the previous gate is approved: `.claude/prompts/009-00N-*.md`.

## 16. Definition of done

- All six gates are approved.
- Every readiness-matrix item is PASS, or has been explicitly accepted by the reviewer as out of scope.
- No BLOCKED BY HARDWARE item remains in the scope of Unit 005.
- Every v1 artifact still verifies unchanged.
- The multi-GPU run procedure is documented for operators.

## 17. Review decisions on the open questions (2026-11-29)

| # | Decision | Applies to |
|---|---|---|
| Q1 | ADR naming 009A/B/C approved | — |
| Q2 | Lock contention fails fast with typed errors. Retry policies belong to future orchestration | Unit 001 |
| Q3 | Existing partial or corrupt checkpoints are never moved, deleted, replaced or repaired automatically. They are preserved, and a typed integrity error is raised. Recovery requires explicit authorization | Unit 001 |
| Q4 | Abandoned document temporaries are reported, without automatic cleanup | Unit 001 |
| Q5 | Concurrent reuse of a finalized store may return BUSY | Unit 001 |
| Q6 | Readers stay lock-free and do not monitor worker liveness | Unit 001 |
| Q7 | C2 stays paused. Before any resume, bind the approved code revision and its relevant transitive implementation dependencies | §14 |
| Q8 | Linux validation is deferred to Unit 005. Local macOS validation does not certify Linux behaviour | Units 001, 005 |
| Q9 | Driver versions are recorded in provenance, **and** equivalent driver versions are required in the initial CUDA compatibility profile. Relaxing that needs measured evidence and explicit approval | ADR-009A, Unit 002 |
| Q10 | Bind the exact GPU model and the compute capability | ADR-009A, Unit 002 |
| Q11 | CPU and MPS compatibility profiles are defined during the Unit 002 architecture review | ADR-009A, Unit 002 |
| Q12 | Deterministic algorithms are required for the new CUDA UNI execution contract. The performance impact is measured in Unit 005 | ADR-009B, Units 003, 005 |
| Q13 | Fail closed if the effective numerical settings violate the approved contract | ADR-009B, Unit 003 |
| Q14 | NVIDIA server details are pending. They do not block Unit 001 | Unit 005 |

## 18. Technical debt and operational risk register

| ID | Kind | Description | Owner / plan |
|---|---|---|---|
| TD-1 | Technical debt | `infrastructure/cohort_sources._write_bytes_once` (SPEC-008 split and reconciliation CSVs) checks and then replaces. Two concurrent writers with different bytes could both appear to succeed. Only owner-run cohort builds write these files | Tracked only. **SPEC-008 is not modified.** A fix needs a separate SPEC-008-scoped authorization |
| R-1 | Operational risk | Disk exhaustion while writing rows into a sparse, memory-mapped `embeddings.npy` can raise `SIGBUS` (a process crash, recoverable by resume) instead of a typed error | Mitigated by the Unit 004 disk preflight and monitoring (S-6) |
| R-2 | Operational risk | Disk exhaustion in other write paths raises `StorageIOError` (`ENOSPC`) and stops the worker. Repeated exhaustion stalls a multi-worker run | Unit 004 preflight and monitoring; operator runbook |
| R-3 | Operational risk | Power-loss durability is a design property (sync order), not a tested one (S-8) | Optional power-loss testing on Linux in Unit 005; otherwise stays a stated limitation |

## 19. Roadmap after SPEC-009

See `.claude/architecture/project-roadmap.md`:
- SurGen stays the historical baseline, and full SurGen retraining is not planned.
- The next proposed milestone is multi-tissue dataset onboarding (lung, kidney, breast and prostate) for disease-specific models trained with AGDX. It needs its own future specification.
- A future product requirement (recorded 2026-12-03) is independent research projects without source-code changes: a project template, `make validate`, `make train`, and multi-researcher submission to the shared GPU infrastructure. The proposed milestones are SPEC-010 (Multi-Tissue Dataset Onboarding) and SPEC-011 (Researcher Experience and Project SDK). The Makefile is a thin operational interface only.
- Nothing in SPEC-009 implements either.
