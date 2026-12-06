# SPEC-009 Unit 005 — Linux and Multi-GPU Validation

**Status:** **Unit 005-A APPROVED (2026-12-04; commit `d5f6f75`).** Unit 005-B **Tier 1 inventory AUTHORIZED** (TASK-009-005-B); 005-B deployment and Tier 2 runtime inventory **not authorized**; Unit 005-C (hardware certification) **not authorized**. Q-V5, Q-V6, Q-V8, Q-V9, Q-V12, Q-V14 … Q-V17 decided (§11.0b). Repository consolidation APPROVED; inventory review decisions 1–10 (2026-12-06) applied in the 005-B report §0, the runbook and Tier 1 script v2; 005-B WAITING FOR OPERATOR INVENTORY. Hardware execution and real-UNI execution have not happened. Gate G9-GPU-VALIDATION is **PENDING**.
**Unit 005-A report:** `.claude/reports/009-005-A-implementation-report.md` (TASK-009-005-A).
**Unit 005-B report:** `.claude/reports/009-005-B-inventory-report.md` (TASK-009-005-B; Tier 1 inventory and deployment readiness).
**Parent:** SPEC-009 §10, Unit 005 (all CUDA items; conditions S-1, S-8, I-1, I-2, N-1 … N-3, N-7, O-G1 … O-G5)
**Depends on:** Units 001–004. G9-ORCHESTRATION was approved with conditions on 2026-12-04.
**Task:** `.claude/prompts/009-005-linux-multi-gpu-validation.md` (TASK-009-005)
**Companion documents** (proposed, planning only):
- `.claude/architecture/009-005-hardware-inventory-checklist.md`: the read-only inventory commands (§3);
- `.claude/architecture/009-agdx-deployment-runbook.md`: the proposed AGDX installation and validation runbook (§9).

**What this document does not authorize**
- Any execution on NVIDIA hardware, provisioning or modification of a server, or production CUDA (N-6).
- Downloading a checkpoint or WSI; any real-cohort extraction or training; SurGen retraining.
- A new relaxed numerical policy, DDP or distributed MIL training.
- Any change to SPEC-008, the C2-bound files or the default identity version (still 1).

## 1. Purpose

Units 001–004 were accepted on a macOS M4 Pro (CPU and MPS) engineering host. Everything that depends on NVIDIA hardware, Linux kernel behaviour or several OS users stayed **BLOCKED BY HARDWARE**, or was validated only with simulated GPUs. Unit 005 turns those definitions into executed evidence on the real target host, so that G9-GPU-VALIDATION can be decided.

**Unit 005 is validation, not new capability.** Its code changes are limited to (all done in 005-A):
- the executable hardware test bodies that replaced the `pytest.skip("defined for Unit 005 …")` placeholders, with their harness (`tests/hardware_support.py`, `tests/hardware_scenarios.py`);
- the test harness hardening that O-G3 requires (§6.4), plus an optional injectable `clock` on `bootstrap.build_supervisor`;
- measurement tooling;
- the O-G5 residual fix (Q-V10, approved; §13);
- the campaign binding of the authorization registry (Q-V2; §14), inactive until approved.

**Unit split (TASK-009-005-A §1).** 005-A: local safeguards and the executable suite (engineering host). 005-B: inventory and execution on the target host. 005-C: progressive stages beyond the first host session. Only 005-A is authorized.

No production behaviour, policy, identity or numerical contract changes in Unit 005.

## 2. Target environment and supported configurations

**Nothing is assumed about AGDX** (Q-O1). In particular, it is **not** assumed to be one host with 16 GPUs. The inventory (§3) establishes the facts before any test is scheduled.

| Configuration | Status |
|---|---|
| One Linux host, *N* ≥ 1 NVIDIA GPUs, local POSIX filesystem (ext4 or xfs) for ledgers, stores, checkpoints and lock namespaces | **Supported target** |
| Heterogeneous GPU models on that host | Supported; jobs constrained by model (`--accelerator-model`) |
| Several OS users on that host, using one operator-provisioned shared device-lock namespace | **Supported** (O-C4 / O-G2), to be validated here |
| Several nodes (a cluster, or AGDX as several hosts) | **Unsupported.** Each host would be an independent installation with its own namespaces. There is no cross-host coordination, and nothing may be shared between hosts through a network filesystem |
| Ledger, stores, checkpoints or lock namespaces on NFS, CIFS, Lustre, GPFS, BeeGFS or FUSE | **Unsupported**; refused by `infrastructure/filesystems.py` (network types and unknown types) |
| WSI sources on network storage (read-only) | **Unsupported** (Q-V16, decided 2026-12-04). WSI sources must reside on supported local filesystems. Source re-checks rely on `ctime`/inode semantics, which network filesystems weaken. Remote source support is revisited in SPEC-010 |
| MIG partitions (`MIG-…` UUIDs), vGPU | **Outside the Unit 005 certification scope** (Q-V12, decided 2026-12-04). Inventory, UUID matching and profiles were designed for whole GPUs; the inventory records MIG/vGPU state only |
| Container-based execution (supervisor or workers inside containers) | **Outside the Unit 005 certification scope** (Q-V12) |
| Supervisor and workers in different PID namespaces (for example separate containers sharing one lock directory) | **Unsupported.** Start tokens and pidfd verification assume one PID namespace. `flock` would still coordinate, but ownership verification for signalling would not |
| Coordination with applications that are not pathology-ai, or with deliberately non-participating processes | **Not claimed** (O-G2). Allocation locks are advisory |
| A scheduler (Slurm, Kubernetes) on the host | **Not integrated.** If one exists, Unit 005 runs inside one allocation that grants whole GPUs to the validation user(s). The scheduler is recorded but not used (SPEC-009 §3) |

## 3. Hardware inventory and deployment prerequisites

The full command list is in `.claude/architecture/009-005-hardware-inventory-checklist.md`. It is read-only and has two tiers:

- **Tier 1 (no GPU context).** OS and tools only: `/etc/os-release`, `uname`, `lscpu`, `free`, `nvidia-smi` queries, `nvidia-smi topo -m`, `df -T`, `lsblk`, `findmnt`, group and permission listings, scheduler and container probes. It creates nothing and changes nothing. It may run as soon as the host owner allows read-only access.
- **Tier 2 (creates a CUDA context).** A single Python probe that reports `torch.__version__`, `torch.version.cuda`, `torch.backends.cudnn.version()`, device properties and compute capabilities. It needs the project environment installed (runbook §2), and it briefly allocates GPU memory. It is therefore part of the authorized validation session, not of planning.

**Facts the inventory must establish.** Each fact is recorded in the Unit 005 report, with redaction under §10.

| # | Fact | Why it matters |
|---|---|---|
| F1 | Linux distribution, kernel version, `pidfd_open` support (kernel ≥ 5.3), `boot_id` | O-G4 pidfd signalling; start tokens |
| F2 | CPU architecture (x86_64 or aarch64), cores, NUMA nodes, host RAM | Worker count, host-memory budget (≈ 4 GB per UNI worker, estimated) |
| F3 | GPU count, exact model, UUID, PCI bus id, compute capability, memory, ECC, MIG mode, compute mode, persistence mode | Slots, profiles (Q10), placement, MIG exclusion |
| F4 | NVIDIA driver version | Profiles (Q9); equivalent drivers required |
| F5 | CUDA runtime and cuDNN as seen **by the locked torch wheel** (not only `nvcc`) | Profile fields; reproducibility |
| F6 | PyTorch compatibility: the locked `torch==2.14.1` wheel's CUDA build vs the driver's maximum supported CUDA | Install feasibility |
| F7 | GPU topology and interconnect (`nvidia-smi topo -m`, NVLink status) | Informational only. Workers are independent, with no peer-to-peer traffic; recorded for scaling interpretation |
| F8 | Local storage: devices, capacity, filesystem types, mount options; candidate validation directory | S-1 Linux certification on ext4/xfs; admission reserves |
| F9 | Network-mounted storage present on the host | Must be excluded from every run root and namespace |
| F10 | Existing GPU workloads (`--query-compute-apps`) and their owners | Free GPUs only; no exclusivity claimed against other applications |
| F11 | Scheduler or container runtime present | Records how the GPUs are granted (§2) |
| F12 | OS users and groups available for testing (at least two unprivileged accounts in one group) | O-G2 multi-user validation |
| F13 | Operator-provisioned shared device-lock namespace: path, owner, group, mode (`2770`), on a local filesystem | O-C4 / O-G2 |
| F14 | The storage pools (filesystem `st_dev`) used by run roots, and confirmation that every participating ledger on a pool uses the same namespace from F13 | O-C5 / O-G2 |
| F15 | `ulimit -n`, `pid_max`, time synchronization | Lock descriptors per worker; start-token stability |

**Go / no-go for scheduling the hardware matrix (inventory exit criteria)**
- At least one whole (non-MIG) NVIDIA GPU, free of other workloads for the session.
- A local ext4 or xfs directory with free space ≥ the estimate in §8, plus the reserve.
- A driver that supports the CUDA build of the locked torch wheel.
- For O-G2: two OS accounts and the shared namespace provisioned by the operator.
- The multi-GPU rows of the matrix are scheduled only up to the free, identical GPUs actually available. Rows beyond that stay **BLOCKED BY HARDWARE** and are never reported as passed.

## 4. Hardware equivalence vs verified runtime settings

Unit 005 reports these two things separately and never lets one stand for the other (I-7, I-8, N-3).

| Concept | What establishes it | What it does **not** establish |
|---|---|---|
| **Verified runtime settings** | An `enforced` `strict-fp32@1` numerics profile, produced only by an active `NumericalContext` attestation whose flags were read back (ADR-009B). Plus `CUBLAS_WORKSPACE_CONFIG` present at interpreter start, `NVIDIA_TF32_OVERRIDE=0`, and the SDPA math backend | That the hardware computes identical bits. It attests settings only (N-3) |
| **Computational compatibility** (`exact@2`) | Equal execution-profile digests: device kind, exact GPU model, compute capability, driver, CUDA, cuDNN, cuBLAS, torch, and the enforced settings | Bitwise numerical equality (I-8) |
| **Hardware equivalence (measured)** | H4 / G2: the same inputs on two GPUs with equal profiles, outputs compared bitwise and reported | Anything about GPUs or profiles that were not measured. A single measurement does not authorize cross-device continuation (N-7, Q-N7) |

**No relaxed numerical compatibility policy is introduced.** If H4 finds bitwise equality, Unit 005 reports it. Any policy that relies on it, such as cross-device continuation, needs a separate architecture decision (Q-V6, decided 2026-12-04: cross-GPU numerical equivalence is **reported**; cross-device continuation remains **prohibited** unless approved through a separate ADR). If H4 finds a difference, it is reported as a finding, and `exact@2` keeps protecting dataset mixing through the profile.

## 5. Inventory of the 17 currently blocked hardware tests

These are the 17 `BLOCKED BY HARDWARE` skips of every full-suite run since Unit 004 (`evidence/009-004-completion/roundB-final-default.txt`). Each runs only where the hardware exists. H1–H8 and G1–G16 also require a registry authorization named by `PATHOLOGY_AI_HW_VALIDATION_AUTHORIZATION`.

| # | Test (file :: function) | Origin | Needs | Expected result | Acceptance | Kind |
|---|---|---|---|---|---|---|
| B01 | `unit/test_torch_encoders.py :: test_cuda_inference_matches_cpu_within_tolerance` | SPEC-006 AC-012; SPEC-009 §10 Unit 005 acceptance | 1 GPU; the synthetic fixture checkpoint (not UNI) | The CUDA output of the fixture encoder equals CPU within `atol=1e-4`; peak device bytes > 0 | Pass, **or** a documented re-expression if Q-N6 refuses this v1 CUDA path (Q-V3) | tolerance |
| B02 | `integration/test_identity_v2_hardware.py :: test_real_cuda_profile_is_completely_observed` | Unit 002 T16; I-1, I-2 | 1 GPU | The observed CUDA profile is complete (model, capability, CUDA, cuDNN, cuBLAS, driver). The physical UUID is present. The observed (unenforced) profile is refused by `require_qualified` | Pass | behaviour |
| B03 | `… :: test_two_identical_gpus_share_one_profile` | Unit 002 acceptance; ADR-009A; Q9, Q10 | 2 GPUs **of one model** | Equal profiles, distinct physical UUIDs | Pass. *Harness gap:* it skips when *any* visible GPU differs. Run it with `CUDA_VISIBLE_DEVICES` set to an identical pair (§6.3) | behaviour |
| B04 | `… :: test_different_gpu_models_never_share_a_profile` | ADR-009A; Q10; `exact@2` | 2 GPUs **of different models** | Different profile digests | Pass, or BLOCKED BY HARDWARE if the host is homogeneous (Q-V4) | behaviour |
| B05 | `integration/test_numerics_hardware.py :: test_h1_uni_cuda_strict_matches_cpu_within_tolerance` | Unit 003 H1; N-1, N-2 | 1 GPU; **real UNI checkpoint** (§7) | Per row: relative L2 ≤ 1e-5 (median) and ≤ 1e-4 (max); cosine ≥ 0.99999. The TF32 deviation is reported alongside | Within the proposed bounds. Calibration needs approval; no relaxation (Q-V5) | tolerance |
| B06 | `… :: test_h2_repeated_uni_extraction_same_gpu_is_bitwise` | H2; N-1 | 1 GPU; real UNI | Two strict extractions on `cuda:0`: equal content digests | Bitwise | bitwise |
| B07 | `… :: test_h3_repeated_mil_training_same_gpu_is_bitwise` | H3; N-1 | 1 GPU | Two strict v2 MIL trainings: equal `weights.bin` SHA-256 and predictions | Bitwise | bitwise |
| B08 | `… :: test_h4_equivalent_gpus_are_measured_not_assumed` | H4; I-8; Q-N7 | 2 GPUs of one model and profile | UNI and MIL on GPU *a* vs *b*: bitwise equality **reported** | Executed and reported. Either outcome is acceptable; never assumed | measured |
| B09 | `… :: test_h5_cuda_rng_isolation_and_unrelated_devices` | H5; R1–R4 on CUDA | 1 GPU (2 for the "unrelated device" part) | Solo, interleaved and disturbed runs give identical weights. External CPU and CUDA RNG states are restored. `cuda:j` is never reseeded | Bitwise | bitwise |
| B10 | `… :: test_h6_deterministic_preflight_on_a_real_context` | H6; P1, P2; G7 | 1 GPU | Fresh worker without, with an invalid, or with a changed `CUBLAS_WORKSPACE_CONFIG`: `NUMERICAL_PREFLIGHT`. A nondeterministic op: `NONDETERMINISTIC_OPERATION`. No fallback | Typed errors as specified | behaviour |
| B11 | `… :: test_h7_sigkill_during_strict_cuda_extraction_resumes_bitwise` | H7; Unit 001 K1 on CUDA | 1 GPU; real UNI | SIGKILL mid-store, resume on the **same UUID**: content digest equals the uninterrupted run | Bitwise | bitwise |
| B12 | `… :: test_h8_performance_of_strict_and_deterministic_execution` | H8; Q-N8; Q12 | 1 GPU; real UNI | Throughput, peak VRAM and host memory: strict + deterministic + SDPA-math vs default (TF32, benchmark) | Measured, no threshold | measurement |
| B13 | `integration/test_orchestration_hardware.py :: test_g1_…same_gpu_sigkill_resume` | Unit 004 §11.2 (1 GPU) | 1 GPU | `pathology-ai-orchestrate` strict extraction + MIL. SIGKILL resume on the same UUID with an identical digest. Throughput and worker start-up baseline (Q-O2) | Pass + measurements | behaviour |
| B14 | `… :: test_g2_parallel_slides_…cross_gpu_equality_is_measured` | §11.2 (2 GPUs); H4 | 2 GPUs | Independent slides on 2 GPUs. Each worker verifies its UUID. The same slide on both GPUs is compared and reported | Pass + report | behaviour |
| B15 | `… :: test_g4_admission_control_under_contention_…` | §11.2 (4 GPUs); S-6 | 4 GPUs | Reserve sized to admit fewer jobs than GPUs: no overcommit. MIL waits for verified stores | Pass | behaviour |
| B16 | `… :: test_g8_scheduler_fairness_and_supervisor_restart_mid_run` | §11.2 (8 GPUs) | 8 GPUs | Supervisor SIGKILL mid-run. Restart adopts live workers; no GPU reused while its worker lives. No lost or duplicated artifacts | Pass | behaviour |
| B17 | `… :: test_g16_full_host_throughput_disk_pressure_and_failure_injection` | §11.2 (16 GPUs) | 16 GPUs | Disk-pressure admission and `STORAGE_CAPACITY` stops. SIGKILL, SIGBUS and OOM injection at scale. OOM terminal, with no batch or numerics change | Pass, or BLOCKED BY HARDWARE if fewer than 16 GPUs | behaviour |

**Not among the 17, but also required here**
- **S-1 Linux certification:** the whole suite plus the `stress` and `hardkill` markers on local ext4 or xfs. On macOS these pass; Linux has never run them.
- **O-G2 / O-G4:** multi-user and pidfd behaviour. There are no executable tests yet; they are new (V-series, §6).

## 6. Complete hardware validation matrix

### 6.1 Coverage of the required validation areas

| Area (TASK §4.2) | Covered by | New test needed |
|---|---|---|
| CUDA device validation | B02, B13 (worker UUID check), V01 | V01: `DEVICE_ASSIGNMENT_MISMATCH` on a deliberately wrong `CUDA_VISIBLE_DEVICES`; quarantine |
| Strict FP32 enforcement | B05, V02 | V02: inside a real CUDA `NumericalContext`, every §4.2 flag (ADR-009B) is read back as targeted. Attestation gives `enforced`. A conflicting external setter is a sticky violation (N4 on CUDA) |
| TF32 disabled and verified | B05 (TF32 deviation reported), V03 | V03: a TF32-sensitive matmul and conv probe (inputs with low-order mantissa bits) equals an FP64 reference within the FP32 bound under strict, and differs measurably with TF32 allowed. Settings read back. `NVIDIA_TF32_OVERRIDE=0` present in the worker |
| Deterministic CUDA preflight | B10 | — |
| Accelerator RNG isolation | B09 | — |
| Real UNI inference | B05, B06, B11, B12 (workload in §7) | — |
| Repeated extraction reproducibility | B06, B11 | — |
| Repeated MIL training reproducibility | B07 | — |
| Compatibility across equivalent GPUs | B03, B08, B14 | — |
| Rejection of incompatible profiles | B04, V04 | V04: a v2 store from model A cannot be mixed with model B's under `exact@2` (`EMBEDDING_INCOMPATIBLE`). A CPU or MPS store cannot be mixed with CUDA. Needs heterogeneous GPUs for the A/B part; the CPU/CUDA part runs on any GPU host |
| Duplicate MIL experiment detection | V05 | V05: the same MIL experiment submitted under two generations or two ledgers, dispatched concurrently on two identical GPUs. Exactly one trains (`EXPERIMENT_BUSY` for the other), and the later one reuses the published checkpoint. One checkpoint exists |
| Worker termination and recovery | B11, B13, V06 | V06: cooperative SIGTERM on a CUDA extraction at a chunk boundary, then resume by the next generation. Forced kill after grace; the GPU lock is freed only when the worker has exited |
| Same-physical-device continuation | B11, B13, V07 | V07: a partial store authored on GPU *a*, with only GPU *b* managed: `BLOCKED (pinned-device-unavailable)`, never dispatched to *b*. With *a* back: resumes and is bitwise equal |
| Supervisor crash and reconciliation | B16, V08 | V08: the B16 scenario at 2 GPUs, so it does not depend on an 8-GPU host |
| GPU allocation across ledgers and OS users | V09, V10 | V09: two OS users, one shared namespace (`2770`, setgid group), two ledgers, one GPU: serialized, `device-busy-elsewhere`, never concurrent. V10: negative documentation, each user in `private` mode on the same GPU. The runs are *not* coordinated, which demonstrates the O-G2 warning; no claim beyond that |
| Storage admission across ledgers | V11 | V11: two OS users, shared namespace, one filesystem. Pool owned by ledger A: B gets `storage-pool-owned-elsewhere` while A's workers write; B takes over after. Lock-file modes stay `0660` in the namespace group |
| Timeout and cancellation under load | V12 | V12: all GPUs busy plus host load. Wall-time expiry and user cancel on CUDA workers, using the O-G3 barrier harness (§6.4): timeout vs user cancel distinguished; SIGKILL after grace; resources follow termination |
| Linux pidfd signalling (O-G4) | V13 | V13: on Linux the supervisor uses pidfd. PID-reuse simulation: an attempt whose pid was reused by an unrelated process gives `ownership-unknown` and no signal. Records the method actually used (pidfd vs start-token) |
| Linux certification (S-1) | V14 | V14: full suite + `stress` (`PATHOLOGY_AI_STRESS_TRIALS=100`) + `hardkill` on ext4 or xfs, CPU only (no GPU required) |
| O-G5 residual (source path swap) | A01–A10 (005-A, any host), V15 (target) | Fix approved (Q-V10) and implemented (§13). V15 re-runs the swap, symlink and in-place cases with the Linux descriptor binding on the target filesystem |

### 6.2 Acceptance rules

- **PASS** is used only for executed tests that behaved as required (SPEC-009 §13). BLOCKED BY HARDWARE is never counted as passed.
- Every bitwise item is compared by SHA-256 or content digest and recorded. Tolerance items record the full distribution (median, max, cosine), not only pass/fail.
- Every test count is reported with its environment: OS, kernel, GPU models and UUIDs (redacted per §10), driver, CUDA, cuDNN, torch, and the opt-in variables set.
- No acceptance criterion may be weakened to make a test pass. A failing criterion is a finding for the reviewer.

### 6.3 Harness changes the matrix needs (tests only)

- **B03/B04 selection.** Choose an identical pair, or a differing pair, among the visible GPUs instead of requiring all visible GPUs to match. This changes test logic only.
- **H1–H8 and G1–G16 bodies.** Replace the `pytest.skip("defined for Unit 005 …")` placeholders with executable bodies. Each test still calls the registry authorization check first.
- **Multi-user tests (V09–V11)** need two OS accounts. They run as an operator-driven script that invokes `pathology-ai-orchestrate` under each account (`sudo -u` or two login sessions). Evidence is collected from both ledgers.

### 6.4 O-G3: timing-robust wall-time tests (design)

**Finding (review of `tests/integration/test_orchestration_completion.py`).** The five O-C2 tests depend on wall-clock margins:

| Test | Timing assumption | Sensitivity |
|---|---|---|
| `test_oc2_wall_time_is_a_failure_distinct_from_cancellation` | Worker start-up + first commit < 8 s **and** the run (`slow:1.5` per chunk) still running at 8 s | Two-sided window |
| `…worker_ignoring_sigterm_is_killed…` | Start-up + first commit < 8 s (otherwise a cooperative stop, not a forced kill; seen in Round A) | One-sided |
| `…timeout_after_publication_keeps_the_valid_artifact` | Start-up + full run < 14 s | One-sided |
| `…persisted_deadline_survives_a_supervisor_restart` | The worker is still running at deadline + 0.5 s | One-sided |
| `…timeout_never_signals_a_process_of_unverifiable_ownership` | The worker is alive after the deadline and 1 s of steps | One-sided |

**Proposed hardening** (test-only; the production timeout semantics are unchanged):
1. **Controllable clock.** `SupervisorConfig.clock` already exists. In-process tests pass a test clock, and the deadline is crossed by advancing it **after** a readiness barrier, never by sleeping.
2. **Barrier faults in the test worker** (`tests/orchestration_worker.py`): `hold-after-commit:N` and `hold-after-finalize` block on a release file in the attempt directory and write a `held` progress line. The test waits for `held` (the worker is ready and at a known point), advances the clock or releases.
3. **Orphan tests** (where the supervisor is a subprocess): keep the worker held at a barrier until the restarted in-process supervisor has acted, instead of relying on `slow:1.5`.
4. **Round A evidence stays as committed.** The barrier versions are added next to the margin versions; the margin versions are retired only with the reviewer's approval (Q-V11).

The real-time path still needs one test that uses no injected clock. That test keeps a generous margin and asserts only ordering, not latency.

## 7. Real-UNI validation workload (minimal; authorization required)

| Item | Specification |
|---|---|
| Checkpoint | UNI `pytorch_model.bin`, Hugging Face `MahmoodLab/UNI` at revision `b55a5ec`, 1,213,527,781 bytes, the SHA-256 pinned in `plugins/models/uni.py`. Model id `uni`, version `mass100k.b55a5ec` |
| License and access | CC-BY-NC-ND-4.0, gated, non-commercial academic research only, no redistribution. The operator downloading it must hold accepted gated access in their own name. The weights stay on the validation host under the operator's account (`PATHOLOGY_AI_CHECKPOINTS`, mode `0640` or stricter); they are never committed, copied to evidence or shared between hosts outside the license |
| Download | **Not during planning.** It happens during the authorized session, by the operator, verified against the pinned SHA-256 before use (runbook §5) |
| Inputs, tier A (default) | **Synthetic tiles only**, generated deterministically in the test (fixed seed; 224 × 224 RGB uint8; mixed texture and flat content so that TF32 effects are visible). **No WSI.** This is what H1/H2/H5 already specify |
| Inputs, tier B (default) | Synthetic slides from the existing test generators for the orchestration paths (B11, B13–B17) |
| Inputs, tier C (optional) | At most **2 real slides**: the reader-conformance fixtures F-SVS-01 (CC0) and F-CZI-01 (CC-BY-4.0; from the SurGen archive, approved **exclusively as an engineering fixture**, C-A2), **≤ 256 patches each** (the smoke cap), subject to license, checksum and campaign authorization (Q-V7). No other SurGen or cohort slide; no label; no SurGen artifact read or modified; independent engineering output roots |
| Maximum size | Tier A: ≤ 1,024 tiles per run. Tier C: 2 slides × 256 patches. Repeats: H2 ×2, H7 ×2 (killed + uninterrupted), H8 ≤ 3 per mode |
| Storage | Checkpoint 1.21 GB. Stores ≈ 4.1 KB per patch (`1024 × 4 + 48` bytes per row), so 1,024 tiles ≈ 4.2 MB per run, and under 50 MB for the whole H-series. Evidence summaries under 50 MB |
| Compute (estimate) | ViT-L/16 at 224 px ≈ 120 GFLOP per patch (forward). Strict FP32 without TF32, with the SDPA math backend, on an A100-class GPU: roughly 8–15 ms per patch; H100-class: roughly 3–6 ms. On the M4 Pro (MPS) the smoke run measured 28.5 ms per patch. **These are planning estimates; H8 measures them** |
| Peak VRAM (estimate) | Weights 1.2 GB + activations at batch 32: roughly 4–8 GB per worker; measured in H8 |
| Authorization | (1) An entry in `projects/spec009/hardware-validation-authorizations.yaml` (`purpose: engineering-hardware-validation`, `device_kinds: [cuda]`), committed by an approved architecture decision. (2) The owner's written authorization for the session, naming the host, date window, operator and tiers. (3) For tier C, the separate data-transfer authorization |
| Numerical comparison | **Bitwise:** H2, H3, H5, H7 (SHA-256 or content digest; same GPU, same profile). **Tolerance:** H1 only, CUDA strict vs CPU on identical tiles. Per-row relative L2 and cosine against the proposed bounds, with the full distribution recorded and TF32-allowed reported alongside. **Measured:** H4 cross-GPU. The proposed H1 bounds are preserved (Q-V5, decided 2026-12-04). An exceeded bound is a validation finding, never auto-calibrated, and prevents approval of the affected compatibility profile until resolved |
| Artifact retention | Stores, checkpoints and ledgers from validation are engineering artifacts that carry the engineering-validation limitation. They stay on the host under the run root until the reviewer closes G9-GPU-VALIDATION, and are then deleted by the operator under a recorded instruction. **Committed evidence holds only summaries:** counts, digests, distributions, timings and redacted environment. No embeddings, weights, tiles, checkpoints or WSI bytes |

## 8. Progressive GPU validation and resource estimate

**Stages:** 1, 2, 4, 8 and 16 GPUs, **subject to the identical GPUs actually free** (F3, F10). A stage that cannot run is BLOCKED BY HARDWARE.

**Workload per stage** (bounded engineering fixtures; no SurGen retraining, no DDP, no distributed MIL):
- *k* × N independent synthetic-slide extraction jobs (*k* = 4), each ≤ 1,024 patches, with real UNI under the authorization (tier B/C inputs, or synthetic slides);
- N independent synthetic-cohort MIL experiments (one GPU each, distinct seeds, so distinct identities);
- a fixed fault plan per stage: one SIGKILL; from 4 GPUs, one disk-pressure stop; from 8, one supervisor kill.

**Metrics** (per stage, from `pathology-ai-orchestrate report`, the attempt logs and sampled system counters):

| Metric | Source |
|---|---|
| Total wall time | Supervisor start to last terminal state |
| Patches per second (per GPU and aggregate) | Progress records |
| Slides per hour | Terminal extraction jobs per hour |
| GPU utilization | `nvidia-smi dmon -s um` sampled at 1 s (read-only) |
| Peak VRAM per worker | Runtime report `device_peak_bytes` |
| Host memory (peak RSS per worker, host total) | `/proc/<pid>/status` sampling; `free` |
| Disk throughput | `/proc/diskstats` deltas on the run-root device (or `iostat -x 1` if present) |
| Worker start-up overhead | Launch to `device-verified` to first chunk (attempt progress timestamps) |
| Reconciliation overhead | Duration of `reconcile` after the supervisor kill |
| Scaling efficiency | `throughput(N) / (N × throughput(1))` |
| Failure and recovery counts | Report: failure classes, retries, BUSY, incidents |

**No thresholds** (Q-N8; Q-V14, decided 2026-12-04). Performance is measured without arbitrary acceptance thresholds; unexpected performance or resource behaviour is investigated. The fresh-process-per-job architecture is kept (Q-V15); reusable workers are deferred until real measurements justify a separate proposal.

**Reconciliation with the workload declarations (TASK-009-005-B §7).** The estimate below predates the executable catalog. The declared per-test maxima in `tests/hardware_support.CATALOG` sum to 29.25 GPU-hours and 616 slides, against campaign caps of 20 GPU-hours and 160 slides in the inactive proposal. The 005-B report §8 reconciles them; the caps are not changed until the reviewer decides.

**Resource estimate** (planning; to be confirmed after the inventory)

| Resource | Estimate |
|---|---|
| GPU time | Stages 1+2+4+8+16 = 31 GPU-slots × ≈ 0.5 h ≈ **16 GPU-hours** at most. Plus H1–H8 and V-series ≈ 3–4 GPU-hours. **≈ 20 GPU-hours upper bound**; much less if the host has fewer GPUs |
| Wall clock | 1–2 working days of validation, plus installation (≈ ½ day) |
| Host RAM | ≈ 4 GB per UNI worker (torch + model staging, estimated), so ≈ 64 GB at 16 workers, plus the supervisor and page cache |
| Local disk | Environment ≈ 10 GB; checkpoint 1.2 GB; validation stores, checkpoints and ledgers < 5 GB; the S-1 stress suite < 5 GB of temporary files; **≈ 25 GB total**, plus the configured admission reserve (default 10 GiB or 5 %) |
| Network | The UNI checkpoint (1.2 GB) and Python wheels (torch CUDA wheels, several GB) during installation only |
| People | One operator with sudo for provisioning (namespace, group, two test accounts); the validation user(s); the reviewer |

## 9. Deployment runbook

The proposed AGDX installation and validation procedure is in `.claude/architecture/009-agdx-deployment-runbook.md`. It covers environment setup, dependencies, inventory, lock namespaces, storage, authorization, validation commands, failure diagnostics, safe shutdown and evidence collection. It is a proposal: it does not provision or modify the server.

## 10. Evidence and redaction

- **Persisted in the repository.** Evidence goes under `.claude/reports/evidence/009-005-*/`: run summaries, digest tables, measurement CSVs and the inventory record. Gate evidence never lives only in a scratchpad or on the remote host (O-G6 rule).
- **Redaction.** Hostnames, usernames, home paths and IP addresses are replaced with stable placeholders (`host-A`, `user-1`, `user-2`). GPU UUIDs are recorded as a salted short hash plus slot index (Q-V8, decided 2026-12-04). The full mapping stays with the operator, outside the repository.
- **Never committed.** Embeddings, weights, tiles, checkpoints, WSI bytes, tokens or credentials (for example a Hugging Face token), **raw host inventory, or the private redaction salt** (Q-V8). Only sanitized inventory is supplied for architecture review.
- **Untouched.** The smoke-E2E baseline `a680a938…` and the C2 binding `14fd2818…3039` live on the engineering host. Unit 005 re-verifies them there read-only at consolidation, and never reruns the smoke pipeline.

## 11. Open questions for architecture approval

### 11.0 Decisions approved for Unit 005-A (TASK-009-005-A §3, 2026-12-04)

| Decision | Resolution |
|---|---|
| Q-V1 | AGDX topology remains unknown. Do not assume a single host or 16 GPUs |
| Q-V2 | Prepare the engineering authorization registry entry without activating it (`projects/spec009/proposed/hwval-agdx-campaign.proposed.yaml`; §14) |
| Q-V3 | Adapt B01 to strict-FP32 v2 CUDA execution; preserve refusal of new v1 CUDA execution |
| Q-V4 | Validate heterogeneous GPUs when suitable hardware is available |
| Q-V7 | Synthetic fixtures and up to two public fixture WSIs are approved as proposed inputs, subject to license, checksum and execution authorization |
| Q-V10 | WSI input-integrity correction approved (implemented; §13) |
| Q-V11 | Deterministic timeout-test hardening approved (implemented; §6.4) |
| Q-V13 | `151304a` is the official Unit 004 commit. No history rewrite |

Resolved at the 005-A review (2026-12-04):

| Condition | Resolution |
|---|---|
| C-A1 | Linux WSI integrity contract documented precisely (§13.1); protected source namespace required for managed multi-user deployment and enforced (§13.2); Linux acceptance tests L01–L07 added to Unit 005-C (§13.4). No blocker |
| C-A2 (Q-V18) | F-CZI-01 approved exclusively as an engineering fixture; at most two real WSI fixtures (F-CZI-01, F-SVS-01); the inactive proposal binds both |
| C-A3 (Q-V19) | The five margin-based O-C2 tests are retired after equal-or-stronger coverage was shown (report §16 traceability); round A failure evidence preserved |
| C-A5 | Blocked categories separated; campaign limits enforced (§15) |

### 11.0b Decisions recorded for Unit 005-B (TASK-009-005-B §2, 2026-12-04)

The questions left open at the 005-A review (alternatives in the 005-A report §17, C-A4) are decided as follows. No earlier approved decision is reopened.

| Decision | Resolution | Consequence for Unit 005 |
|---|---|---|
| Q-V5 | Preserve the proposed H1 numerical tolerance bounds (relative L2 median ≤ 1e-5, max ≤ 1e-4; cosine ≥ 0.99999) | An exceeded bound is a validation finding (`FINDING-TOLERANCE`) and prevents approval of the affected compatibility profile until resolved. No automatic calibration |
| Q-V6 | Report cross-GPU numerical equivalence (H4 / B08, B14) | Cross-device continuation remains prohibited (`same-physical-device@1`, N-7) unless approved through a separate ADR |
| Q-V8 | Salted hashes and placeholders in committed hardware evidence | Raw inventory and the private salt are never committed; they stay with the operator |
| Q-V9 | Driver-difference refusal accepted on unit-test evidence (synthetic profiles) | The Unit 005 report states explicitly that no real cross-driver validation was performed |
| Q-V12 | MIG, vGPU and container-based execution are outside the Unit 005 certification scope | The inventory records them; GPUs in MIG mode or vGPU are not scheduled |
| Q-V14 | Performance is measured without arbitrary acceptance thresholds | Unexpected performance or resource behaviour is investigated and reported |
| Q-V15 | The fresh-process-per-job architecture is kept | Reusable workers are deferred until real performance measurements justify a separate proposal |
| Q-V16 | WSI sources must reside on supported local filesystems | Network or FUSE source paths are unsupported in Unit 005; remote source support is revisited in SPEC-010 |
| Q-V17 | Power-loss durability remains a documented limitation | No power-loss testing on a shared server |

No Q-V question remains open.

### 11.1 Original questions (planning, 2026-12-04)


| # | Question | Proposed default |
|---|---|---|
| Q-V1 | What exactly is AGDX: hosts, GPUs per host, models, OS, who operates it, and how GPUs are granted (direct login, Slurm, containers)? | Run the Tier 1 inventory first; schedule nothing until it is reviewed |
| Q-V2 | Registry authorization: one id per validation campaign (`hwval-YYYYMMDD-agdx`), approved by whom, valid for which host and dates? | One entry per campaign, naming the host placeholder and the date window; committed before the session |
| Q-V3 | B01 (SPEC-006 AC-012) exercises v1 CUDA inference with a fixture encoder. Q-N6 now refuses *new v1 CUDA extraction and training*. If the encoder-level test is refused, is AC-012 re-expressed under v2 strict numerics, or retired? | Run it first. If refused, re-express it under a strict context with the authorization (test-only change), and record AC-012 as superseded by H1 |
| Q-V4 | If the host is homogeneous, B04 and the A/B part of V04 cannot run. Accept them as BLOCKED BY HARDWARE, or use a second host? | Accept them as BLOCKED BY HARDWARE; the CPU/CUDA refusal still runs |
| Q-V5 | H1 tolerance calibration: who sets the final bounds, and from what evidence? | Report the measured distribution. Keep the proposed bounds. Any change of bound is an architecture decision; never loosened automatically |
| Q-V6 | If H4 shows bitwise equality on equivalent GPUs, is a cross-device continuation policy (relaxing `same-physical-device@1`) wanted? | Out of Unit 005 scope. Report only; a separate ADR if desired (N-7) |
| Q-V7 | Real-UNI inputs: synthetic tiles only (tier A/B), or also ≤ 2 public fixture slides (tier C)? | Tier A/B only. Tier C only with a separate transfer authorization |
| Q-V8 | Evidence redaction: may GPU UUIDs, hostnames and account names appear in committed evidence? | No. Use placeholders and salted short hashes (§10) |
| Q-V9 | Q9 requires equivalent driver versions. Two driver versions cannot be tested on one host without changing the driver. Is a driver-difference refusal shown only by unit tests (synthetic profiles) acceptable? | Yes. No driver change on the host |
| Q-V10 | O-G5 residual (Unit 004 report §15): the extraction source is hashed through one descriptor, but later checks `stat` the path, while the reader opens the path independently. A path swap between verification and reader open, restored before the first commit, is not detected. Fix before Unit 005 (bind the reader to the verified inode, or compare `fstat` of the reader's descriptor), or accept as a limitation? | Authorize a small fix plus a test (V15) at the start of Unit 005. It needs an actor with write access to the source directory, so the risk is low, but the review asked for confirmation |
| Q-V11 | O-G3: approve the test-only barrier and clock hardening (§6.4), and the later retirement of the margin-based variants? | Approve the hardening. Retire the margin variants only after 3 consecutive green full-suite runs on both hosts |
| Q-V12 | MIG instances, vGPU and multi-container deployments: in or out? | Out for Unit 005; inventory records them |
| Q-V13 | Unit 004 was committed and pushed by the owner as `151304a` ("Added infra specs"), not as the requested local commit. Accept `151304a` as the Unit 004 commit of record? | Accept it. No history rewrite or force-push. The gate-ledger update goes in a separate follow-up commit when authorized |
| Q-V14 | Performance: confirm that scaling efficiency and start-up overhead are measured only, with no pass thresholds | Measured only (Q-N8) |
| Q-V15 | Reusable workers (Q-O2): decide after the start-up measurements of B13 and the stages? | Decide after Unit 005 evidence; not part of Unit 005 |
| Q-V16 | May WSI sources (read-only) sit on network storage, given that the source re-checks rely on inode and `ctime` semantics? | Only local filesystems for Unit 005. Revisit for SPEC-010 |
| Q-V17 | Power-loss durability (R-3, S-8): attempt power-loss testing on Linux, or keep it as a stated limitation? | Keep it as a stated limitation; no destructive testing on a shared server |

## 12. Acceptance (G9-GPU-VALIDATION)

- The inventory record has been reviewed (Q-V1).
- V14 (S-1 Linux certification): full suite, stress and hard-kill green on ext4 or xfs.
- B01–B17 executed where hardware allows, with results under §6.2. Rows without hardware stay BLOCKED BY HARDWARE, and the reviewer decides whether that blocks the gate.
- V01–V13 executed (V15 if authorized). O-G2 is validated with two real OS accounts; O-G4 pidfd behaviour is recorded.
- B05 within the preserved H1 bounds for every compatibility profile proposed for approval; an exceeded bound blocks that profile (Q-V5).
- The report states that driver-difference refusal is shown by unit tests only, with no real cross-driver validation (Q-V9), and that power-loss durability is untested (Q-V17).
- The progressive-stage measurements for the stages actually run; stages without hardware stay explicitly unvalidated.
- Regression: goldens reproduce on Linux (CPU); v1 artifacts verify; the default identity version is still 1.
- The report `.claude/reports/009-005-linux-multi-gpu-validation.md`, with durable evidence (§10).
- The "unverified" CUDA limitation is lifted only after the reviewer approves the gate (SPEC-009 §10). Even then, scientific CUDA execution needs its own authorization (N-6).

## 13. WSI input integrity (Unit 005-A, Q-V10; Linux contract reviewed under C-A1)

**Mechanism.** `infrastructure/source_binding.py`. The worker opens the job's WSI once and binds a view of that verified inode. The reader is given only the view; the job's path is never opened by a reader again. **A stable descriptor alone does not make bytes immutable.**

| Mechanism | Platform | How |
|---|---|---|
| `clone` | macOS APFS (engineering host) | `fclonefileat` from the verified descriptor; a private read-only copy-on-write snapshot, hashed after cloning |
| `descriptor` | **Linux (target)**: `/proc/self/fd/<n>`; macOS fallback `/.vol/<dev>/<ino>` | A path resolving to the inode the worker holds open; each open is an independent file description |
| none | anything else | refused, `JOB_INPUT_INTEGRITY` (unverifiable) |

### 13.1 The Linux integrity contract (C-A1)

| Threat | Linux behaviour | Guarantee | Evidence |
|---|---|---|---|
| Path replacement (rename over, unlink + recreate) | The reader keeps reading the held, verified inode, even after it is unlinked | **Isolated**; the job is also refused at the next check (the path no longer resolves to the original) | A02; L01 |
| Symlink substitution (path or ancestor replaced by a link) | Same: the view never follows the job's path | **Isolated** and refused | A04; L02 |
| Swap-and-restore (Unit 004 residual) | The reader never opens the path | **Isolated**; refused (rename changes `ctime`) | A03 |
| In-place mutation of the verified inode | The descriptor does **not** prevent it; a read after the write observes the new bytes | **Detected, not prevented**: every write advances `ctime`; the check before each chunk commit and before finalization refuses, so nothing read after a write is committed or finalized | A05, A06; L03 |
| Mutation followed by restoration | Content restored, but `ctime` advanced on both writes | **Detected** | A05 (restore); L04 |
| Writes by a researcher in a managed multi-user deployment | **Prevented** by the protected source namespace (§13.2); the filesystem refuses the open for writing | **Prevented** | L07 |

**Reader behaviour on the descriptor path.** `/proc/self/fd/<n>` is valid only inside the worker process, which is where the reader runs. Opening it gives an independent file description (independent offsets; L06). The path has no file extension: format detection is by content (CZI header magic; OpenSlide vendor detection). Verified here through the macOS inode path with the real CZI reader and the real OpenSlide reader on F-SVS-01 (identical pixels to the original path); on Linux by L05. Multi-file formats (MIRAX, VMS) cannot be bound and are out of scope.

**What the detection relies on.** `ctime` is set by the kernel on every data or metadata change and cannot be set by an unprivileged process. Limits:
- a writer through a **shared writable memory mapping** created before binding: Linux updates `ctime` on the first write fault after writeback, not on every store, so a store may become visible before the next timestamp update;
- **coarse timestamps:** a write in the same timestamp tick as the previous `ctime` update is indistinguishable (kernels with multigrain timestamps reduce this);
- **privileged actors** (root, clock changes, `ptrace` of the worker) are outside the model;
- **network filesystems** (Q-V16: unsupported as WSI source locations in Unit 005).

All four are writes by someone who can write the source. §13.2 removes that ability from researchers.

### 13.2 Protected source namespace (required for managed multi-user deployment)

Source immutability during extraction **depends on operator-protected storage**. It is enforced, not assumed: with `PATHOLOGY_AI_PROTECTED_SOURCES=required` in the supervisor's environment (inherited by workers and used by reconciliation), a source is refused (`JOB_INPUT_INTEGRITY`) unless:
- the resolved file and **every ancestor directory** are owned by another account than the worker's (the operator's data account or root);
- none of them has a group or other write bit (on Linux the group bits of an ACL-bearing file are the ACL mask, so no named ACL entry can grant write either);
- the worker does not run as root and has no write access to the file (`access(W_OK)`, covering ownership and ACLs).

**Trust boundaries.** Trusted: the kernel, the worker process and its 0700 attempt directory, and the operator account that owns the source namespace. Untrusted: researchers and validation users (members of the readers' group), and any other unprivileged account. Researchers can read sources but cannot replace, re-link or modify them; the owning operator can, and is still detected (§13.1). **Read-only permissions are not claimed as protection against the owning operator or root.**

**Required permissions** (runbook §3): source root, e.g. `/srv/pathology-ai/sources`, owner `pai-data` (operator data account), group `pathology-gpu`, directories `0755` or `2755`, files `0444` or `0644`; no group/other write anywhere on the path; no ACL granting write. Engineering hosts (single user) leave the variable unset; the mechanism-level guarantees of §13.1 still apply.

**Blocker assessment.** The implementation enforces the contract above (detection before commit and finalization; prevention for researchers under §13.2). No integrity blocker remains for certification; L01–L07 must pass on the target (Unit 005-C).

### 13.3 Reconciliation, lifecycle, overhead

Reconciliation binds the source the same way (and under the same policy) in a private temporary directory: the fingerprint and the recomputed plan come from the bound view, and the binding is re-checked afterwards. The view lives only as long as the run; a killed worker's clone is removed by the supervisor once termination is confirmed (`bound-source-discarded`); a descriptor view dies with the process. Storage overhead: none (descriptor) or metadata only (clone). Concurrent workers bind independently; no dataset is copied per worker or experiment. The source is hashed once per attempt, as in Unit 004. The view's path never enters an identity, a manifest or provenance (A10).

### 13.4 Unit 005-C Linux acceptance tests (`tests/integration/test_linux_source_integrity.py`)

| ID | Test | Expected |
|---|---|---|
| L01 | `test_l01_replacement_and_unlink_never_reach_the_reader` | `/proc/self/fd` view; verified bytes after the original is unlinked; refused |
| L02 | `test_l02_symlink_substitution_never_reaches_the_reader` | verified bytes; refused |
| L03 | `test_l03_l04_…[False]` | an in-place write is observable by a read and refused by the check |
| L04 | `test_l03_l04_…[True]` | write + restore: content equal, still refused |
| L05 | `test_l05_real_readers_open_the_descriptor_path` | CZI (and SVS fixture if set): identical pixels via `/proc/self/fd` |
| L06 | `test_l06_descriptor_views_have_independent_offsets` | independent offsets |
| L07 | `test_l07_protected_namespace_prevents_researcher_writes` | operator-protected root: the validation user cannot write or create; binding accepted with the policy; own files refused |

Plus, on the target, the whole of `tests/unit/test_source_binding.py` and `tests/integration/test_orchestration_source_integrity.py` (V14) run with the Linux descriptor mechanism.

## 14. Engineering authorization campaign binding (Unit 005-A, Q-V2)

Registry entries may carry a `campaign` mapping (`infrastructure/authorizations.py`): approved code revision, validity window, execution profiles (`strict-fp32@1` only), devices (models, salted UUID hashes, max GPUs), input fixtures (id, SHA-256, size, license), encoder checkpoint, authorized operations, limits (slides, patches per slide and in total, GPU-hours, storage) and the retention policy; `scientific_training: false` is mandatory. The loader validates it and refuses the entry outside its window; the hardware harness enforces the rest before each test. The proposed AGDX entry is outside the registry and inactive; the committed registry stays empty.

## 15. Hardware-suite outcomes and enforced limits (Unit 005-A, C-A5)

| Outcome | Meaning |
|---|---|
| `BLOCKED BY HARDWARE` | Not enough (free, matching) NVIDIA GPUs, or not the Linux target host |
| `BLOCKED BY AUTHORIZATION` | No authorization named; nothing ran |
| `BLOCKED BY DEPLOYMENT PREREQUISITES` | Evidence directory or redaction salt, second OS account, shared namespace, protected source root or the operator's UNI checkpoint missing |
| **FAILED** | A named authorization that does not resolve or does not permit the operation, devices, revision or declared resources; any limit exceeded at run time; any acceptance criterion not met |

None of these is a hardware validation result; each run prints the counts separately (`tests/conftest.py`).

**Precision of the enforcement claim (TASK-009-005-B §7).** The mechanism below has a preventive part and a retrospective part, and neither is a hard campaign-wide limit:
- *Preventive:* the per-test admission check (cumulative charged usage + the test's declared maxima ≤ campaign caps), and the wall-clock timeout on scenario subprocesses and stage drives derived from the test's GPU-second allowance.
- *Retrospective:* slides, patches and storage are measured after the test and fail it when above its declaration. They are not stopped while being written.
- *Scope:* the ledger is `budget.json` in the evidence directory named by the invocation. It is not locked against concurrent pytest invocations and is not shared across evidence directories. GPU-seconds are wall time × GPUs held, not measured GPU utilisation. Work outside the hardware harness is not charged: manual `pathology-ai-orchestrate` runs (the production CLI checks only the authorization's validity window), the Tier 2 probe, the environment and the UNI checkpoint.

The original 005-A wording follows unchanged. **Campaign limits are enforced:** cumulative GPU-seconds, slides, patches and storage plus each test's declared maxima are checked against the campaign before the test; every workload subprocess and stage drive is killed when the test's GPU-time allowance runs out; what was actually written (stores, rows, arrays, bytes) and the GPU time used are measured after the test, charged to the campaign ledger and fail the test when above its declaration. Synthetic MIL bags are counted apart from extracted slides.
