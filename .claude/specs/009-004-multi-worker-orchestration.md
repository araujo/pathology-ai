# SPEC-009 Unit 004 — Multi-Worker Orchestration

**Status:** Implementation authorized with conditions (2026-12-03; Q-O1 … Q-O8 answered in §12) and **implemented** (committed as `151304a`; report `.claude/reports/009-004-multi-worker-orchestration.md`). Gate G9-ORCHESTRATION **APPROVED WITH CONDITIONS** (2026-12-04; O-G1 … O-G6 in SPEC-009 §12). CPU/MPS orchestration is engineering-only (Q-O8); real NVIDIA tests are BLOCKED BY HARDWARE (Unit 005).
**Parent:** SPEC-009 §10, Unit 004 (gap G9, conditions S-6, I-9, N-10 … N-12)
**Depends on:**
- Unit 001: store locks, experiment claims, staged publication, typed I/O;
- Unit 002: v2 identities, execution profiles, provenance;
- Unit 003: numerical context, contamination, authorization registry, declarative v2, the launch contract.

**Task:** `.claude/prompts/009-004-multi-worker-orchestration.md` (TASK-009-004)

## 1. Goals and non-goals

**Goals**
- Run many independent extraction jobs (one WSI each) and MIL training jobs on one host, with a configurable number of GPUs (also CPU and MPS for engineering validation).
- Keep every Unit 001–003 guarantee: one writer per artifact; enforced numerics; no cross-device continuation; contamination ends the worker.
- Make every job's state, attempts, worker, device, progress, resources, errors and artifacts observable and auditable.

**Non-goals**
- Multi-node execution.
- Shared or network filesystems.
- External brokers or schedulers (Redis, Celery, Kubernetes, Slurm).
- Exactly-once execution.
- Changing any scientific protocol value, the identity version default (I-4) or numerics.
- Production scientific CUDA execution (N-6). Unit 004 runs CUDA only under engineering hardware-validation authorizations (Q-N1), and only after Unit 005 authorizes it.

**Deployment assumptions.** A single Linux host with *N* ≥ 1 NVIDIA GPUs, where *N* is configurable and not assumed to be 16, and the GPUs are not assumed homogeneous. Storage is local POSIX. The actual AGDX topology is unconfirmed (Q-O1). macOS (CPU/MPS) is supported for engineering validation only.

## 2. Job model (`pathology-ai.job/1`)

```text
JobSpec
  schema_version      "pathology-ai.job/1"
  kind                "embedding-extraction" | "mil-training"
  scientific          extraction: pipeline ref + pipeline definition digest + config overrides
                      (canonical) + identity_version (2) + numerics (strict-fp32@1)
                      mil:        mil-experiment-config/2 digest + dataset digest + split digest
  inputs              extraction: image id, source checksum (SHA-256, required), source locator
                      (operational path, not digested into the job id); mil: store roots
  compute             device kind (cpu | mps | cuda), GPU count (1), declared profile
                      constraints (e.g. exact GPU model), numerics policy
  resources           host memory, accelerator memory estimate, disk estimate (bytes), wall time
  authorization       hardware-validation authorization id (CUDA), or null
  retry               policy ref (§6), maximum attempts
  submitted_by, note  operational
```

**Identities kept apart**
- **Job identity** (operational): `pai-job-<digest of the canonical JobSpec without operational fields>`. Submission is idempotent: resubmitting the same spec returns the existing job.
- **Artifact identity** (scientific): the v2 store id or experiment identity. It is computed by the worker *after* the enforced profile is attested (Unit 002/003). The ledger records it once known; it is never derived from the job id, and the job id never enters it.
- One job yields at most one artifact identity. Several jobs may target the same identity (for example a resubmission under a different job spec). The artifact lock and claim (Unit 001) decide which one executes; the others observe BUSY or reuse.

## 3. Persistent job ledger

### 3.1 Technology

**SQLite** (standard library `sqlite3`), one file `<run_root>/ledger.sqlite` on local POSIX storage, with `journal_mode=WAL` and `synchronous=FULL`.

- **Why it fits:** atomic multi-row transactions; `BEGIN IMMEDIATE` serializes writers; crash-safe journaling; no dependency, no daemon.
- **Accepted limits:** a single host and local filesystem only (WAL needs shared memory); write throughput is far above job rates. Network filesystems are refused (detected and documented).
- **Writers:** only the supervisor process writes the ledger. Workers report through their exit status and append-only result files, which the supervisor ingests. Workers do not open SQLite, avoiding cross-process write contention (Q-O3).

### 3.2 Tables

| Table | Content |
|---|---|
| `jobs` | job id, spec (canonical JSON + digest), kind, state, priority, created and updated times, attempts used, artifact identity (nullable), terminal error code |
| `attempts` | attempt id, job id, worker id, pid, host, **physical GPU UUID**, device string, lease expiry, start and end times, exit status or signal, typed error code, progress (chunks committed or epochs) |
| `workers` | worker id, pid, slot (GPU UUID or `cpu`/`mps`), state (`starting`/`ready`/`busy`/`contaminated`/`terminated`), heartbeat |
| `reservations` | job id, bytes reserved, filesystem id (statvfs `f_fsid`), created; released on terminal state |
| `events` | append-only log: (time, job, attempt, kind, payload JSON) |
| `pins` | job id, physical device required for continuation (Q-N7), set from provenance |

### 3.3 Job state machine

```text
SUBMITTED ─validate→ QUEUED ─admit (disk, slot, auth)→ CLAIMED ─spawn→ RUNNING
RUNNING ─success→ SUCCEEDED
RUNNING ─typed retryable→ RETRY_WAIT ─backoff→ QUEUED          (attempts < max)
RUNNING ─BUSY→ QUEUED (no attempt consumed; backoff)
RUNNING ─terminal→ FAILED
RUNNING ─needs decision→ BLOCKED  (authorization, cross-device, corrupt artifact, disk)
RUNNING ─artifact valid but worker contaminated→ SUCCEEDED (+ worker incident)
QUEUED|RETRY_WAIT|BLOCKED ─cancel→ CANCELLED
RUNNING ─cancel→ CANCELLING ─worker stops or killed→ CANCELLED
CLAIMED|RUNNING with expired lease ─reconcile→ (see §3.5)
```

**Transition rules**
- Each transition is one `BEGIN IMMEDIATE` transaction that checks the expected current state (compare-and-set). Lost races fail cleanly.
- `attempts` rows are never deleted.

### 3.4 Claims, leases, heartbeats

- **Claim.** The supervisor claims a queued job and a free slot in one transaction, which creates the attempt with a lease.
- **Heartbeat.** The worker sends one per progress unit (chunk or epoch) to the supervisor through its stdout protocol line. The supervisor extends the lease.
- **Liveness.** The supervisor also knows its children's liveness directly (`waitpid`). Leases matter after a **supervisor** crash.

### 3.5 Reconciliation after a crash (supervisor or worker)

For every `CLAIMED`/`RUNNING` attempt whose process is gone or whose lease expired:

1. **Never break an artifact lock.** The reconciler takes no artifact lock. If the old worker still runs (same host: the pid is alive and its start time matches), the attempt stays `RUNNING`.
2. **Read-only artifact inspection.** Through `open_existing` or `find`, plus provenance:
   - **finalized or published:** `SUCCEEDED (reconciled)`, with the artifact identity and the provenance evidence;
   - **partial store:** `RETRY_WAIT`, with a **pin** to the physical device in the provenance `started` record (Q-N7);
   - **nothing:** `RETRY_WAIT` (an attempt is consumed).
3. **A stale lease never overrides an active lock.** A re-dispatched worker that meets a live holder gets `EMBEDDING_STORE_BUSY` or `EXPERIMENT_BUSY`, which means requeue, never steal.
4. **Execution is at-least-once.** Completion is decided by the artifacts (identity, lock and reuse), not by the ledger. Duplicate execution of the same identity is prevented by locks and claims; duplicate *attempts* are possible and recorded.

## 4. Scheduler and worker manager

### 4.1 Supervisor (parent)

**It never imports torch and never initializes CUDA.** GPU inventory comes from `nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv` (no CUDA init) and is recorded at start-up. On macOS there is one `mps` slot and a configurable number of `cpu` slots.

**Slots**
- One per GPU. Slot identity is the **physical UUID**, never the index.
- Configurable subsets are supported (`--gpus GPU-uuid,…` or `all`).
- Heterogeneous GPUs are allowed: jobs whose profile constraints name a model are scheduled only on matching slots. `exact@2` does the rest.

### 4.2 Worker processes

| Option | Pros | Cons |
|---|---|---|
| **A. Fresh process per job** (recommended initially) | Clean CUDA context and numerics; contamination is trivially contained; no leaked memory or reader handles; simple reconciliation | Start-up per job: interpreter plus torch import plus model load (UNI ≈ seconds; measured in Unit 005) |
| B. Reusable sequential worker (one active workload at a time) | Amortizes model load across slides | Must prove clean state between jobs; contamination forces exit; harder accounting |

**Launch.** Recommendation A, with B as an evidence-based later option (Q-O2). Workers are launched by `subprocess` with `exec` of `python -m cli worker …`: no `fork`, so the parent never holds CUDA state to fork.

**Per-worker environment (N-12)**
- `CUDA_VISIBLE_DEVICES=<physical UUID>`, so the worker sees exactly one GPU, as `cuda:0`;
- `CUBLAS_WORKSPACE_CONFIG=:4096:8`;
- `PATHOLOGY_AI_WORKER_ID`;
- thread variables (`OMP_NUM_THREADS`, …) pinned by configuration, because they enter CPU profiles.

**Worker rules**
- **One active workload per process (N-10):** a job's workload runs inside one `NumericalContext`.
- **Verified device assignment:** the worker observes its profile and placement. The observed physical UUID must equal the assigned slot UUID, or it exits with `DEVICE_ASSIGNMENT_MISMATCH` before any work.
- **Contamination (N-11):** if the numerical context reports contamination, the worker writes its result and exits non-zero (`PROCESS_CONTAMINATED`). The supervisor marks the slot's worker `terminated` and never reuses that process.
- **No shared reader handles:** each worker opens its own WSI reader.
- **Termination:** cancellation is `SIGTERM`. The worker stops at the next chunk or epoch boundary (cooperative), with `SIGKILL` after a grace period. Unit 001 recovery covers the remainder.

## 5. Numerical launch contract

| Requirement | How |
|---|---|
| `CUBLAS_WORKSPACE_CONFIG` before launch | Set by the supervisor in the child environment; re-verified by the worker's preflight (Unit 003) |
| Enforced numerical profiles | CUDA jobs require `identity_version: 2` and `numerics: strict-fp32@1` (validated at submission and in the worker) |
| Verified device assignment | Slot UUID = observed `physical_uuid`; recorded in the attempt and in provenance |
| Authorization registry preserved | CUDA jobs name an authorization id. The supervisor resolves it from the committed registry at admission and **re-checks it** at every dispatch. A missing or invalid one means `BLOCKED (authorization)`. There is no bypass |
| No production CUDA | Only `engineering-hardware-validation` authorizations exist (N-6) |

## 6. Retry and recovery matrix

| Failure | Detected as | Class | Policy |
|---|---|---|---|
| Artifact or device busy | `EMBEDDING_STORE_BUSY`, `EXPERIMENT_BUSY`, `DEVICE_SLOT_BUSY` | contention | Requeue with exponential backoff from 2 s to 60 s; **no attempt consumed**; never steal. After 30 min of cumulative BUSY wait: `BLOCKED (busy-timeout)` |
| Worker crash (exit ≠ 0 without a result), unexpected worker exception | exit status, `WORKER_EXCEPTION` | retryable | Reconcile first (artifact inspection); then at most **2 retries** (3 attempts) with backoff. Partial store: pinned to the same physical device |
| SIGKILL | `SIGKILL` | retryable | As for a crash. Unit 001 resume is verified |
| SIGBUS | `SIGBUS` (by name: 7 on Linux, 10 on macOS) | suspended | `BLOCKED (storage-check)` until free space is back above the reserve **and** the artifact inspects clean; then a counted retry (R-1) |
| Disk exhaustion | `STORAGE_CAPACITY` (worker monitor) or `STORAGE_IO` + `ENOSPC`/`EDQUOT` | suspend admissions | Requeued without consuming an attempt; admission waits until the reservation fits again; committed chunks are kept. Other `STORAGE_IO` (EIO, EROFS): `BLOCKED (storage-io)` |
| CUDA out of memory | `ModelInferenceError` caused by `OutOfMemoryError` | terminal | **No automatic batch-size or numerics change** (the batch size is in the identity). Report and recommend |
| Incompatible or incomplete profile, unqualified | `EXECUTION_PROFILE_*`, `EMBEDDING_COMPATIBILITY` | terminal | Configuration or hardware issue |
| Numerical violation before publication | `NUMERICAL_*`, `PROCESS_CONTAMINATED` before publication | terminal | Never retried automatically (authorization: numerical violations are terminal) |
| Contamination after publication | `contaminated` provenance | success + incident | The job is `SUCCEEDED` (the artifact is valid); the worker is terminated; an incident is recorded |
| Nondeterministic operation | `NONDETERMINISTIC_OPERATION` | terminal | No fallback |
| Corrupt artifact | `EMBEDDING_STORE_CORRUPT`, `CHECKPOINT_INTEGRITY`, store conflicts | blocked | Operator decision. Never discarded or replaced automatically; destructive recovery is a separate, explicitly authorized administrative operation (Q-O5), not part of Unit 004 |
| Cross-device continuation | `CROSS_DEVICE_CONTINUATION` | blocked or pinned | Reschedule only on the pinned device. If that device is gone: `BLOCKED (decision)` |
| Authorization | `EXECUTION_PROFILE_UNQUALIFIED` (authorization), registry miss at dispatch | blocked | Until the registry changes (re-checked at every dispatch and while blocked) |
| Legacy refusal | `LEGACY_EXECUTION_REFUSED` | terminal | Configuration |
| Device assignment mismatch | `DEVICE_ASSIGNMENT_MISMATCH` | blocked | `BLOCKED (device-mismatch)`; the slot is **quarantined** until an operator returns it (`unquarantine`) |
| Interrupted MIL training | crash, kill | retryable | **Restarts from the beginning** (N-8). Reuse of a published checkpoint is **not** resume (N-9) |
| Supervisor crash | restart | reconcile | §3.5 |

Retries never change numerical settings, batch configuration, device kind or profile constraints. Retry counters, BUSY waits and backoff deadlines are ledger columns and survive supervisor restarts. Unknown typed errors are terminal (fail closed).

## 7. Storage capacity

**Estimate per job**
- Extraction: `rows × dim × 4` (`embeddings.npy`), plus `rows × 32` (`level0.npy`), plus chunk records and manifest overhead (×1.05 margin). `rows` comes from the patch plan when known, otherwise from a declared upper bound (`max_patches`).
- MIL: parameters × 4 plus staging (×2).

**Admission control**
- At claim time, in the same transaction: `free(statvfs) − Σ open reservations on that filesystem − reserve ≥ estimate`.
- The reserve is configurable: an absolute number of bytes and a fraction.
- Concurrency is accounted for by the reservations table; preallocated sparse `.npy` files consume space progressively, so reservations stay until the job is terminal.

**Runtime monitoring**
- Workers check `statvfs` before each chunk commit. Below the reserve they stop safely before writing, with the typed `STORAGE_CAPACITY` (a new code).
- The supervisor samples free space every *t* seconds and stops admissions below the reserve.
- This mitigates R-1 (SIGBUS) and R-2.

## 8. Observability

- **Status:** `status` lists jobs by state, workers by slot (GPU UUID, model), the current job, progress (chunks committed/total, or epoch/total), throughput (patches/s, or s/epoch), elapsed time, peak accelerator and host memory (from metrics), disk reserved and used, attempts, last typed error, artifact identity, and provenance record paths.
- **`report`:** per-run summaries in JSON and Markdown, failure classes, incidents (contamination, device mismatch), and throughput per GPU model.
- **Logs:** one log file per attempt; the `events` table is the audit trail.

## 9. CLI (proposed; existing `pathology-ai-embed` / `pathology-ai-mil` unchanged)

```bash
# submit one job per row of a slide list (generic CSV: image_id, source path, sha256)
pathology-ai-orchestrate submit --run ~/runs/r1 --pipeline wsi-patch-embedding-uni@2.0.0 \
    --slides slides.csv --device cuda --authorization hwval-20270115-agdx --max-attempts 3
pathology-ai-orchestrate submit --run ~/runs/r1 --mil projects/x/mil-v2.yaml --device cpu
pathology-ai-orchestrate run    --run ~/runs/r1 --gpus all --cpu-slots 0 --reserve 50GiB
pathology-ai-orchestrate status --run ~/runs/r1 [--json]
pathology-ai-orchestrate inspect --run ~/runs/r1 pai-job-…
pathology-ai-orchestrate cancel --run ~/runs/r1 pai-job-… | --all-queued
pathology-ai-orchestrate reconcile --run ~/runs/r1        # also runs at every `run` start-up
pathology-ai-orchestrate report --run ~/runs/r1 --out report.md
```

## 10. Multi-cohort neutrality

- Jobs reference pipelines, configurations and generic slide lists only.
- No tissue, disease, dataset or SurGen knowledge is involved; the architecture test of SPEC-007 AC-001 is extended to `orchestration/`.
- Cohort manifests become slide lists through their own projects. This preserves the multi-tissue roadmap.

## 11. Acceptance criteria (G9-ORCHESTRATION)

### 11.1 Local tests (CPU, MPS, simulated GPU slots)

| ID | Test |
|---|---|
| O1 | Concurrent `submit` of identical specs gives one job (idempotence); 8 processes × 100 trials |
| O2 | Atomic claims: 8 supervisors' claim loops on one ledger never double-claim (stress) |
| O3 | Worker crash and SIGKILL mid-job: retried, partial store pinned, resumed identical (Unit 001 K1 under orchestration) |
| O4 | Stale lease with a live holder: never overridden; the new worker gets BUSY and the job is requeued without consuming an attempt |
| O5 | Reconciliation: worker killed after `finalize` but before reporting gives `SUCCEEDED (reconciled)` with evidence; no rerun |
| O6 | Bounded retries and backoff; terminal classes not retried; BUSY not counted |
| O7 | Cancellation: queued (immediate); running (cooperative at a chunk boundary; `SIGKILL` after grace); partial store resumable later |
| O8 | Disk admission: concurrent jobs exceeding the reserve wait; the runtime monitor stops before a commit (simulated `statvfs`) |
| O9 | Contamination: a contaminated worker exits and is never reused; the job's valid artifact gives `SUCCEEDED` + incident |
| O10 | Same-device recovery: a pinned job runs only on its pinned slot; a missing slot gives `BLOCKED` |
| O11 | Cross-device refusal is never bypassed by retries |
| O12 | Authorization: a CUDA job without a registry entry gives `BLOCKED`; a registry entry removed between attempts is re-checked |
| O13 | Launch environment: workers receive `CUDA_VISIBLE_DEVICES=<uuid>`, `CUBLAS_WORKSPACE_CONFIG` and thread settings; the parent never imports torch (checked through `sys.modules`) |
| O14 | Simulated GPU inventory (fake `nvidia-smi`): heterogeneous models; profile-constrained placement |
| O15 | Supervisor crash and restart: full reconciliation; no lost or duplicated artifacts |
| O16 | Observability: status, inspect and report contents; event log completeness |
| O17 | Regression: every Unit 001–003 suite, goldens, C2 binding, smoke artifacts |

### 11.2 Hardware acceptance (BLOCKED BY HARDWARE; Unit 005, subject to availability)

| GPUs | Checks |
|---|---|
| 1 | End-to-end strict extraction plus MIL; SIGKILL resume on the same GPU; throughput baseline |
| 2 | Parallel independent WSIs; device assignment by UUID; cross-GPU equivalence measured (H4) |
| 4 | Admission control under contention; mixed extraction and MIL |
| 8 | Scheduler fairness; supervisor restart mid-run |
| 16 | Full-host throughput; disk pressure; failure injection at scale |

## 12. Architecture questions and decisions (Unit 004 authorization, 2026-12-03)

| # | Question | Decision |
|---|---|---|
| Q-O1 | AGDX topology | **Single host approved.** The AGDX topology is unconfirmed; nothing assumes it; Unit 005 records it |
| Q-O2 | Worker model | **A fresh, independently launched process per job** (executed, never forked). Reusable workers only with Unit 005 start-up evidence and a clean-state proof |
| Q-O3 | Ledger writers | **Supervisor-only writes.** Only the ledger owner writes; `submit`/`cancel`/`release`/`unquarantine` deliver write-once inbox requests, applied by the owner (or by the command itself when no supervisor runs). Workers never open the ledger |
| Q-O4 | Retry defaults | **Bounded and configurable:** BUSY backoff 2–60 s, at most 30 min cumulative, no attempt consumed; crash/SIGKILL at most 2 retries after reconciliation; SIGBUS suspends pending storage and integrity checks; disk exhaustion suspends admissions; OOM terminal; numerical violations, profile/device mismatches, corrupt artifacts and authorization failures terminal or operator-blocked. Counters and deadlines persist |
| Q-O5 | `DISCARD_CORRUPT` | **No automatic corrupt-artifact discard.** Destructive recovery needs a separate, explicitly authorized administrative operation (not implemented in Unit 004) |
| Q-O6 | `STORAGE_CAPACITY`, `DEVICE_ASSIGNMENT_MISMATCH` | **Approved** |
| Q-O7 | Slide lists | **Versioned, validated slide lists with input integrity binding** (`pathology-ai.job-batch/1`; SHA-256 per slide required, verified by the worker before reading) |
| Q-O8 | CPU/MPS orchestration | **Engineering-only** |

## 13. Implementation (2026-12-03)

Report: `.claude/reports/009-004-multi-worker-orchestration.md` (design as built, lock order, crash semantics, evidence). Summary of decisions made while implementing, each within the authorization:

- **Placement.** Policy is pure (`domain/orchestration.py`); the supervisor, worker, ledger, inventory, reconciliation and process handling are infrastructure adapters over Unit 001 locks (`infrastructure/{ledger,supervisor,worker,worker_processes,gpu_inventory,reconciliation,attempts,filesystems,orchestration_status}.py`). Workers compose through `bootstrap`; the device check lives in `plugins/models/device_assignment.py` (torch stays in plugins).
- **Liveness by lock handoff, not pids.** The supervisor locks the attempt lock and the device allocation lock, passes both descriptors to the executed worker and relinquishes its copies without unlocking. A free attempt lock proves the worker has exited; pids are only signalled when the lock is held and the recorded start token (boot id + start time; pidfd on Linux) matches.
- **GPU allocation namespace.** Host-wide lock files keyed by GPU UUID (`$PATHOLOGY_AI_DEVICE_LOCK_DIR`, default `/var/tmp/pathology-ai/device-locks`), shared by every ledger on the host; MPS host-wide; CPU slots ledger-local. No exclusivity is claimed against other applications. Externally set `CUDA_VISIBLE_DEVICES` restricts the inventory.
- **Reservations** are per attempt and logical: `free − Σ(reserved − materialized) − reserve ≥ estimate`, where workers report allocated bytes. Released when the attempt's termination is confirmed.
- **Dependencies.** MIL jobs may require extraction jobs only (no DAG engine). `WAITING` until every prerequisite `SUCCEEDED` and its store re-verifies (finalized, re-hashed, enforced v2 profile, under the MIL job's store roots); a failed or cancelled prerequisite, or a store that fails verification, gives `BLOCKED (dependency)`.
- **Terminal means terminal.** Re-running the same work after `FAILED`/`CANCELLED` is a new job: the same specification with the next `generation` (part of the job identity). Its artifact identity is unchanged, so a partial store resumes on its pinned device.
- **Finding F-2 (Unit 003 continuation check).** A session refused for cross-device continuation wrote a STARTED record that counted as authorship, so one refused attempt blocked every later same-device resume. Fixed in `domain/execution.authoring_records` (a refused session — start time and placement — is never authorship); regression tests added.
- **As built: states and tables.**
  - States: `WAITING` (prerequisites) is added. Submission validates synchronously, so `SUBMITTED` is never persisted. `CLAIMED` may end in `QUEUED` when no process ever started (the attempt is `abandoned`, not counted).
  - Tables (`pathology-ai.ledger/1`): `jobs`, `attempts`, `workers` (one per attempt, since workers are fresh processes), `reservations` (one per attempt), `pins`, `dependencies`, `batches`, `batch_jobs`, `slots` (quarantine survives restarts), `meta` and `events`.
- **Request inbox.** `<run>/inbox/*.json` holds write-once request files. After ingestion they move to `inbox/processed/` as an audit trail. Ingestion is idempotent.

## 14. Review completion conditions O-C1 … O-C6 (2026-12-03)

The architecture review accepted the design and kept G9-ORCHESTRATION PENDING, with six completion conditions. As implemented:

| # | Condition | Design |
|---|---|---|
| O-C1 | Scientific input integrity | **Job schema `pathology-ai.job/2`**; `/1` is refused explicitly, never reinterpreted. MIL jobs bind the SHA-256 of the configuration and of every file it references, by role: `labels` always, `split` for an external split. `mil-experiment-config/2` references no other external scientific input; stores are bound through identities, prerequisite verification and the dataset digest. **The worker reads each input once, verifies it, writes a private read-only copy to `attempts/<id>/inputs/`, and consumes only that copy.** A change after verification therefore cannot reach training. Any mismatch, or a reference set that differs from the bound roles, raises `JOB_INPUT_INTEGRITY`. Labels and splits are never regenerated. **Extraction WSIs** are too large to copy, so they are hashed once and checked by file identity (device, inode, size, mtime, ctime) before every chunk commit and after the run. Artifact identity contracts are unchanged |
| O-C2 | Wall time | `resources.wall_time_s` gives a per-attempt deadline, set at launch and persisted (**ledger `pathology-ai.ledger/2`**: `attempts.deadline`, `jobs.cancel_reason`). Past the deadline the job enters the ordinary cancellation lifecycle with reason `timeout`: verified-ownership signalling only, SIGTERM, then SIGKILL after grace, and resources released only after termination is confirmed. The result is `FAILED (JOB_WALL_TIME_EXCEEDED)`, distinct from a user's `CANCELLED`, and never retried with any changed setting. Committed chunks are kept. An artifact finalized before termination makes the job `SUCCEEDED` (the publication race). Deadlines are enforced after a supervisor restart, also for adopted orphans |
| O-C3 | Reconciliation integrity | Integrity and attempt provenance are not enough; reconciliation also proves the **scientific binding**. **Extraction:** the identity re-derives the store id and run identity; image, scene and device kind match; the bound source still has its SHA-256 and gives the identity's `source_integrity` token; the manifest's pipeline is the job's; the pipeline definition is unchanged since submission; encoder name, weights checksum, encoder parameters, embedding dimension, precision and patch size match the job's resolved configuration; and **the plan and patch-manifest digests are recomputed** from the bound source by running the job's pipeline truncated before its embedding stage (no model runtime). **MIL:** the configuration, labels and split verify against their bindings (an attempt's private copies first); the dataset and split are rebuilt from them and their digests, the task, architecture, hyperparameters, training configuration and compatibility policy and key must equal the checkpoint's experiment. Anything else is `UNASSOCIATED` and leaves the job `BLOCKED`, even with every checksum valid. **Artifact uniqueness** means at most one finalized artifact per identity within its protected artifact namespace (a store root or checkpoint root, under Unit 001 locks and claims); global exactly-once execution is not claimed |
| O-C4 | Multi-user GPU allocation | Device-lock namespace modes (`--device-lock-mode` / `$PATHOLOGY_AI_DEVICE_LOCK_MODE`). **`private`** (default): created `0700`, owned by this user, writable by nobody else. **`shared`**: provisioned by the operator and never created implicitly; group-owned by a group of the user; group `rwx` plus setgid; not world-writable; lock files `0660` in the namespace's group. Anything else raises `DEVICE_LOCK_NAMESPACE` at supervisor construction, before any ledger write: fail closed. No authentication or user management. Real Linux multi-user validation stays mandatory in Unit 005 |
| O-C5 | Storage reservations | Independent ledgers on one filesystem could overcommit it. **Enforced: one admission authority per storage pool** (filesystem `st_dev`), coordinated in the device-lock namespace. The supervisor holds an exclusive admission lock; every writing worker holds a shared writers lock handed to it; an owner record names the ledger id. Another ledger may take a pool over only when its admission lock is free and no worker of any ledger still writes. A restart of the owning ledger adopts its own live writers. Refusals record `storage-pool-owned-elsewhere`, and the job stays queued |
| O-C6 | F-2 regression | Sessions are keyed by (start time, placement), and placement includes host, pid, worker id and device. A refusal excludes only its own session; another session of the same worker keeps authorship. A refused session key that also carries an authoring outcome (created, resumed, reused, trained, contaminated), meaning a collision or tampering, is **ambiguous and fails closed** in the continuation check and in reconciliation's pin derivation. `same-physical-device@1` is preserved |

**New typed codes, for review:** `JOB_WALL_TIME_EXCEEDED` (recorded, not raised), `DEVICE_LOCK_NAMESPACE`.

**Schema versions:** `pathology-ai.job/2` and `pathology-ai.ledger/2`. No `/1` job or ledger was ever committed or deployed; both are refused explicitly.
