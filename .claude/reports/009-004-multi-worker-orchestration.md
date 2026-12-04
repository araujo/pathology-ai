# SPEC-009 Unit 004 — Multi-Worker Orchestration: Implementation Report

**Date:** 2026-12-03
**Status:** Implemented under the Unit 004 Implementation Authorization (conditions Q-O1 … Q-O8). Architecture review on 2026-12-03 accepted the direction; the completion conditions O-C1 … O-C6 are implemented (§11). Committed by the owner as `151304a` and pushed (§15.1).
**Gate:** G9-ORCHESTRATION **APPROVED WITH CONDITIONS** (2026-12-04; conditions O-G1 … O-G6, §15). Sections 1–14 below are the report as reviewed and are not rewritten.
**Baseline:** `4ee806f` (Unit 003, G9-NUMERICS approved with conditions)
**Scope**
- Engineering validation on macOS: M4 Pro, CPU and MPS, torch 2.14.1 without CUDA, Python 3.12.13.
- CPU/MPS orchestration is engineering-only (Q-O8).
- Every NVIDIA test is BLOCKED BY HARDWARE (Unit 005).
- Synthetic slides and synthetic GPU inventories only.

**Not done** (outside this authorization)
- No production CUDA run, WSI download, real-cohort extraction, training, or SurGen retraining.
- No default identity-version change.
- No SPEC-008 or C2-bound change. C2 stays paused, and Phase D has not started.

---

## 1. Summary

Unit 004 adds single-host, multi-worker orchestration of extraction and MIL training jobs. The pieces:

| Piece | What it is |
|---|---|
| Job ledger | SQLite WAL file, owned and written by exactly one supervisor process (Q-O3) |
| Workers | One freshly executed process per job (Q-O2), never forked from the supervisor |
| Device allocation | Host-wide GPU allocation locks keyed by physical UUID, shared by every ledger on the host |
| Liveness | Inherited lock descriptors. A free attempt lock proves that the worker has exited; pids are never trusted alone |
| Completion | Decided from verified artifacts. Execution is at-least-once; artifact uniqueness means at most one finalized artifact per identity within its protected artifact namespace (one store root or checkpoint root, under Unit 001 locks and claims). No global exactly-once claim |
| Retries | The authorized matrix (Q-O4), with counters and deadlines kept in the ledger |
| Storage admission | Transactional, per-attempt reservations, plus a free-space monitor in the worker before every chunk write and commit |
| Dependencies | Extraction → MIL, with prerequisite stores re-verified |
| Cancellation | Cooperative at chunk boundaries, forced after a grace period |
| Observability | `status`, `inspect`, `report` (JSON/Markdown) and an append-only event log |
| CLI | `pathology-ai-orchestrate` |

**F-2, a latent Unit 003 defect, found by the orchestration tests and fixed.**
- **Symptom.** A session refused for cross-device continuation left a STARTED provenance record, and that record counted as authorship. One refused attempt on the wrong device then blocked every later resume on the right device.
- **Effect.** The defect failed closed; it was never unsafe, only wrong.
- **Fix.** §9.

The evidence conditions of the authorization are met in §10:
- the lost Unit 001 listing is recorded as an evidence-retention gap;
- the partial evidence is no longer called equivalent;
- the `a680a938…` baseline is persisted in the repository and re-derived;
- the `cohort.yaml` discrepancy is documented;
- the smoke pipeline was not rerun.

## 2. Decisions recorded (Q-O1 … Q-O8)

| # | Decision | Where implemented |
|---|---|---|
| Q-O1 | Single host approved; AGDX topology unconfirmed | Nothing assumes a GPU count or model. `nvidia-smi` inventory; heterogeneous models; configurable subsets |
| Q-O2 | Fresh, independently launched process per job | `subprocess` + `exec` (`launch`), new session; one job per process; never reused |
| Q-O3 | Supervisor-only ledger writes | Ledger ownership lock. `submit`/`cancel`/`release`/`unquarantine` deliver write-once inbox requests that only the owner applies. Workers never open SQLite |
| Q-O4 | Bounded, configurable retries | `RetryPolicy` defaults: BUSY 2→60 s exponential, ≤ 1800 s cumulative, uncounted; crash/SIGKILL ≤ 2 retries after reconciliation; persisted counters and deadlines |
| Q-O5 | No automatic corrupt-artifact discard | Corrupt artifacts → `BLOCKED (corrupt-artifact)`. No discard path exists in orchestration |
| Q-O6 | `STORAGE_CAPACITY`, `DEVICE_ASSIGNMENT_MISMATCH` approved | `domain/errors.py`; raised by the worker monitor and the worker device check |
| Q-O7 | Versioned, validated slide lists with input integrity binding | `pathology-ai.job-batch/1`. SHA-256 is required per slide, the digest is recorded in the ledger, and the worker verifies the source bytes before reading (`JOB_INPUT_INTEGRITY`) |
| Q-O8 | CPU/MPS orchestration engineering-only | Notice in every status and report output; docs |

## 3. Design as built

### 3.1 Modules

| Layer | File | Role |
|---|---|---|
| domain | `domain/orchestration.py` | Job spec and identity (`pathology-ai.job/1`), slide lists, state machine, retry matrix (`classify`), storage arithmetic, slots, GPU UUID normalization. Pure |
| domain | `domain/errors.py` | `STORAGE_CAPACITY`, `DEVICE_ASSIGNMENT_MISMATCH`, `JOB_SPEC_INVALID`, `JOB_INPUT_INTEGRITY`, `JOB_CANCELLED`, `LEDGER_*`, `DEVICE_SLOT_BUSY`, `ATTEMPT_OWNERSHIP_UNKNOWN` |
| domain | `domain/execution.py` | `authoring_records` (F-2) |
| infrastructure | `ledger.py` | SQLite WAL ledger: ownership, compare-and-set transitions, attempts, workers, reservations, pins, dependencies, batches, slots, events |
| infrastructure | `supervisor.py` | Admission, dispatch with lock handoff, progress ingestion, classification, reconciliation, cancellation, dependencies, inbox |
| infrastructure | `worker.py` | Worker protocol: lock adoption, device and input verification, chunk-boundary hooks, typed result |
| infrastructure | `worker_processes.py` | Attempt liveness locks, process start tokens, verified signalling, exec launch |
| infrastructure | `gpu_inventory.py` | `nvidia-smi` inventory, external `CUDA_VISIBLE_DEVICES`, slots, device allocation locks |
| infrastructure | `reconciliation.py` | Read-only artifact inspection (identity, integrity, association, authorization) |
| infrastructure | `attempts.py` | Attempt directory channel: assignment, progress, result, log |
| infrastructure | `filesystems.py` | Local-filesystem check (network filesystems refused, unknown types refused), capacity, allocated bytes |
| infrastructure | `orchestration_status.py` | `status`, `inspect`, `report`, Markdown report |
| plugins | `plugins/models/device_assignment.py` | Worker-side device verification (the only torch user in Unit 004) |
| composition | `bootstrap.py`, `cli.py` | Workloads (extraction, MIL), supervisor factory, `pathology-ai-orchestrate`, worker entry |

**Small changes to existing code**
- `EmbeddingService.run` accepts v2 payloads and extras (for the authorization).
- `NumpyEmbeddingStoreProvider` takes an optional `ChunkObserver` (hooks only; it never sees embedding values).
- `ExclusiveFileLock` gains `descriptor`, `relinquish` and `adopt` for handoff.
- The MIL dataset and split helpers moved from `cli.py` to `bootstrap.py` (the CLI delegates).

**Deviation from the TASK's expected file list.**
- **What changed.** The TASK expected `application/worker.py` and `application/supervisor.py`. As built, the supervisor and worker are infrastructure adapters.
- **Why.** They are process, lock and SQLite plumbing over Unit 001 primitives, and all policy is pure in `domain/orchestration.py`. Placing them in `application/` would have needed eight port protocols mirroring the ledger and the process APIs one to one.
- **Constraints still enforced.** The architecture tests keep orchestration free of plugins and torch, and cohort-neutral (`ORCHESTRATION_MODULES`).

### 3.2 Job model and identities

- **Job identity (operational).** `pai-job-` followed by 32 hex characters: the digest, in the `pathology-ai.job/1` domain, of everything except the operational fields (locator, retry policy, priority, submitter, note, batch). Submission is idempotent.
- **Artifact identity (scientific).** Unchanged from Units 002/003 and computed by the worker. Job ids never enter it.
- **Orchestrated jobs are always identity version 2 under `strict-fp32@1`.** The orchestrator owns `embed.device`, `embed.identity_version` and `embed.numerics`; jobs cannot override them. The default identity version stays 1.
- **Pipeline binding.** A job binds the pipeline definition digest at submission. The worker re-derives it and refuses a changed pipeline (`JOB_SPEC_INVALID`).
- **Terminal states stay terminal.** Re-running work after `FAILED`/`CANCELLED` means submitting the next `generation`, which is part of the job identity. The artifact identity is unchanged, so a partial store resumes.

### 3.3 State machine

States: `WAITING → QUEUED → CLAIMED → RUNNING → {SUCCEEDED | RETRY_WAIT | QUEUED (busy/storage) | BLOCKED | FAILED | CANCELLING}`.

**Transition rules**
- `CANCELLING → {CANCELLED | SUCCEEDED (artifact already finalized)}`.
- `BLOCKED → {QUEUED | WAITING | RETRY_WAIT | CANCELLED | FAILED}`.
- Terminal states have no exits.
- Every transition is one `BEGIN IMMEDIATE` compare-and-set transaction that appends its event. A lost race raises `LEDGER_CONFLICT` and writes nothing.

### 3.4 Supervisor and GPU ownership locks

**Lock order.** Locks are acquired top to bottom, released in reverse, and never held while waiting.

| # | Lock | File | Held by | Released |
|---|---|---|---|---|
| 1 | Ledger ownership | `<run>/.locks/ledger.lock` | Supervisor (or an admin command while no supervisor runs) | `close()` or process exit |
| 2 | Device allocation | `<ns>/<GPU-UUID>.lock`, `<ns>/mps.lock`; ledger-local `<run>/.locks/slot-cpu-N.lock` | Acquired by the supervisor immediately before launch, then **handed to the worker** | Worker exit (kernel), including SIGKILL |
| 3 | Attempt liveness | `<run>/.locks/attempt-<id>.lock` | Same handoff | Worker exit (kernel) |
| — | Store lock / experiment claim (Unit 001) | Beside the artifact | **Worker only** | Unit 001 semantics |

**How a handoff works**
1. The supervisor locks the device and attempt locks.
2. It passes both descriptors to the executed worker through `pass_fds`.
3. It calls `relinquish()`: it closes its own descriptors **without `LOCK_UN`**.
4. The worker calls `adopt()`: it validates that each descriptor is the named lock file (same device and inode) and locks the same open file description again.

**Ownership semantics**
- The supervisor never holds a GPU lock while a worker runs.
- A supervisor crash cannot free a GPU whose worker is alive.
- Lock files are created once and never truncated, deleted or replaced (Unit 001 S-7).
- Allocation locks coordinate pathology-ai processes only. **No exclusivity is claimed against other applications.**
- An externally set `CUDA_VISIBLE_DEVICES` in the supervisor's environment restricts the inventory to those GPUs. Indexes and UUIDs are accepted. An unmatched entry fails closed; `""` or `-1` means no GPU.
- The supervisor never imports torch (tested in a fresh interpreter: `"torch" not in sys.modules` after a full run).

**Worker launch environment**
- `CUDA_VISIBLE_DEVICES`: the slot's UUID, or empty for CPU and MPS.
- `CUBLAS_WORKSPACE_CONFIG=:4096:8` (configurable to `:16:8` only).
- `NVIDIA_TF32_OVERRIDE=0`.
- Thread variables pinned; `PYTHONHASHSEED=0`.
- `PATHOLOGY_AI_WORKER_ID`: the attempt id. Provenance records it, which is what associates artifacts with jobs.
- `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` and `PYTORCH_ENABLE_MPS_FALLBACK` are removed.

**Worker-side device verification** (before any work)
- **CUDA:** exactly one visible device; `CUDA_VISIBLE_DEVICES` equals the slot UUID; torch's UUID for `cuda:0` equals the slot UUID.
- **MPS:** available.
- **CPU and MPS:** the host matches.

A mismatch raises `DEVICE_ASSIGNMENT_MISMATCH`: the job is `BLOCKED` and the slot quarantined until `unquarantine`.

### 3.5 Crash recovery and reconciliation

**Liveness**
- Liveness is the attempt lock. If it can be acquired, no process of the attempt exists.
- An expired lease or a missing heartbeat is recorded (`lease-expired-worker-alive`) and **never** acted on.

**On every start-up and every `reconcile`**
- **Attempt lock held:** the worker is adopted (`adopted-live-attempt`). Its progress and result are ingested from files. Its GPU stays locked, and no replacement work is scheduled.
- **Attempt lock free:** the attempt is finished from its result file, or, without one, by reconciliation.
- **A claimed attempt that never produced a process** (crash between claim and launch) is abandoned and **not counted**.

**Signalling an adopted worker** happens only if all of these hold:
- its attempt lock is held;
- its recorded start token (boot id plus process start time) matches;
- on Linux, the pidfd check succeeds, which closes the race.

Otherwise the supervisor records `ownership-unknown`, signals nothing and keeps the job `CANCELLING`. It fails closed. This covers PID reuse and ambiguous ownership.

**Reconciliation is read-only.** It takes no artifact lock, never breaks one, and never writes or discards anything.

**A finalized artifact completes a job only with all four:**
1. *Identity*: reported by an attempt, or found through provenance written by one of the job's attempt ids.
2. *Integrity*: a full re-verification (every chunk re-hashed and the manifest cross-checked; or the verified checkpoint).
3. *Association*: provenance or progress from the job's own attempts, plus a v2 manifest for the job's image and device kind with an enforced profile.
4. *Authorization* (CUDA): the registry entry still resolves.

**Other findings and their outcomes**

| Finding | Outcome |
|---|---|
| Partial store | Pinned to the single authoring device (F-2 rule), then retried |
| Unknown or mixed writers | `BLOCKED (cross-device)` |
| Corrupt artifact | `BLOCKED (corrupt-artifact)` |
| Unassociated or unauthorized | Blocked |

Semantics are **at-least-once**. Unit 001 locks and claims prevent duplicate writers of an identity. Duplicate attempts are possible and recorded.

### 3.6 Retry and recovery matrix (as implemented, Q-O4)

| Outcome | Disposition | Counted |
|---|---|---|
| `EMBEDDING_STORE_BUSY`, `EXPERIMENT_BUSY`, `DEVICE_SLOT_BUSY` | Requeue after 2·2ⁿ⁻¹ s (≤ 60 s). After a cumulative 1800 s: `BLOCKED (busy-timeout)` | No |
| Crash, SIGKILL, unexpected exception | Reconcile, then retry (backoff 30 s → 900 s); **≤ 2 retries**; then `FAILED` | Yes |
| SIGBUS (by name; 7 on Linux, 10 on macOS) | `BLOCKED (storage-check)` until capacity ≥ reserve **and** the artifact inspects clean; then a counted retry | Yes, on release |
| `STORAGE_CAPACITY`, `STORAGE_IO`+`ENOSPC`/`EDQUOT` | Requeue; admissions wait for capacity; committed chunks kept | No |
| Other `STORAGE_IO` | `BLOCKED (storage-io)` | No |
| `ACCELERATOR_OUT_OF_MEMORY` | `FAILED` (never a batch or numerics change) | No |
| `NUMERICAL_*`, `NONDETERMINISTIC_OPERATION`, `PROCESS_CONTAMINATED` before publication | `FAILED` | No |
| `EXECUTION_PROFILE_INVALID/INCOMPLETE`, `EMBEDDING_INCOMPATIBLE`, `LEGACY_EXECUTION_REFUSED`, `JOB_INPUT_INTEGRITY`, `JOB_SPEC_INVALID` | `FAILED` | No |
| `EXECUTION_PROFILE_UNQUALIFIED` / registry miss | `BLOCKED (authorization)`; re-checked while blocked and at every dispatch | No |
| `DEVICE_ASSIGNMENT_MISMATCH` | `BLOCKED (device-mismatch)`; slot quarantined | No |
| `EMBEDDING_STORE_CORRUPT`, `CHECKPOINT_INTEGRITY`, store/experiment conflicts | `BLOCKED` (operator; Q-O5) | No |
| `CROSS_DEVICE_CONTINUATION` | Reconcile: pin to the single writer and requeue only there; already pinned or mixed → `BLOCKED (cross-device)`; pinned device not managed → `BLOCKED (pinned-device-unavailable)` | No |
| Valid artifact, then contamination | `SUCCEEDED` + incident; worker `contaminated`, never reused | — |
| Unknown typed code | `FAILED` (fail closed) | No |

**Retry invariants**
- Retries never change scientific configuration, batch size, numerics, profile constraints or device kind.
- MIL restarts from the beginning (N-8). Checkpoint reuse is not resume (N-9).

### 3.7 Storage admission

**Estimates**
- Extraction: `rows·(dim·4 + 48)` plus chunk records, ×1.05. `rows` comes from the slide's `max_patches` or the pipeline's.
- MIL: `parameters·4·2` plus 1 MiB, or declared.

**Admission** happens in the claim transaction: `free − Σ_open (reserved − materialized) − reserve ≥ estimate − materialized_by_job`, where `reserve = max(absolute, fraction·size)`.
- Workers report allocated bytes (`st_blocks`) in their heartbeats, so bytes already on disk are never counted twice.
- Reservations are per attempt. They are released only when termination is confirmed.
- They are **logical admission controls, not filesystem guarantees**. Nothing is ever deleted to reclaim space.

**At runtime** the worker checks `statvfs` before every chunk write and every commit, and stops with `STORAGE_CAPACITY` before writing. The supervisor records `admissions-suspended-storage`.

### 3.8 Dependencies (extraction → MIL)

- **Scope.** MIL jobs may require extraction jobs only. Extraction jobs have no prerequisites. No general DAG engine; cohort-agnostic.
- **When a MIL job is queued.** It stays `WAITING` until every prerequisite has `SUCCEEDED` **and** its store re-verifies:
  - finalized and every chunk re-hashed;
  - `execution-profile/2`;
  - written under one of the MIL job's store roots.
- **When a prerequisite fails.** A `FAILED` or `CANCELLED` prerequisite, or a failed verification, makes the MIL job `BLOCKED (dependency)` without running. The operator decides.
- **Release.** A released dependency-blocked job returns to `WAITING`, so its prerequisites are verified again.

### 3.9 Cancellation

- **Queued, waiting, retrying or blocked jobs** are cancelled immediately.
- **Active jobs** move to `CANCELLING`:
  - SIGTERM is sent once. Extraction stops cooperatively before the next chunk write (`JOB_CANCELLED`).
  - After the grace period (default 30 s), SIGKILL goes to the worker's process group.
  - MIL keeps SIGTERM's default action. Staged publication makes this as safe as SIGKILL.
- **Resources** are released only after termination is confirmed (attempt lock free).
- **Artifacts.** Committed chunks and finalized artifacts are never deleted. A job whose artifact was already finalized ends `SUCCEEDED` (cancel too late), not `CANCELLED`.

### 3.10 Observability

**`status`** shows:
- jobs by state;
- slots, with GPU UUID, model, quarantine and current attempt;
- progress (chunks or epochs, done/total) and throughput;
- materialized and reserved bytes;
- attempts, retries, BUSY count, last typed error, block reason;
- artifact identity and its **success source**;
- pins, prerequisites, log path.

**`inspect`** adds the spec, the full attempt history and the events.

**`report`** (JSON, Markdown) gives:
- counts;
- success sources: `worker-result`, the worker's own report, vs `reconciliation`, recovered from artifacts after a reporting failure or a kill;
- contaminated workers (incidents);
- failure classes and dispositions;
- blocked jobs and quarantined slots;
- incidents (`incident`, `ownership-unknown`, `lease-expired-worker-alive`, …);
- throughput per device model and batches.

## 4. Tests

| ID | Test(s) | File |
|---|---|---|
| O1 | 8 concurrent CLI-path submissions of one spec → one job (+7 duplicate events); stress variant (≥ 100 total trials at `PATHOLOGY_AI_STRESS_TRIALS=100`) | `contract/test_job_ledger.py` |
| O2 | 8 processes racing `claim` over one database (ownership bypassed) never double-claim; stress variant | `contract/test_job_ledger.py` |
| O3 | SIGKILL after commit 3 → reconciled, pinned to `cpu@host`, resumed (24 patches) with the uninterrupted content digest; SIGBUS → storage-check → resumed | `integration/test_orchestration_recovery.py` |
| O4 | A live external holder of the store lock → BUSY requeues (uncounted), the store is never touched; succeeds after release | same |
| O5 | SIGKILL after `finalize`, and a result-publication failure → `SUCCEEDED (reconciliation)`, one attempt, association evidence | same |
| O6 | 3 crashes → `FAILED` after 2 retries, chunks kept; numerical, nondeterministic and incomplete-profile errors → `FAILED`; unqualified → `BLOCKED (authorization)`; corrupt → `BLOCKED`; changed input bytes → `JOB_INPUT_INTEGRITY` | same |
| O7 | Queued cancel is immediate; cooperative cancel at a chunk boundary keeps the partial store, and the next generation resumes it with an identical digest; hang ignoring SIGTERM → SIGKILL after grace | same |
| O8 | Admission waits below the reserve; two 2 GiB jobs never admitted together; runtime monitor stops before commit, then resumes (uncounted) | same |
| O9 | Valid artifact + contamination → `SUCCEEDED` + incident; worker `contaminated`; the next job runs in a new pid | same |
| O10 | Pinned CPU job never dispatched to another host's slot; pinned GPU job only on its UUID (torch spelling); missing pinned GPU → blocked | recovery + `integration/test_orchestration_devices.py` |
| O11 | Mixed writers → cross-device refusal → `BLOCKED`, also after an operator release; a refusal pins to the writer and blocks when that device is not managed | recovery |
| O12 | No registry entry → `BLOCKED`, no attempt; entry added → runs; entry removed between attempts → blocked again at dispatch | devices |
| O13 | Launch environment per worker (UUID, cuBLAS, TF32 override, threads, worker id, hash seed, no torch in the worker); CPU workers see no GPU; a supervisor process never imports torch | devices + recovery |
| O14 | Fake `nvidia-smi` (A100/H100, mixed UUID spellings, `[N/A]`), external `CUDA_VISIBLE_DEVICES`, model-constrained placement, unmatched model stays queued | `contract/test_orchestration_processes.py` + devices |
| O15 | Supervisor SIGKILL with a live worker → adoption, the expired lease ignored, no replacement, one attempt, one store; supervisor + worker killed → full reconciliation and a pinned resume | recovery |
| O16 | CLI `submit` (idempotent), `status`, `cancel`, `inspect`, `report --out`; success sources distinguished (worker vs reconciliation vs contaminated) | devices |
| O17 | Every Unit 001–003 suite, goldens, C2 binding, smoke artifacts | §8 |

**Added coverage requested by the authorization**
- Concurrent supervisors on one ledger: refused with `LEDGER_BUSY`; inbox delivery while owned.
- Different ledgers competing for one synthetic GPU: `device-busy-elsewhere`, no attempt, the runs are serialized.
- Supervisor SIGKILL with live workers, orphan reconciliation, PID reuse and ambiguous ownership (stale start token → `ownership-unknown`, nothing signalled).
- Lock handoff semantics, start tokens, verified signalling.
- Network filesystem refusal, plus an unknown filesystem type refused.

**Other coverage**
- Device mismatch → quarantine and `unquarantine`.
- Extraction → MIL end to end: real fixture stores, external split, the MIL job `WAITING` until verified, then trained.
- Failed, cancelled and pending prerequisites, and release re-verification.
- A corrupt or out-of-root prerequisite store blocks MIL (nothing is repaired).
- SPEC-009 §10: parallel 2- and 4-worker runs reproduce the sequential run's store ids and content digests, with concurrent execution observed.
- F-2 regression unit tests.
- Pure-model unit tests: identity, slide lists, transitions, the full retry matrix, backoff, admission arithmetic, slots.

**Hardware definitions** (`integration/test_orchestration_hardware.py`) at 1, 2, 4, 8 and 16 GPUs are reported **BLOCKED BY HARDWARE** for Unit 005.

## 5. Validation

### 5.1 Final validation: review completion, round B (authoritative)

Run on the final tree, after O-C1 … O-C6. Summaries are in `.claude/reports/evidence/009-004-completion/roundB-*.txt`.

| Check | Result |
|---|---|
| `ruff check`, `ruff format --check` (291 files), strict `mypy` (206 files) | Pass |
| Full suite, default environment | **1136 passed, 70 skipped, 0 failed** |
| Full suite, SurGen roots + `PATHOLOGY_AI_SMOKE_E2E_ROOT` | **1138 passed, 68 skipped, 0 failed** |
| Stress (`PATHOLOGY_AI_STRESS_TRIALS=100`) + hard-kill | **229 passed, 0 failed** |
| Unit 004 tests (every orchestration test file) | All pass, inside the runs above |
| Goldens | v1, v2 and enforced goldens reproduce; fixtures unchanged since `4ee806f` |
| Skips | Absent real-WSI fixtures, two reader-conformance `UNSUPPORTED` cases for the in-memory reference, opt-in environments, and **17 BLOCKED BY HARDWARE** (CUDA, multi-GPU, H1–H8, the 1/2/4/8/16-GPU definitions). None executed; none reported as passed |

**Count reconciliation**

Default suite against the implementation round (1088 passed / 70 skipped): **+48 passed, skips unchanged.**

| File | Tests added |
|---|---|
| `test_orchestration_completion.py` | +18 |
| `test_job_inputs.py` | +6 |
| `test_orchestration_processes.py` | +11 |
| `test_continuation_policy.py` | +4 |
| `test_dependency_rules.py` (two new modules × two rules) | +4 |
| `test_orchestration_domain.py` | +3 |
| `test_job_ledger.py` | +1 |
| `test_orchestration_devices.py` | +1 |

Against the Unit 003 baseline (958/65): +178 passed and +5 skipped (the hardware definitions).

- **SurGen run:** +2 passed and −2 skipped relative to default (the SurGen and smoke opt-in tests).
- **Stress and hard-kill:** 225 → 229, the four new O-C2 hard-kill tests.

**Discrepancy recorded, not rewritten (round A)**
- **Round A failures.** The first final run on the completion tree failed 2/2/1 tests (`roundA-*.txt`), all in the new O-C2 tests.
- **Cause.** Wall times of 2–2.5 s sometimes expired during worker start-up under full-suite load (torch import). One test then found nothing committed; the other saw a cooperative stop instead of a forced kill.
- **Supervisor behaviour.** Correct in each case.
- **Fix.** Only the test margins changed (8–14 s), so that the deadline falls after the first commit and before completion. Round B then passed everything.

### 5.2 Implementation round (superseded; history)

All results below are from runs on the final tree. The run summaries are saved in `.claude/reports/evidence/009-004-runs/`, with host paths redacted.

| Check | Result |
|---|---|
| `ruff check`, `ruff format --check` (285 files) | Pass |
| Strict `mypy` (202 files) | Pass |
| Full suite, default environment | **1088 passed, 70 skipped, 0 failed** (7 min 10 s), against 958/65 at `4ee806f`. The +130 tests are the new orchestration and F-2 tests; the +5 skips are the hardware definitions |
| Full suite, SurGen roots and `PATHOLOGY_AI_SMOKE_E2E_ROOT` | **1090 passed, 68 skipped, 0 failed** (7 min 16 s) |
| Stress (`PATHOLOGY_AI_STRESS_TRIALS=100`) and hard-kill | **225 passed, 0 failed** (13 min 39 s). Includes Unit 001 S/K, O1 (8 processes, ≥ 100 rounds), O2 (100 trials × 8 claimers × 100 jobs) and the orchestration SIGKILL and SIGBUS tests |
| Skips | Only absent real-WSI fixtures, the opt-in environments, and `BLOCKED BY HARDWARE` (CUDA, multi-GPU, H1–H8, the 1/2/4/8/16-GPU definitions). No orchestration test skips on this host |
| Goldens | v1, Unit 002 v2 and the Unit 003 enforced goldens reproduce (part of the suites; also run separately: 3 passed) |
| Supervisor torch audit | A supervisor process run end to end in a fresh interpreter: `"torch" in sys.modules` is False |
| Orphaned workers after all runs | None (`pgrep`) |

## 6. Limitations (implementation round; superseded by §13)

As first reported, with their status after the review completion:

| Limitation as first reported | Status |
|---|---|
| CPU/MPS only; CUDA verified with simulated slots only | **Open**: Unit 005 |
| macOS start tokens have 1 s resolution and no pidfd | **Open**: residual race on macOS only (engineering-only) |
| Multi-user hosts need an operator-provisioned namespace | **Resolved by O-C4**: namespace modes, fail closed; real multi-user validation in Unit 005 |
| Label and split tables not bound at submission | **Resolved by O-C1** |
| Wall time recorded, not enforced | **Resolved by O-C2** |
| Not implemented by design: destructive corrupt-artifact recovery (Q-O5), reusable workers (Q-O2), multi-node | Unchanged |

## 7. Documents updated

- `.claude/specs/009-004-multi-worker-orchestration.md`: status; amended retry matrix; Q-O decisions (§12); implementation decisions (§13).
- `.claude/prompts/009-004-multi-worker-orchestration.md`: status; as-built files; implementation record.
- `.claude/specs/009-multi-gpu-execution-architecture.md`: status; §9 as-built note; Unit 004 section and acceptance interpretation; gate ledger with the Q-O decisions and the evidence-retention rule. G9-ORCHESTRATION stays PENDING.
- ADR-009A (UUID identity, F-2 authorship rule), ADR-009B (launch contract), ADR-009C (operational job identity): implementation notes only; no decision changed.
- `.claude/reports/009-verification-record.md` (new), `.claude/reports/evidence/009-smoke-e2e-listing-a680a938.sha256` (new); §14.3 of the Unit 003 report reworded (not equivalent; evidence gap).

**Review completion (2026-12-03) also updated**
- the spec §14 and the TASK §8;
- the SPEC-009 gate ledger (review decisions, O-C status table, uniqueness wording, roadmap);
- `.claude/architecture/project-roadmap.md` (researcher experience; SPEC-010/011 proposed only);
- the verification record (not a reconstruction; log rows);
- `evidence/009-004-completion/`.

## 8. Regression and evidence (O17)

**Final (round B, after O-C1 … O-C6)**
- Smoke listing re-derived: `a680a938…`, identical. The smoke test passes; the pipeline was not rerun.
- C2 binding `14fd2818…3039`: identical, with all **11 bound files verified per file** (`evidence/009-004-completion/c2-bound-files.md`).
- SPEC-008 specification, bound pipelines, cohort files and the C2 plan are unchanged against both `73fd6fc` and `4ee806f` (`spec008-and-goldens.md`).
- Goldens are unchanged and reproduce (`post-run-checks.md`).

**Implementation round (history):**


| Item | Result |
|---|---|
| Unit 001–003 suites | Pass, inside both full suites and the stress/hard-kill run |
| Smoke E2E artifacts (read-only) | The opt-in test passes. The listing re-derived after every run is `a680a938…` (200 files), **identical** to the durable baseline. The smoke pipeline was not rerun |
| C2 binding | `14fd2818ceec5c424f17700473d07c2c713567066ab866ceb72ff377bf0d3039`, **identical**. C2-bound files, cohort files and SPEC-008 are untouched (`git diff 4ee806f` is empty for them) |
| Default identity version | Still 1. No v1 artifact, identity or policy changed |

**Existing code changed** (beyond the new modules):
- `application/embedding_service.py`: v2 payload and extras;
- `infrastructure/embedding_store.py`: an optional chunk observer;
- `infrastructure/locking.py`: lock handoff;
- `domain/execution.py`: F-2;
- `domain/errors.py`: new codes;
- `bootstrap.py`, `cli.py`, `pyproject.toml`: composition and the `pathology-ai-orchestrate` script.

**Existing tests changed**
- `tests/architecture/test_dependency_rules.py`: orchestration neutrality and torch-isolation rules added. Nothing relaxed.
- Two real-WSI tests: an explicit v1-manifest assertion added, needed by the widened `EmbeddingOutcome` type. This is stricter, not weaker.

No acceptance criterion was weakened.

## 9. Finding F-2: refused sessions counted as authorship (Unit 003 code)

**Where.** `domain/execution.require_same_device_continuation` (Q-N7).

**Behaviour before the fix**
- Under `strict-fp32@1`, every extraction session writes a STARTED provenance record **before** protected work.
- The continuation check comes after that write. A session on the wrong device therefore leaves STARTED followed by FAILED(`CROSS_DEVICE_CONTINUATION`).
- The check excluded only the FAILED record. The refused session's STARTED record still counted as a writer, so the device set became mixed and the legitimate device was refused as well. The store became unresumable everywhere.

**Why existing tests missed it.** The Unit 003 Q-N7 test runs with observed numerics, where no STARTED record is written.

**Fix.** `authoring_records(prior)` excludes every record of a refused session, a session being (`started_at`, placement). Orchestration's reconciliation uses the same rule to derive pins.

**Tests.** `tests/unit/test_continuation_policy.py`:
- a refused session is not authorship;
- an earlier real write by the refused device still counts;
- refusals alone leave nothing to verify.

O11 exercises the fix end to end.

**Impact.** Fail-closed only; no artifact was ever at risk. The refusal decision for genuinely mixed writers is unchanged.

## 10. Evidence retention (authorization conditions)

- **Unit 001 listing lost.** Recorded as an evidence-retention gap in `.claude/reports/009-verification-record.md` §1.
- **Partial evidence.** Timestamps, 10/11 `steps.sha256` entries and the opt-in smoke test are explicitly **not equivalent** to the lost comparison. The Unit 003 report §14.3 is reworded accordingly.
- **New baseline.** `a680a938202ad76d0f65cbadab675c3b419011870e1147ed347d4c1c2073b704`, 200 files, relative paths only. Persisted as `.claude/reports/evidence/009-smoke-e2e-listing-a680a938.sha256` and re-derived read-only today, identical. Reproduction command in the record; no host paths and no restricted data.
- **`cohort.yaml`.** The smoke run recorded `068cf550…`, an uncommitted draft between `8df84d0` (`58513c75…`) and `e8d3d2f` (`78bf7a15…`). The file has been unchanged since `e8d3d2f` and is not C2-bound.
- **Smoke pipeline.** Not rerun.
- **From now on,** gate evidence lives in repository files, not only in scratchpads.

## 11. Review completion conditions O-C1 … O-C6 (2026-12-03)

The review accepted the architecture and the implementation direction, and kept G9-ORCHESTRATION PENDING. The design of each condition is recorded in Unit 004 spec §14; summary and evidence below.

### O-C1 — Scientific input integrity

**Binding**
- **Job schema `pathology-ai.job/2`.** MIL jobs bind the SHA-256 of the configuration and of every external file it references, by role: `labels`, and `split` for an external split.
- **Refusals.** `/1` job documents are refused explicitly. A reference set that differs from the bound roles is refused.

**Consumption**
- The worker reads each input once, verifies it, and writes a read-only private copy to `attempts/<id>/inputs/`. Training consumes only that copy; the configuration is parsed from the verified bytes.
- A change to an original file between verification and consumption therefore cannot reach training.
- **Test:** the originals are tampered after the snapshot. Training still yields the control experiment's identity and dataset digest.

**Extraction sources** are bound by SHA-256, then checked by file identity at every chunk commit and after the run.

**Tests**
- A changed configuration, label table or split table → `FAILED (JOB_INPUT_INTEGRITY)`, with no checkpoint published.
- A WSI modified mid-run → `FAILED (JOB_INPUT_INTEGRITY)`, uncounted.
- `test_orchestration_completion.py` (5) and `test_job_inputs.py` (6).

**Unchanged:** artifact identity contracts. No label or split is ever regenerated or substituted.

### O-C2 — Wall-time enforcement

**Mechanism**
- **Deadline:** `started + wall_time_s`, persisted per attempt in `ledger/2` and enforced after supervisor restarts.
- **Lifecycle:** past the deadline the job moves `RUNNING → CANCELLING` (reason `timeout`, event `wall-time-exceeded`). From there it is the ordinary cancellation path:
  - SIGTERM to a verified owner only, then SIGKILL after the grace period;
  - resources released only after the attempt lock proves termination.

**Outcomes**
- **Timeout:** `FAILED (JOB_WALL_TIME_EXCEEDED)`, distinct from a user's `CANCELLED` (`cancel_reason` user vs timeout). Never retried with changed settings.
- **Partial work:** committed chunks are kept.
- **Publication race:** an artifact finalized before termination gives `SUCCEEDED` from reconciliation, with the reason recorded.

**Tests**

| Case | Expected outcome |
|---|---|
| Timeout vs user cancel | Distinguished as above |
| SIGTERM ignored | SIGKILL after grace. Device lock and reservation stay held until termination, then are free |
| Publication race | `SUCCEEDED` from reconciliation, with the reason recorded |
| Deadline passing while the supervisor is dead | Enforced on restart; no reschedule |
| Stale start token | `ownership-unknown`; nothing signalled; resources stay held |

### O-C3 — Reconciliation integrity

**Rule.** Reconciliation accepts a finalized artifact only if it is bound to the job's **complete** scientific configuration.

**Extraction checks**
- the identity re-derives the store id and run identity;
- image, scene and device kind match the job;
- the bound source's SHA-256, and the identity's `source_integrity` token recomputed from it;
- the manifest's pipeline, and its definition unchanged since submission;
- encoder name, weights checksum, encoder parameters, dimension, precision and patch size;
- the **plan and patch-manifest digests are recomputed** from the bound source, by running the job's pipeline truncated before embedding. This needs no model runtime, so the supervisor still never imports torch.

**MIL checks**
- the bound inputs verify (an attempt's private copies first);
- the dataset and split are rebuilt and their digests compared;
- task, architecture, hyperparameters, training configuration, and compatibility policy and key match.

**Negative tests.** All use valid, really-written artifacts with every checksum correct. Each is refused (`UNASSOCIATED`):
- another image;
- another stride (recomputed plan);
- another batch size (encoder parameter);
- another source file;
- a changed pipeline definition;
- a MIL checkpoint for swapped labels (dataset digest).

**End to end:** a worker killed after finalize, whose source is then replaced → `BLOCKED`, not `SUCCEEDED`.

**Wording corrected throughout.** "Exactly once" now reads: at most one finalized artifact per identity within its protected artifact namespace (a store root or checkpoint root, under Unit 001 locks and claims). Global exactly-once execution is not claimed.

### O-C4 — Multi-user GPU allocation

**`private` mode** (default): the namespace is created `0700`, owned by this user, and writable by nobody else. Another user's directory is refused.

**`shared` mode** is for multi-user research servers:
- The operator provisions one directory, for example `/srv/pathology-ai/device-locks`, with `chgrp pathology-gpu` and `chmod 2770`.
- Every user is in that group and sets `PATHOLOGY_AI_DEVICE_LOCK_DIR` and `PATHOLOGY_AI_DEVICE_LOCK_MODE=shared`.

**Checks in shared mode**
- the directory exists and is never created implicitly;
- it is a real directory, not a symlink;
- the user is in its group;
- the mode has group `rwx` and setgid, and is not world-writable;
- every lock file is `0660` in that group.

New lock files are created `0660` exactly (umask-independent). Any violation raises `DEVICE_LOCK_NAMESPACE` at supervisor construction, before anything is owned or written.

**Tests:** owner-only creation, group-writable private refused, foreign owner refused, symlink refused, missing shared namespace never created, unsafe modes refused, foreign group refused, group lock files created and a wrong-mode lock file refused, and a managed supervisor failing closed.

**Limits.** No authentication or user management. Real Linux multi-user validation remains mandatory in Unit 005.

### O-C5 — Storage reservations across ledgers

**Finding.** Each ledger's reservations are its own, so independent ledgers on one filesystem could overcommit it together.

**Choice: enforced single admission authority per storage pool** (a pool is a filesystem, identified by `st_dev`). The coordination files live in the device-lock namespace:
- an exclusive admission lock, held by the admitting supervisor;
- a shared writers lock, handed to every writing worker;
- an owner record naming the ledger id.

**Takeover rules**
- Another ledger may take a pool over only when the admission lock is free **and** no worker of any ledger still writes.
- A restart of the owning ledger adopts its own live writers.
- A refused admission records `storage-pool-owned-elsewhere`, and the job stays queued.

**Tests:** a unit test of the authority rules; an integration test in which ledger B is refused while A owns the pool and while A's worker still writes after A's supervisor is gone, takes over afterwards, and A is then refused in turn.

**Deployment rule.** Every ledger sharing a filesystem must use the same namespace.

### O-C6 — F-2 regression review

**Session keys.** Sessions are keyed by start time and placement (host, pid, worker id, device). A refusal excludes only its own session; another session of the same worker keeps authorship (test).

**Collisions.** A refused key that also carries an authoring outcome (a collision or tampering) is **ambiguous and fails closed**, in the continuation check and in reconciliation's pin derivation. Tests cover created, resumed and contaminated outcomes.

**Unchanged:** the same-physical-device continuation policy (O11 tests).

## 12. Final acceptance matrix

| # | Criterion | Evidence (tests) | Result |
|---|---|---|---|
| O1 | Idempotent concurrent submission | `test_job_ledger` O1 (+ stress at 100) | Pass |
| O2 | Atomic claims, no double-claim | `test_job_ledger` O2 (+ stress at 100) | Pass |
| O3 | Crash/SIGKILL retried, pinned, identical resume; SIGBUS storage check | recovery O3 ×2 | Pass |
| O4 | A live holder is never overridden; BUSY uncounted | recovery O4 | Pass |
| O5 | Kill after finalize / reporting failure → reconciled success, no rerun (binding verified) | recovery O5 ×2 | Pass |
| O6 | Bounded retries; terminal classes not retried | recovery O6 ×7 | Pass |
| O7 | Queued, cooperative and forced cancellation; later resume | recovery O7 ×3 | Pass |
| O8 | Disk admission and runtime monitor | recovery O8 ×3 | Pass |
| O9 | Contaminated worker never reused; valid artifact → success + incident | recovery O9 | Pass |
| O10 | Pinned jobs run only on their device; missing pin → blocked | recovery + devices O10 | Pass |
| O11 | Cross-device refusal never bypassed | recovery O11 ×2 | Pass |
| O12 | Authorization required and re-checked | devices O12 | Pass |
| O13 | Launch environment; supervisor never imports torch | devices O13 + recovery audit | Pass |
| O14 | Simulated inventory, heterogeneous placement | processes O14 + devices O14 | Pass |
| O15 | Supervisor SIGKILL / restart, orphan adoption, ownership | recovery O15 ×2 + ambiguous ownership | Pass |
| O16 | Observability and CLI | devices O16 ×2 | Pass |
| O17 | Regression: suites, goldens, C2 binding, smoke artifacts | §5.1, §8 | Pass |
| O-C1 | Scientific input integrity | completion ×5, `test_job_inputs` ×6, domain ×2 | Pass |
| O-C2 | Wall-time enforcement | completion ×5 (timeout vs cancel, forced kill and resource release, publication race, restart, unverifiable ownership) | Pass (round B; round A margin failures recorded in §5.1) |
| O-C3 | Reconciliation integrity | completion ×8 (accept, 5 mismatches, MIL dataset, end to end) + O5 | Pass |
| O-C4 | Multi-user GPU allocation namespace | processes ×9 | Pass locally; **real multi-user Linux: Unit 005** |
| O-C5 | One admission authority per storage pool | processes ×1 + devices ×1 | Pass |
| O-C6 | F-2 regression and ambiguity | continuation ×4 (+3 existing) + O11 | Pass |
| §11.2 | Hardware acceptance, 1/2/4/8/16 GPUs | `test_orchestration_hardware` ×5 | **BLOCKED BY HARDWARE** |

## 13. Deviations, modified existing tests, limitations and unresolved risks

**Deviations from the TASK or spec**

| Deviation | Justification |
|---|---|
| Supervisor and worker placed in `infrastructure/` | Accepted by the review |
| Job schema `/2` and ledger schema `/2` | O-C1 and O-C2 changed the documents. Both `/1` schemas are refused explicitly; neither was ever committed or deployed |
| The retry matrix follows the Q-O4 authorization, not the original §6 proposal | Numerical violations are terminal; device mismatches are blocked |
| Reservations are per attempt, not per job | They are released when termination is confirmed. Materialized bytes are reported, so nothing is counted twice |
| `infrastructure/mil_config.py` gained `source_bytes`, `build_dataset` and `build_split`; `bootstrap.mil_dataset` and `mil_split` delegate to them | The worker and reconciliation must build datasets from verified bytes |
| `ExclusiveFileLock` gained `file_mode` | Lock files are now created with an exact mode. The default stays `0644`, so Unit 001 behaviour is preserved |

**Modified existing tests.** None weakened.

| Test | Change |
|---|---|
| `tests/architecture/test_dependency_rules.py` | Orchestration neutrality and torch-isolation rules added (now including `job_inputs.py` and `storage_pools.py`) |
| `tests/integration/test_real_wsi_embedding.py`, `test_real_wsi_foundation.py` | An explicit v1-manifest assertion added, needed by the widened `EmbeddingOutcome` type |
| Unit 004's own tests | `test_different_ledgers_never_share_a_gpu` now gives ledger B its own storage-pool namespace, so that only the device lock is exercised; pool coordination has its own O-C5 test. The ledger-schema assertion now reads `/2`. The synthetic test backend records the fingerprinter token, as the production readers do |

**Limitations**
- **Engineering scope.** Everything was run on macOS CPU/MPS only. CUDA was exercised with simulated slots (fake inventory and workload). Every NVIDIA test is BLOCKED BY HARDWARE.
- **macOS signalling.** macOS has no pidfd, so a race of under a second remains between the start-token check and `kill`. Signalling also requires the held attempt lock.
- **Plan recomputation cost.** Reconciliation reads the WSI at mask resolution, plus the patch-manifest pass. This happens only for unreported finalized artifacts.
- **Stores consumed by MIL.** They are bound through prerequisites (verified at WAITING → QUEUED), the dataset digest and the reconciliation rebuild. They are not copied: finalized stores are immutable, Unit 001-protected artifacts.
- **Wall time** counts from worker launch, so start-up is included. One deadline applies per attempt.

**Unresolved risks**

| Risk | Status |
|---|---|
| Real NVIDIA behaviour | Unverified: UUID spelling from torch, cuBLAS determinism, start-up cost (Q-O2), cross-GPU equality (H4) → Unit 005 |
| Multi-user Linux namespace and permission behaviour | Untested under real separate accounts → Unit 005 |
| An operator configuring different device-lock namespaces for ledgers that share a filesystem | Defeats pool coordination. Documented; not detectable by one supervisor |
| Power-loss durability | Beyond SIGKILL evidence (S-8): unchanged |
| AGDX topology | Unconfirmed (Q-O1) |

## 14. Gate status and stop

**G9-ORCHESTRATION remains PENDING.** It awaits architecture review of O-C1 … O-C6 (§11–§13).

**Not done**
- no commit, no push;
- no Unit 005 work;
- no production CUDA;
- no real-cohort or WSI work;
- no SurGen retraining;
- no default identity-version change;
- no SPEC-008 or C2-bound change;
- no SPEC-010 or SPEC-011 work (recorded in the roadmap only).

C2 stays paused and Phase D has not started. **STOP.**

## 15. Gate decision and consolidation (2026-12-04)

**G9-ORCHESTRATION: APPROVED WITH CONDITIONS.**
- Unit 004 is accepted for the validated macOS CPU/MPS engineering environment. O-C1 … O-C6 are accepted.
- Explicitly approved decisions: `JOB_WALL_TIME_EXCEEDED`; `DEVICE_LOCK_NAMESPACE`; job schema /2; ledger schema /2; the explicit refusal of the uncommitted experimental /1 job and ledger formats; patch-plan recomputation in reconciliation without encoder execution; a single admission authority per filesystem; private and shared GPU lock namespace modes; the F-2 correction; the durable evidence-retention policy.
- Production CUDA and scientific multi-GPU execution stay prohibited until G9-GPU-VALIDATION.

The conditions O-G1 … O-G6 are recorded in full in the SPEC-009 §12 gate ledger. This section records how each one stands.

| # | Condition | Status at approval |
|---|---|---|
| O-G1 | Real NVIDIA execution, Linux behaviour and multi-user coordination validated in Unit 005; simulated GPU tests are not certification | Open → Unit 005 (spec 009-005 §5–§6) |
| O-G2 | Canonical operator-provisioned shared namespace for GPU locks **and** storage admission; misconfigured or independent namespaces defeat coordination; no claim against non-participating processes; verified with separate OS users | Documented (§13, runbook §3); verification → Unit 005 V09–V11 |
| O-G3 | Round A evidence preserved; wall-time tests reviewed for timing sensitivity; barriers preferred over margins; production semantics unchanged | Evidence preserved. Review done (§15.3); hardening designed (Unit 005 spec §6.4), pending Q-V11 |
| O-G4 | macOS signalling race is an engineering-environment limitation; Linux pidfd validated on the target | Recorded (§13); Unit 005 V13 |
| O-G5 | Every scientific input consumed by MIL bound; extraction source not bypassable through verification-to-consumption races | Confirmation and one residual (§15.4); Q-V10 |
| O-G6 | `a680a938…` is evidence from 2026-12-03 on, not a reconstruction; the `cohort.yaml` explanation stays qualified; no rerun, no reconstruction | Unchanged (verification record §1–§3) |

### 15.1 Commit of record

The review asked for one new local commit, *"SPEC-009: implement multi-worker orchestration and completion safeguards"*, with no Co-Authored-By trailer and no push.

**What consolidation found**
- The working tree was clean.
- Unit 004 had already been committed by the owner as **`151304a`** (*"Added infra specs"*, 2026-12-04 07:54 −03).
- `origin/main` was at `151304a`, so the commit is already published.

**What was done**
- No commit was created. History was not rewritten and nothing was force-pushed: a different message would require rewriting a published commit.
- The consolidation checks were run against `151304a` (§15.2).
- The reviewer is asked to accept `151304a` as the Unit 004 commit of record (Q-V13 in the Unit 005 spec).

**Uncommitted.** The 2026-12-04 gate-ledger update, this section, the consolidation evidence and the Unit 005 planning documents are not committed. Committing them needs the owner's authorization.

### 15.2 Consolidation checks

Full table: `evidence/009-004-consolidation/consolidation-checks.md`.

**All checks pass**
- the scope of all 59 changed files;
- O-C1 … O-C6 accounted for;
- round A and round B evidence persisted;
- count reconciliation;
- a fresh default suite on `151304a`: **1136 passed, 70 skipped, 0 failed**, skip list identical to round B, 17 BLOCKED BY HARDWARE;
- goldens unchanged;
- smoke listing `a680a938…` (200 files), re-derived read-only;
- C2 binding `14fd2818…3039`, with 11/11 bound files identical;
- SPEC-008 paths unchanged;
- no restricted data or binaries;
- default identity version 1.

**One evidence-hygiene note.** The round A tracebacks contain the engineering hostname in slot ids, plus worker pids. The hostname was already present in pushed SPEC-008 files, so this is not a new disclosure. The files are preserved as O-G3 requires.

### 15.3 O-G3 review: timing sensitivity of the O-C2 tests

All five O-C2 tests depend on wall-clock margins measured from worker launch, which includes the torch import:

| Test | Window |
|---|---|
| `distinct_from_cancellation` | Two-sided: the first commit before 8 s, **and** still running at 8 s |
| `ignoring_sigterm` | Start-up + first commit before 8 s; otherwise a cooperative stop. This is the round A failure mode |
| `timeout_after_publication` | The full run before 14 s |
| `persisted_deadline…restart` | Still running at deadline + 0.5 s |
| `unverifiable_ownership` | Still alive after deadline + about 1 s |

`SupervisorConfig.clock` is already injectable. The proposed hardening, a test clock plus barrier faults (`hold-after-commit:N`, `hold-after-finalize`) with a readiness line, is specified in Unit 005 spec §6.4. It is test-only and leaves the production timeout semantics unchanged. Not implemented: test changes were not authorized in this step (Q-V11).

### 15.4 O-G5: scientific input integrity

**MIL: confirmed.**

| Input | How it is bound |
|---|---|
| Configuration (`mil-experiment-config/2`) | SHA-256; consumed only from a private verified copy |
| Labels table | SHA-256; private copy. It also names the slide → store mapping |
| External split table | SHA-256; private copy |
| Embedding stores | Not copied. Bound through the label table (store ids), prerequisite verification, the dataset manifest (embedding manifest digest, embedding identity and compatibility key per slide), and a re-verification of every train/validation store immediately before training. `NumpyBagSource.describe` re-hashes every committed chunk; rows are then read from the read-only map of the same open store |

- `MILExperimentConfig` has exactly two path-valued fields, `labels` and `split.file`.
- No other manifest is consumed by MIL. The SPEC-008 cohort manifests are not read by training; cohorts reach MIL only as label tables.
- **Stated limit.** Between the per-store re-hash and the row reads, a finalized store's bytes are protected by the Unit 001 protocol: finalized stores are never written by participants. They are not protected against a non-participating writer to the file. This is consistent with O-G2's scope.

**Extraction source: confirmed with one residual.**
- *Hashing.* `infrastructure/worker.verify_source` hashes the WSI through one open descriptor and checks `fstat` (device, inode, size, mtime_ns, ctime_ns) before and after the hash. Any in-place write changes `ctime`.
- *Later checks* run before every chunk commit and after publication. They use `stat(path)` against that identity.
- **Residual (PLAUSIBLE, not exploited).** The WSI reader opens the source **by path, independently**. The following sequence is not detected:
  1. the path is swapped to a different file after `verify_source` closes its descriptor;
  2. the reader opens the path and keeps the swapped inode for the whole run;
  3. the path is restored before the first commit check.
  The extraction would read unbound bytes while every path check passes. It needs an actor with write access to the source directory acting inside a narrow window; that is outside the participating-process model, but the review asked for confirmation.
- *Reconciliation* (O-C3) recomputes the plan from the bound source only for unreported artifacts. It does not cover a worker-reported success.
- **Proposed fix** (Q-V10; not implemented): open the reader through the verified descriptor, or compare `fstat` of the reader's own descriptor with the hashed identity at the first check, plus a path-swap test (Unit 005 V15).

### 15.5 Still not done

- No Unit 005 implementation or hardware execution.
- No production CUDA, WSI download, real-cohort work or SurGen retraining.
- No SPEC-008 or C2-bound change, and no default identity-version change.
- No SPEC-010 or SPEC-011 work.
- No commit or push.

C2 stays paused and Phase D has not started.
