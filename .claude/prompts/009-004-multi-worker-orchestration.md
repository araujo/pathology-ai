# TASK-009-004 — Multi-Worker Orchestration (SPEC-009 Unit 004)

**Status:** Authorized with conditions (2026-12-03; Q-O1 … Q-O8 answered in the spec §12) and **implemented** (committed as `151304a`). Report: `.claude/reports/009-004-multi-worker-orchestration.md`. G9-ORCHESTRATION **APPROVED WITH CONDITIONS** (2026-12-04).
**Closes:** G9; implements conditions S-6, I-9 (consumer side), N-10, N-11, N-12
**Gate on completion:** G9-ORCHESTRATION (PENDING)
**Baseline:** the Unit 003 commit (G9-NUMERICS approved with conditions)

## 1. Authoritative documents

1. The Unit 004 spec (the design).
2. The Unit 001–003 reports and their gate conditions: S-1 … S-9, I-1 … I-11, N-1 … N-12.
3. ADR-009A, ADR-009B and ADR-009C.

## 2. Hard constraints

**Default and execution**
- No change to the identity-version default (still 1).
- No production CUDA. CUDA jobs are possible only under registry authorizations, and run only on hardware in Unit 005.

**What orchestration never does**
- Change numerics, batch configuration or profiles on retry.
- Bypass the artifact locks or claims.
- Continue a partial artifact on another device.
- Replace a corrupt artifact automatically.

**Dependencies:** standard library only (`sqlite3`, `subprocess`, `os`, `signal`, `shutil`). No Redis, Celery, Kubernetes or Slurm.

**Process rules**
- The supervisor never imports torch or initializes CUDA.
- Workers are launched with `exec`, never `fork`.

**Data and governance**
- No WSI download and no real-cohort run; synthetic slides and synthetic GPU inventories only.
- SPEC-008 and C2-bound files untouched.
- C2 paused, Phase D unstarted.
- No commit or push without authorization.

## 3. Implementation steps

| # | Step | Expected files |
|---|---|---|
| 1 | `JobSpec`, job identity, state enum and transition table; typed codes (`STORAGE_CAPACITY`, `DEVICE_ASSIGNMENT_MISMATCH`, `JOB_*`) | `domain/orchestration.py`, `domain/errors.py` |
| 2 | SQLite ledger: schema migrations (`ledger/1`), compare-and-set transitions, reservations, events; network-filesystem refusal | `infrastructure/ledger.py` |
| 3 | GPU inventory (`nvidia-smi` parsing; fake inventory for tests), slots by UUID | `infrastructure/gpu_inventory.py` |
| 4 | Worker entry point: job execution inside one numerical context; heartbeat and result protocol; device-assignment verification; storage monitor before commits; cooperative cancellation | as built: `infrastructure/worker.py`, `infrastructure/attempts.py`, `plugins/models/device_assignment.py`, `bootstrap.py` (workloads), `cli.py` (`orchestrate_worker_main`) |
| 5 | Supervisor: admission (disk, slot, authorization), spawn (environment per §4.2), monitoring, retry classification (§6), reconciliation (§3.5), contamination handling | as built: `infrastructure/supervisor.py`, `infrastructure/worker_processes.py`, `infrastructure/reconciliation.py`, `infrastructure/orchestration_status.py` (policy pure in `domain/orchestration.py`; see spec §13) |
| 6 | CLI `pathology-ai-orchestrate` (submit, run, status, inspect, cancel, reconcile, report) | `cli.py`, `pyproject.toml` (script) |
| 7 | Tests O1–O17; hardware tests (1/2/4/8/16 GPUs) as `cuda` / `multi_gpu` definitions | `tests/…` |

## 4. Verification

The commands are the same as for Unit 003, plus:
- `-m stress` for O1, O2 and O15;
- simulated-GPU runs;
- a check that the supervisor never imports torch (`sys.modules` audit).

## 5. Acceptance (G9-ORCHESTRATION)

- Spec §11.1 passes on this host; §11.2 is BLOCKED BY HARDWARE.
- Every earlier suite and golden passes; the C2 binding and smoke artifacts are unchanged; ruff and strict mypy are clean.
- Report `.claude/reports/009-004-multi-worker-orchestration.md`.

## 6. Stop condition

Stop after the report. Wait for G9-ORCHESTRATION. Do not start Unit 005.

## 7. Implementation record (2026-12-03)

**Done:** steps 1–7. The as-built file list, deviations and evidence are in the report. Validation followed §4: unit, contract, integration, stress, hard-kill and simulated-GPU runs, plus the `sys.modules` torch audit of a supervisor process.

**Not done, by design**
- Unit 005: real NVIDIA runs; the §11.2 definitions are BLOCKED BY HARDWARE.
- Destructive corrupt-artifact recovery (Q-O5).
- Reusable workers (Q-O2).
- No commit or push.

## 8. Review completion (2026-12-03)

The architecture review kept G9-ORCHESTRATION PENDING with conditions **O-C1 … O-C6**.

**Design.** Unit 004 spec §14.

**New and changed files**
- New: `infrastructure/job_inputs.py`, `infrastructure/storage_pools.py`.
- Changed: `domain/orchestration.py` (job/2, `MILWork.inputs`, wall-time validation, `pipeline_digest`); `infrastructure/ledger.py` (ledger/2); `infrastructure/supervisor.py` (deadlines, binding-aware reconciliation, pool authority); `infrastructure/reconciliation.py`; `infrastructure/gpu_inventory.py` (namespace modes); `infrastructure/locking.py` (`file_mode`, `SharedFileLock`); `infrastructure/worker.py` (source re-checks, workspace); `infrastructure/mil_config.py` (`source_bytes`, dataset/split builders); `domain/execution.py` (O-C6); `bootstrap.py`; `cli.py`.

**Tests**
- New: `tests/integration/test_orchestration_completion.py`, `tests/unit/test_job_inputs.py`.
- Extended: process and namespace contract tests, continuation-policy tests, domain tests.

**Scope.** No Unit 005 work. No commit or push.
