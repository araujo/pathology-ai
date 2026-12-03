# TASK-009-003 — Numerical Reproducibility (SPEC-009 Unit 003)

**Status:** Completed. Accepted at G9-NUMERICS (approved with conditions on 2026-12-03; N-1 … N-12). The decisions Q-N1 … Q-N9 are in spec §13. Report: `.claude/reports/009-003-numerical-reproducibility.md`.
**Closes:** G6 (accelerator RNG), G7 (deterministic CUDA preflight), G8 (strict FP32), and I-9 (declarative v2 configuration) if Q-N5 is approved
**Gate on completion:** G9-NUMERICS (PENDING)
**Baseline:** `main` at `3faa19d` (Unit 002, accepted at G9-IDENTITY with conditions)

## 1. Authoritative documents

1. `.claude/specs/009-003-numerical-reproducibility.md`: **the** design for this task.
2. ADR-009B (D1–D9, D8a–D8c); ADR-009A (D9); ADR-009C (D7–D8).
3. The Unit 001 and Unit 002 reports (`009-001-…`, `009-002-…`) and the G9-IDENTITY conditions I-1 … I-11 (SPEC-009 §12).

## 2. Hard constraints

**Do not change**
- The default identity version (I-4).
- Any v1 behaviour (I-10): no numerical flag set and no RNG change on v1 paths. L1 tests this.
- Any v1 or Unit 002 golden digest.

**CUDA**
- CUDA v2 execution stays refused at the pipeline and service entry points (I-6, Q-N1).
- The enforcement path is tested here on CPU and MPS. On CUDA it is tested only through the `cuda` / `multi_gpu` hardware tests, which are BLOCKED BY HARDWARE.

**Precision**
- New `fp32_precision` API only. Never `allow_tf32`, and never `set_float32_matmul_precision`.

**Dependencies:** standard library and torch only.

**Data and governance**
- No WSI download and no real-cohort extraction or training; synthetic fixtures only.
- SPEC-008 and C2-bound files untouched.
- C2 paused, Phase D unstarted.
- No commit or push without authorization.

## 3. Step 0 — Baseline

1. HEAD is `3faa19d` and the tree is clean.
2. Run both full suites and record the counts. Expected: 879/57 in the default environment, 880/56 with the SurGen roots.
3. Record the C2 binding SHA-256 (`14fd2818…3039`) and the smoke listing.

## 4. Implementation steps

| # | Step | Files (expected) |
|---|---|---|
| 1 | Policy definition `strict-fp32@1` (the target settings per device kind, §4.2); `execution-profile/2` with the enforced key sets; `/1` kept readable (Q-N2) | `domain/execution.py` |
| 2 | Typed errors: `NumericalPreflightError`, `NumericalPolicyError`, `NumericalPolicyViolationError`, `NumericalContextConflictError`, `NumericalContextRestoreError`, `NondeterministicOperationError`, and `LegacyExecutionRefusedError` (only if Q-N6 is approved) | `domain/errors.py` |
| 3 | `NumericalContext`: preflight, acquire, save, apply, verify, attest, check, release; registry, nesting, conflicts, fork guard; start-time capture of `CUBLAS_WORKSPACE_CONFIG`; SDPA math pinning on CUDA (Q-N3) | `plugins/models/numerics.py` (new) |
| 4 | The observer accepts an attestation and reports enforced numerics only from it; it refuses a stale or foreign attestation | `plugins/models/runtime_profile.py` |
| 5 | `require_qualified`: CUDA requires runtime source and enforced numerics; `refuse_unenforceable` **stays** for CUDA at the entry points (I-6) | `domain/execution.py` |
| 6 | UNI and `TorchEncoder`: v2 runs inside the context (§6 initialization order), with dtype and device verification on entry, `check()` before every commit and before finalize, and nondeterministic operation errors wrapped | `plugins/models/torch_runtime.py`, `plugins/models/uni.py`, `plugins/models/fixture.py`, `plugins/embedding/operations.py`, `plugins/embedding/streaming.py` (commit hook) |
| 7 | MIL: v2 RNG isolation (§5.1) and v2 training inside the context, with an epoch check and a check before publication. v1 path untouched | `plugins/mil/torch_models.py`, `plugins/mil/__init__.py`, `application/mil_training.py` |
| 8 | Declarative v2 (Q-N5): new pipeline definitions `*.v2.yaml` (v1 files untouched); `mil-experiment-config/2` with load-time validation; CLI summaries | `pipelines/*.v2.yaml` (new), `infrastructure/mil_config.py`, `infrastructure/config.py`, `cli.py` |
| 9 | Legacy: limitation `legacy-accelerator-rng-not-isolated` on v1 MPS/CUDA MIL checkpoints **only if Q-N4 approves adding it** (it changes v1 descriptors, so new v1 checkpoint ids). Otherwise documentation only. v1 CUDA refusal only if Q-N6 is approved | as approved |
| 10 | Goldens: an enforced-profile golden fixture (`goldens-v2-enforced.json`); v1 and Unit 002 goldens unchanged | `tests/` |

## 5. Tests

Implement every row of spec §10 on this host, and every row of §11 as `cuda` / `multi_gpu` tests (BLOCKED BY HARDWARE here).

**New test files (expected):**
- `tests/unit/test_numerical_context.py` (N1–N6, P1);
- `tests/unit/test_mil_rng_isolation.py` (R1–R5);
- `tests/integration/test_numerics_v2_pipeline.py` (E1–E4);
- `tests/integration/test_numerics_mil_v2.py` (E5);
- `tests/integration/test_numerics_hardware.py` (H1–H8);
- `tests/integration/test_declarative_v2.py` (§8);
- extensions to `test_storage_format_preservation.py` (G1).

**MPS-dependent tests** skip with a reason if MPS is absent; they are not hardware-blocked, because MPS is optional.

## 6. Verification

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy
caffeinate -dimsu uv run pytest -q -rs
PATHOLOGY_AI_SURGEN_UPSTREAM=~/projects/SurGen-Dataset PATHOLOGY_AI_SURGEN_LEGACY=../digital-pathology \
  caffeinate -dimsu uv run pytest -q -rs
PATHOLOGY_AI_STRESS_TRIALS=100 caffeinate -dimsu uv run pytest -q -m "stress or hardkill"
PATHOLOGY_AI_SMOKE_E2E_ROOT=… PATHOLOGY_AI_SMOKE_E2E_LISTING=… uv run pytest -q tests/integration/test_smoke_e2e_artifacts.py
.venv/bin/python projects/cohorts/surgen-msi/c2-pilot/c2_preflight.py --print-binding | shasum -a 256
```

## 7. Acceptance (G9-NUMERICS)

Spec §12, plus:
- a report `.claude/reports/009-003-numerical-reproducibility.md` with the environment, counts per environment, matrix rows 1.x and 3.x updated, goldens, deviations, limitations, the §3.3 statement of what in-process protection cannot catch, and a recommended gate decision.

## 8. Stop condition

Stop after the report. Wait for G9-NUMERICS. Do not start Unit 004.
