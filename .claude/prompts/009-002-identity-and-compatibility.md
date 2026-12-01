# TASK-009-002 — Identity and Compatibility (SPEC-009 Unit 002)

**Status:** Completed. Accepted at G9-IDENTITY (approved with conditions on 2026-12-01; conditions I-1 … I-11 in SPEC-009 §12). The decisions Q-A1 … Q-A10 are recorded in the Unit 002 spec §11. Report: `.claude/reports/009-002-identity-and-compatibility.md`.
**Closes:** G3 (device identity granularity), G4 (ordinal in the MIL experiment identity)
**Gate on completion:** G9-IDENTITY: APPROVED WITH CONDITIONS (2026-12-01)
**Baseline:** `main` at `bfd6837` (Unit 001, accepted at G9-STORAGE)

## 1. Authoritative documents

1. `.claude/specs/009-002-identity-and-compatibility.md`: **the** design for this task. Where it conflicts with anything below, it wins.
2. ADR-009A (D1–D8), ADR-009C (D1–D6, D5a), ADR-009B §D3–D4 (the numerics fields only).
3. `.claude/reports/009-001-storage-and-concurrency-safety.md` (claims, locks, staging, goldens).

If any of them is missing or contradicts this task, stop and report.

## 2. Hard constraints

**Preserve v1**
- v1 types, parsers, digests, messages and `exact@1` / `exact-any-device@1` are not edited.
- The Unit 001 goldens must reproduce, and every existing test passes unchanged.

**What Unit 002 must not do**
- No numerical enforcement, and no `status = "enforced"` anywhere (that is Unit 003).
- No orchestrator.
- No default switch to v2.
- No migration.

**Unchanged infrastructure**
- Unit 001 locks, claims, staging and the file sets are reused unchanged.
- No new dependency: driver observation uses the standard library (`/proc`, `ctypes`).

**Data and governance**
- No WSI download, no real extraction or training; synthetic fixtures only.
- SPEC-008 and C2-bound files untouched.
- C2 paused, Phase D unstarted, no SurGen retraining.
- No commit or push without authorization.

## 3. Step 0 — Baseline evidence (before code changes)

1. Confirm HEAD is `bfd6837` and the tree is clean, apart from the planning documents.
2. Run both full suites and record the counts. Expected: 773/54 in the default environment, 774/53 with the SurGen roots.
3. Record the C2 binding SHA-256 (`14fd2818…3039`) and the smoke listing (200 files).

## 4. Implementation steps

| # | Step | Files (expected) |
|---|---|---|
| 1 | `ExecutionProfile`, `NumericsProfile`, `ExecutionPlacement` value objects: construction-time sorting and validation, applicability rules per device kind, `unknown` sentinel, `complete` property, `digest` / `ref`, `describe_difference` | `domain/execution.py` (new) |
| 2 | Typed errors: `ExecutionProfileIncompleteError` (`EXECUTION_PROFILE_INCOMPLETE`), `ExecutionProfileUnqualifiedError` (`EXECUTION_PROFILE_UNQUALIFIED`) | `domain/errors.py` |
| 3 | `RuntimeObserver` port (`observe(device: str) -> tuple[ExecutionProfile, ExecutionPlacement]`). Torch adapter: CUDA device properties, `torch.version.cuda`, cuDNN, cuBLAS distribution, driver via `/proc/driver/nvidia/version` then NVML `ctypes`; Apple chip and macOS major.minor; CPU brand, BLAS_INFO and threads. Numpy adapter for the reference encoder. Numerics read back with `status="observed"`, `policy="unenforced"` | `ports/__init__.py`, `plugins/runtime_profile.py` (new; imports torch lazily) |
| 4 | `EmbeddingRunIdentityV2`, `EmbeddingManifestV2`; `EmbeddingStoreHeader.identity` union with a schema-consistency check; schema constants `/2` | `domain/embedding.py` (additions only) |
| 5 | Store version dispatch in `header_from_body` and in manifest verification (header/manifest major agreement); unknown schema gives a typed refusal | `infrastructure/embedding_store.py` |
| 6 | Embedding operation: `identity_version` configuration (default 1). For v2: observe the profile, apply the completeness rule (C1) and the CUDA qualification rule (C2) **before any patch is read**, build the v2 identity and manifest, and put the placement in `encoder_resources` only | `plugins/embedding/operations.py` |
| 7 | `EmbeddingCompatibilityV2` and `exact@2` in `COMPATIBILITY_POLICIES`; v1/v2 cross-refusal; field-naming differences | `domain/mil.py` (additions), `application/mil_dataset.py` |
| 8 | `NumpyBagSource.describe` returns the identity union and `store_schema` | `infrastructure/mil_bags.py`, `domain/mil.py` (`EmbeddingBagInfo`) |
| 9 | `ExperimentSpecV2` (bare device kind; `execution_profile`), `CheckpointDescriptorV2` (`mil-checkpoint/2`); checkpoint descriptor dispatch by schema | `domain/mil_training.py` (additions), `infrastructure/mil_artifacts.py` |
| 10 | `MILTrainingService.experiment(..., identity_version=…)` (an `exact@2` dataset requires v2, an `exact@1` dataset requires v1); `train(..., placement=None)` with the profile-vs-observed check (T13); `TrainingOutcome.placement`. The Unit 001 claim wraps exactly as today | `application/mil_training.py` |
| 11 | MIL factory `runtime()` stays as it is for v1. v2 takes its profile from the observer | `plugins/mil/__init__.py` |
| 12 | Configuration and CLI: `identity_version` in the embedding operation and the MIL experiment config (`mil-experiment-config/1` keeps v1 by default; a new key, validated); summaries print the placement | `infrastructure/mil_config.py`, `cli.py` |
| 13 | v2 golden capture (synthetic fake-CUDA profile on CPU stores) into `tests/fixtures/spec009/goldens-v2.json`; extend `tests/storage_goldens.py` without changing the v1 sections | `tests/` |

## 5. Tests (map to Unit 002 spec §9)

| File | Covers |
|---|---|
| `tests/unit/test_execution_profile.py` | T3, T5, T6 (construction, canonical form, pinned digests, applicability, unknown handling, permutation stability) |
| `tests/contract/test_identity_v2.py` | T1, T2, T4, T7, T9, T12, T14 (store ids, keys, dataset refusal, dispatch, provenance not digested) |
| `tests/integration/test_identity_v2_pipeline.py` | T1, T6, T7 end to end through `run_embedding` with an injected observer; no patch read on refusal |
| `tests/integration/test_mil_identity_v2.py` | T10, T13 (duplicate detection with the Unit 001 claim; profile mismatch refused) |
| `tests/integration/test_storage_format_preservation.py` (extended) | T8, T11, T15 (v1 goldens unchanged, v2 goldens pinned, default stays v1) |
| `tests/integration/test_identity_v2_hardware.py` | T16, marked `cuda` / `multi_gpu`. Reported as BLOCKED BY HARDWARE here |
| Fresh-process test | T5: the v2 digests from a subprocess equal the in-process ones |

**Rules for the observer:**
- The fake `RuntimeObserver` lives under `tests/` only.
- Production code never accepts an injected profile from configuration; observation is the only source (spec §2.5).

## 6. Verification commands

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy
caffeinate -dimsu uv run pytest -q -rs
PATHOLOGY_AI_SURGEN_UPSTREAM=~/projects/SurGen-Dataset PATHOLOGY_AI_SURGEN_LEGACY=../digital-pathology \
  caffeinate -dimsu uv run pytest -q -rs
caffeinate -dimsu uv run pytest -q -m "stress or hardkill"
PATHOLOGY_AI_SMOKE_E2E_ROOT=~/pathology-ai-data/smoke_e2e/smoke-20261111T130922Z \
  PATHOLOGY_AI_SMOKE_E2E_LISTING=<listing captured in Step 0> \
  uv run pytest -q tests/integration/test_smoke_e2e_artifacts.py
.venv/bin/python projects/cohorts/surgen-msi/c2-pilot/c2_preflight.py --print-binding | shasum -a 256
```

## 7. Acceptance criteria (G9-IDENTITY)

| # | Criterion |
|---|---|
| B1 | T1–T15 pass on this host; T16 is reported as BLOCKED BY HARDWARE, never as passed |
| B2 | Unit 001 goldens reproduced byte for byte; v2 goldens pinned and reproduced in a fresh process |
| B3 | Both full suites green, with zero failures and no existing assertion changed; ruff and strict mypy clean |
| B4 | Unit 001 stress and hard-kill suites green (claims and BUSY behaviour unchanged) |
| B5 | Without `identity_version: 2`, nothing changes: every artifact is v1 and byte-identical |
| B6 | No `status = "enforced"` or `policy = "strict-fp32@1"` is produced by Unit 002 code; every CUDA v2 request fails closed before any read |
| B7 | Smoke E2E artifacts verified read-only and unchanged; C2 binding regenerated identical |
| B8 | Report `.claude/reports/009-002-identity-and-compatibility.md`, containing: the environment; counts per environment; matrix rows 2.x and 7.4 updated; v1 and v2 goldens; the profile schema as implemented; every deviation; limitations; a recommended gate decision |

## 8. Stop condition

Stop after the report. Wait for G9-IDENTITY. Do not start Unit 003.

## 9. Review conditions incorporated (2026-11-30)

**Profiles (Q-A4 … Q-A8, Q-A10)**
- Profiles bind numpy, the CPU thread configuration and the full macOS version and build.
- The driver must be observed consistently, and cuBLAS must be observed as loaded; otherwise the profile is refused.
- Exact GPU model strings are used.

**Separation and defaults**
- Version-domain separation is explicit in every v2 digest (Q-A1).
- Dataset and split schemas are unchanged (Q-A2).
- The default stays v1 (Q-A3).

**Provenance**
- It is persisted append-only per execution under `<root>/.provenance/<identity>/`, never inside an artifact.
- It is linked to the artifact identity, and kept for failed runs too.

**Numerical-policy boundary**
- No TF32, RNG, determinism or enforcement change is made.
- Every CUDA v2 request is refused before the encoder is created, before observation, before the claim and before any patch or training step.
- Synthetic observers live under `tests/` only, and their profiles carry `source = synthetic-test`.
