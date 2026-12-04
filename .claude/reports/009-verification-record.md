# SPEC-009 Verification Record — Smoke E2E Artifacts and Evidence Retention

**Status:** durable record (repository file). It replaces scratchpad-only evidence for the SPEC-009 gates.
**Created:** 2026-12-03, Unit 004 implementation, under the Unit 004 authorization's evidence conditions.
**Scope:** the read-only technical smoke E2E artifacts used as a regression baseline by every SPEC-009 gate.

**Contents and exclusions**
- Contains: relative paths, SHA-256 digests and repository commits only.
- Excludes: host paths, pixel data, labels, embeddings and other restricted data.
- The smoke pipeline was **not** rerun for this record.

## 1. Evidence-retention gap (Unit 001)

**What was lost.** The Unit 001 baseline listing of the smoke E2E run directory was kept only in a session scratchpad. That listing held the per-file SHA-256 of all 200 files, captured before Unit 001. It was lost between sessions.

**Consequences**
- The comparison "Unit 001 baseline listing vs current listing" **cannot be repeated**.
- Gates G9-STORAGE, G9-IDENTITY and G9-NUMERICS each recorded the smoke artifacts as unchanged. The pre-Unit-001 listing behind those statements is no longer available for independent re-verification.

**What remains is partial evidence.** It is **not equivalent** to the original comparison:

| Evidence | What it shows | What it does not show |
|---|---|---|
| No entry of the run directory has a modification time later than the run (2026-11-11) | Nothing in the directory was rewritten, appended to or added after the run | Content equality: a timestamp is not a digest, and timestamps can be preserved or reset |
| The run's own `steps.sha256` re-verifies 10 of its 11 entries | Those 10 bound inputs and outputs match what the run recorded | The other ~190 files of the run directory: `steps.sha256` covers only the steps' declared files |
| The opt-in smoke test passes: 5 stores finalized, both checkpoints equal, tree unchanged *during* the test | The artifacts are internally consistent and verifiable today | That they are byte-identical to the pre-Unit-001 state |

**Corrective rule, from Unit 004 on.** Gate evidence is persisted in repository files (this record and `.claude/reports/evidence/`). It never depends only on a scratchpad.

## 2. New durable baseline: `a680a938…`

| Item | Value |
|---|---|
| Listing file | `.claude/reports/evidence/009-smoke-e2e-listing-a680a938.sha256` |
| Files listed | 200 (relative paths `./…`, SHA-256 per file) |
| SHA-256 of the listing | `a680a938202ad76d0f65cbadab675c3b419011870e1147ed347d4c1c2073b704` |
| First captured | 2026-12-03, Unit 003 consolidation (then scratchpad only) |
| Persisted and re-derived | 2026-12-03, Unit 004 (identical) |

**Reproduction (read-only).** Run this in the smoke run directory. Its location is operator-specific and not recorded here.

```bash
find . -type f | LC_ALL=C sort | tr '\n' '\0' | xargs -0 shasum -a 256 | shasum -a 256
# expected: a680a938202ad76d0f65cbadab675c3b419011870e1147ed347d4c1c2073b704
```

Each later gate compares against this baseline. A difference must be explained file by file from the listing.

**What this baseline is not.**
- It is **not a reconstruction** of the lost Unit 001 evidence. It was captured on 2026-12-03, after Units 001–003.
- It attests the state of the smoke artifacts from that date on, and nothing about their state before Unit 001.
- The Unit 001–003 statements that the smoke artifacts were unchanged keep the limitation recorded in §1.

## 3. `cohort.yaml` discrepancy in the smoke run's `steps.sha256`

The run's `steps.sha256` records `projects/cohorts/surgen-msi/cohort.yaml` with a hash that matches no committed version:

| Version | SHA-256 |
|---|---|
| Recorded by the smoke run (2026-11-11) | `068cf5503d2f1bc0d186c2a83f8fc7b16804cf4c281be85c042ec22c0974d312` |
| `b07009f` (2026-11-02) | `8b48207318415f47956746555df8b5ddef1b71de74f720493c12b0239695eca0` |
| `8df84d0` (2026-11-02, D-10) | `58513c75171e564f992428b5a5fe2551850a5bc1b17b676f4a71eb0d4d81c16d` |
| `e8d3d2f` (2026-11-13, D-11/D-12), and every later commit including `73fd6fc` and `4ee806f` | `78bf7a15ed8f9b7d1edff957328cceb811e233a66ba4a47fbd7490cd4608248c` |

**Explanation**
- The smoke run hashed an **uncommitted working draft** of `cohort.yaml`, from between `8df84d0` and `e8d3d2f`.
- The final form was committed on 2026-11-13. The difference between `8df84d0` and `e8d3d2f` is 39 added lines (D-11/D-12).
- The file has been unchanged since `e8d3d2f`, throughout SPEC-009.
- It is **not** among the C2-bound files. The C2 binding (`14fd2818…3039`) does not include it.

**Residual limitation.** The exact draft that the smoke run read cannot be reconstructed from the repository. The smoke artifacts are engineering evidence only (D-11/D-12), so this does not affect any scientific artifact.

## 4. Verification log

| Date | Gate / unit | Listing compared to `a680a938…` | C2 binding | Notes |
|---|---|---|---|---|
| 2026-12-03 | Unit 003 consolidation | captured | `14fd2818…3039` | Baseline captured (scratchpad) |
| 2026-12-03 | Unit 004 implementation | identical (re-derived before and after the final test runs) | `14fd2818…3039`, identical | Persisted in the repository; run summaries in `evidence/009-004-runs/` |
| 2026-12-03 | Unit 004 review completion (O-C1 … O-C6) | see `evidence/009-004-completion/` | per-file check of all 11 bound files: identical | Run summaries, the C2 per-file table and SPEC-008/golden preservation in `evidence/009-004-completion/`. Historical rows above are not rewritten |
| 2026-12-04 | Unit 004 consolidation after G9-ORCHESTRATION approval (HEAD `151304a`) | identical (200 files; re-derived read-only; pipeline not rerun) | `14fd2818…3039`, identical; 11/11 bound files identical | Default suite on `151304a`: 1136 passed / 70 skipped. Table in `evidence/009-004-consolidation/`. O-G6: this baseline attests state from 2026-12-03 on only |
| 2026-12-04 | Unit 005-A implementation (working tree on `151304a`, uncommitted) | identical (200 files; re-derived read-only before the change and at validation; pipeline not rerun) | `14fd2818…3039`, identical; 11/11 bound files identical | Default suite 1252 passed / 86 skipped (32 BLOCKED BY HARDWARE). Evidence in `evidence/009-005-A/`. O-G6 scope unchanged |
| 2026-12-04 | Unit 005-A consolidation after C-A1 … C-A5 (commit `SPEC-009: prepare Linux and NVIDIA hardware validation`) | identical (200 files; read-only after all runs; pipeline not rerun) | `14fd2818…3039`, identical; 11/11 bound files identical | Default 1264 / 95; SurGen + smoke 1266 / 93; stress (100) + hard-kill 230; all first runs green. `evidence/009-005-A/final-*`. O-G6 scope unchanged |
