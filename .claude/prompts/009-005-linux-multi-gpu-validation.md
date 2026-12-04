# TASK-009-005 — Linux and Multi-GPU Validation (SPEC-009 Unit 005)

**Status:** Step 0 and the code part of step 5 are **TASK-009-005-A, authorized and implemented (2026-12-04)**; report `.claude/reports/009-005-A-implementation-report.md`. **Unit 005-A APPROVED WITH CONDITIONS (2026-12-04); C-A1 … C-A5 completed and committed locally.** Unit 005-B starts with the Tier 1 script `.claude/architecture/009-005-B-tier1-inventory.sh` once authorized; Unit 005-C adds the Linux WSI-integrity acceptance L01–L07 (spec §13.4). Steps 1–4 and 6–11 (005-B/005-C: anything on the target host, hardware execution, checkpoint or WSI download, real-UNI runs) remain **not authorized**. Approved decisions: spec §11.0.
**Closes:** the CUDA items of SPEC-009. Conditions S-1, S-8, I-1, I-2, N-1 … N-3, N-7, O-G1 … O-G5.
**Gate on completion:** G9-GPU-VALIDATION (PENDING)
**Baseline:** the Unit 004 commit of record (`151304a` on `main`, Q-V13), plus the gate-ledger follow-up commit if authorized.

## 1. Authoritative documents

1. `.claude/specs/009-005-linux-multi-gpu-validation.md` (this unit's design).
2. `.claude/architecture/009-005-hardware-inventory-checklist.md` and `.claude/architecture/009-agdx-deployment-runbook.md`.
3. SPEC-009 §12 gate conditions: S-1 … S-9, I-1 … I-11, N-1 … N-12, Q-O1 … Q-O8, O-G1 … O-G6.
4. The Unit 003 spec §11 (H1–H8) and the Unit 004 spec §11.2 (1/2/4/8/16 GPUs).
5. ADR-009A, ADR-009B and ADR-009C.

## 2. Hard constraints

**Execution**
- Engineering hardware validation only, under a committed registry authorization. No production CUDA (N-6), and no scientific execution.
- No change to the default identity version (still 1), to numerical policies or to compatibility policies. No relaxed tolerance without an architecture decision.
- No DDP, no distributed MIL training, no multi-node.

**Data**
- Synthetic tiles and synthetic slides (tiers A/B). Tier C only with its own transfer authorization.
- No SurGen or cohort slide, and no SurGen retraining.

**Host**
- No driver or system change. Provisioning is limited to what the runbook §3 lists, done by the operator.

**Governance**
- SPEC-008, the C2-bound files and the C2 run stay untouched. C2 stays paused; Phase D stays unstarted.
- Evidence is redacted (spec §10) and persisted in the repository. No restricted data, weights, embeddings or checkpoints are committed.
- No commit or push without authorization.

## 3. Steps

| # | Step | Where | Output |
|---|---|---|---|
| 0 | **Done in 005-A.** Pre-Unit-005 fixes on the engineering host: the O-G5 residual (Q-V10: bind the extraction reader to the verified inode, plus test V15); the O-G3 barrier and clock harness (Q-V11, spec §6.4). Full suites green on macOS | engineering host | code + tests; evidence |
| 1 | Tier 1 inventory on each candidate host; redacted record; reviewer go/no-go (Q-V1) | AGDX | `evidence/009-005-inventory/` |
| 2 | Environment install at the approved commit (runbook §2); Tier 2 inventory | AGDX | install log; profile record |
| 3 | Operator provisioning of the shared namespace and two test accounts (runbook §3) | AGDX | `stat` record |
| 4 | **V14:** S-1 Linux certification: full suite, stress (100 trials) and hard-kill on ext4/xfs | AGDX (CPU) | suite summaries |
| 5 | **Code done in 005-A**: H1–H8 and G1–G16 bodies executable; B03/B04 pair selection fixed; B01 re-expressed (Q-V3); V01–V15 added; catalog `tests/hardware_support.CATALOG`. Running them is 005-B | engineering host (code), AGDX (run) | tests |
| 6 | B01–B12 and V01–V07: single-GPU and pairwise hardware tests | AGDX | result table, digests, H1 distribution |
| 7 | Real-UNI workload (spec §7) under the authorization: checkpoint verification, then H1, H2, H7, H8 | AGDX | measurements |
| 8 | V08–V13: supervisor crash, multi-user (two accounts), storage pools, timeout under load, pidfd | AGDX | result table |
| 9 | Progressive stages 1/2/4/8/16 (as available): B13–B17 plus the metrics in spec §8 | AGDX | per-stage reports + CSV |
| 10 | Regression on Linux: goldens; v1 verification; default identity version | AGDX | summary |
| 11 | Report `.claude/reports/009-005-linux-multi-gpu-validation.md`; evidence `evidence/009-005-*/`; safe shutdown and artifact retention (runbook §9) | both | report |

## 4. Verification

The commands are those of runbook §7. Every count is reported with its environment (spec §6.2), and every skip reason is listed. BLOCKED BY HARDWARE rows stay blocked and are never reported as passed.

## 5. Acceptance (G9-GPU-VALIDATION)

As in spec §12.

## 6. Stop conditions

- Stop after step 1 if the inventory shows an unsupported configuration, or no free whole GPU.
- Stop immediately on any unexpected numerical result in a bitwise item, any integrity error in an artifact, or any sign that coordination was bypassed. Report it as a finding; do not retry with changed settings.
- Stop after the report and wait for G9-GPU-VALIDATION.
