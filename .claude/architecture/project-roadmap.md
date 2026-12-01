# Project Roadmap — Direction After SPEC-009

**Recorded:** 2026-11-29, at the request of the architecture reviewer (SPEC-009 Unit 001 review)
**Status:** Direction only. Nothing here is specified, authorized or implemented.

## Current position

| Item | State |
|---|---|
| SPEC-008 (SurGen MSI) | The **historical experimental baseline**. Phase C2 is paused (2 of 5 pilot WSIs pinned); Phase D has not started. The technical smoke E2E run passed (report 008-smoke-e2e) |
| SPEC-009 (multi-GPU execution) | Unit 001 accepted (G9-STORAGE, approved with conditions). Unit 002 in planning. Units 003–005 unauthorized. Multi-GPU execution is NO-GO |

## Direction

1. **SurGen stays the historical baseline.**
   - Full SurGen retraining is **not planned**.
   - Nothing in SPEC-008 is changed by this direction: its protocol values, decision ledger, manifests and the C2 binding stay as they are.
   - The paused C2 run and Phase D keep their own authorization requirements.
2. **After SPEC-009,** the next proposed milestone is **multi-tissue dataset onboarding**.
3. **AGDX** will be used to train new disease-specific models.
4. **Initial candidate cohorts:** lung, kidney, breast and prostate.
5. **A separate, future specification** covers dataset selection, licensing, WSI format validation and scientific protocols, per cohort. It is **not** written or implemented now.

## Dependencies the future milestone inherits

- The SPEC-009 identity and compatibility contracts (Unit 002) and strict numerics (Unit 003), so that models from different cohorts and GPUs are comparable and never silently mixed.
- The SPEC-009 storage safety (Unit 001), and the disk-capacity preflight and monitoring of Unit 004, for cohort-scale extraction.
- The SPEC-008 governance patterns: an owner decision ledger, pinned sources, immutable manifests, group-aware splits, test isolation and licence evidence. Each new cohort needs its own licence and data-permission record before any download.

## Open points for that future specification (not to be resolved now)

- What "AGDX" denotes in this repository's terms (platform, dataset or programme), and its governance.
- Per-cohort sources, licences and permitted uses.
- The WSI formats and scanners involved, and whether the reader conformance matrix needs extending.
- Endpoints and label authorities per disease.
- Compute and storage budgets, and whether multi-GPU execution is required (depends on G9-GPU-VALIDATION).
