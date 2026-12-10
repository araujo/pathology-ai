# Project Roadmap — Direction After SPEC-009

**Recorded:** 2026-11-29, at the request of the architecture reviewer (SPEC-009 Unit 001 review). **Updated:** 2026-12-03 (SPEC-009 Unit 004 review §5: researcher experience); 2026-12-06 (priority change: researcher release before AGDX certification; SPEC-010 proposed); 2026-12-09 (TASK-010-004-C: G10-INSTANCE approved with conditions); 2026-12-10 (TASK-011-000: SPEC-010 R1 complete and published; SPEC-011 planning)
**Status:** Direction. SPEC-010 is **accepted with conditions** (G10-ARCHITECTURE approved with conditions, 2026-12-06); Unit 010-001 is complete (G10-DATASET **approved**, 2026-12-07; `c053afe` published); Unit 010-002 (research project contract and `pathology-ai-project`) is complete (G10-PROJECT **approved with conditions**, 2026-12-08; consolidated and published); Unit 010-003 (format conformance) is complete (G10-FORMATS **approved with conditions**; consolidated under C-F1 … C-F5 and published as `bd4a938`, 2026-12-09); Unit 010-004 (independent researcher execution) is **approved** (TASK-011-000, 2026-12-10), G10-INSTANCE **approved**; **SPEC-010 R1 implementation is complete** and published (`5fd3cd1` + documentation closure, fast-forward from `bd4a938`). G10-RELEASE-CPU, G10-RELEASE-GPU and G9-GPU-VALIDATION are **pending** (no operational AGDX release, no scientific validation claim); Units 010-005, 010-006 are not authorized. **SPEC-011 (Researcher Experience and Experiment Usability)** is in architecture planning (TASK-011-000, `.claude/prompts/011-000-spec-010-closure-and-researcher-experience.md`); no SPEC-011 implementation is authorized before G11-ARCHITECTURE.

## Current position (2026-12-06)

| Item | State |
|---|---|
| SPEC-008 (SurGen MSI) | The **historical experimental baseline**. Phase C2 is paused (2 of 5 pilot WSIs pinned); Phase D has not started. The technical smoke E2E run passed (report 008-smoke-e2e) |
| SPEC-009 (multi-GPU execution) | Units 001–004 approved with conditions. Unit 005-A approved and published. Units **005-B and 005-C deferred** (AGDX inventory, deployment and hardware validation). **G9-GPU-VALIDATION: PENDING.** Multi-GPU execution is NO-GO; production CUDA remains prohibited (N-6) |
| SPEC-010 (multi-tissue onboarding, generic training) | **Accepted with conditions**: `.claude/specs/010-multi-tissue-dataset-onboarding.md`, ADR-010A/B, report 010-readiness-assessment, TASK-010-001. G10-ARCHITECTURE approved with conditions (D-1 … D-15, C-D1 … C-D5). Unit 010-001 complete (G10-DATASET approved, 2026-12-07). Unit 010-002 complete (G10-PROJECT approved with conditions, 2026-12-08). Unit 010-003 complete (G10-FORMATS approved with conditions; C-F1 … C-F5 consolidated and published, TASK-010-004). Unit 010-004 approved (TASK-011-000), G10-INSTANCE approved; **R1 implementation complete and published**; G10-RELEASE-CPU / -GPU pending |
| SPEC-011 (researcher experience) | Architecture planning (TASK-011-000): thin researcher runner + Makefile over `pathology-ai-project` / `pathology-ai-dataset`, preflight and readiness, dataset EDA, templates, Portuguese documentation, researcher acceptance. STOP at G11-ARCHITECTURE |
| Default identity version | 1 |

## Priority change (2026-12-06)

The immediate objective is now a **generic framework that researchers use independently** to train models on different tissues and diseases. AGDX hardware certification is **deferred**, not abandoned:

0. **Review decisions (2026-12-06):** `c8aa285` is the accepted published baseline. 005-B and 005-C are deferred **until the researcher deployment phase**; AGDX inventory is not a prerequisite for SPEC-010 or SPEC-011 development. **F-B7 is a mandatory correction before hardware certification** and is not resolved in SPEC-010 (it blocks no framework contract). Instances use only GPUs the notebook environment grants and never assume access to every physical GPU. G9-GPU-VALIDATION stays PENDING (SPEC-009 §12 P-1 … P-4).
1. **SPEC-010 first.** Dataset contract, task binding, project contract, format coverage and independent-instance execution (units 010-001 … 010-004 form the first researcher release, R1).
2. **AGDX is reached through notebooks with a terminal, not SSH.** Each researcher runs an independent logical instance. No central application, API, server or experiment-management service; no administrator privileges or operator-managed shared lock directory assumed (ADR-010B).
3. **Deferral does not certify NVIDIA execution.** Until G9-GPU-VALIDATION passes and a scientific-CUDA authorization exists, the only scientific execution mode is identity v1 on CPU. R1 can therefore be accepted on CPU (**G10-RELEASE-CPU**). Cohort-scale foundation-model extraction on AGDX needs **G10-RELEASE-GPU** = G10-RELEASE-CPU + G9-GPU-VALIDATION + authorization, which requires F-B7 corrected and 005-B and 005-C resumed in the researcher deployment phase.
4. **Multilabel and ordinal classification** follow R1 (units 010-005, 010-006).

```text
SPEC-010 R1 (010-001..004, COMPLETE) ──▶ SPEC-011 (researcher experience; planning) ──▶ G10-RELEASE-CPU (pending)
                                     │
researcher deployment phase: F-B7 fix ─▶ 005-B ─▶ 005-C ─▶ G9-GPU-VALIDATION ─┴─▶ G10-RELEASE-GPU (AGDX GPU research)
```

## Direction

1. **SurGen stays the historical baseline.**
   - Full SurGen retraining is **not planned**.
   - Nothing in SPEC-008 is changed by this direction: its protocol values, decision ledger, manifests and the C2 binding stay as they are.
   - The paused C2 run and Phase D keep their own authorization requirements.
2. **After SPEC-009,** the next proposed milestone is **multi-tissue dataset onboarding**.
3. **AGDX** will be used to train new disease-specific models.
4. **Initial candidate cohorts:** lung, kidney, breast and prostate.
5. **Dataset selection, licensing and scientific protocols stay per cohort / per research project.** SPEC-010 (proposed 2026-12-06) supplies the generic framework for them; it selects no cohort and authorizes no download.

## Future product requirement: independent research projects (recorded 2026-12-03)

The framework must support independent research projects **without source-code changes**. A researcher should eventually be able to:

1. Create a project from a template.
2. Point the project configuration at a local WSI dataset.
3. Configure labels, splits, encoder, MIL architecture and training parameters.
4. Run `make validate`.
5. Run `make train`.
6. Obtain a trained model, predictions, evaluation metrics and reproducible experiment reports.

**Shared infrastructure.** ~~Several researchers submit independent projects to the shared GPU infrastructure.~~ **Superseded 2026-12-06:** each researcher runs an independent instance in their own notebook environment, with no shared service or operator lock namespace (ADR-010B). The SPEC-009 managed multi-user deployment remains available where an operator provides it. GPU use for scientific work still waits for G9-GPU-VALIDATION.

**The Makefile** is a thin operational interface over the existing CLIs and declarative configuration. It is not a scientific implementation layer: no protocol value, identity, numerical setting or scientific decision lives in it.

**Milestones.** *Historical wording (2026-12-03/06) kept below; current state:* SPEC-010 R1 is complete (2026-12-10); SPEC-011 is in architecture planning (TASK-011-000), not implemented:

| Milestone | Scope |
|---|---|
| SPEC-010 — Multi-Tissue Dataset Onboarding and Generic Training Framework | **Proposed 2026-12-06.** Canonical dataset contract, task binding, research project contract and CLI, format coverage, independent researcher instances |
| SPEC-011 — Researcher Experience and Experiment Usability (renamed by TASK-011-000; earlier "and Project SDK") | Project templates, `make setup / init / validate / train / evaluate / report` as thin wrappers over `pathology-ai-project`, reproducible reports. Multi-researcher *submission to a shared service* is replaced by independent instances (ADR-010B) |

**Unchanged.** SurGen remains the historical baseline. Future AGDX training targets new diseases and tissues, not SurGen retraining.

## Dependencies SPEC-010 inherits

- The SPEC-009 identity and compatibility contracts (Unit 002) and strict numerics (Unit 003), so that models from different cohorts and GPUs are comparable and never silently mixed.
- The SPEC-009 storage safety (Unit 001), and the disk-capacity preflight and monitoring of Unit 004, for cohort-scale extraction.
- The SPEC-008 governance patterns: an owner decision ledger, pinned sources, immutable manifests, group-aware splits, test isolation and licence evidence. Each new cohort needs its own licence and data-permission record before any download.

## Open points (status 2026-12-06)

- ~~What "AGDX" denotes~~: the computational environment researchers reach through notebooks with a terminal; facts about it remain UNVERIFIED until 005-B resumes.
- Per-cohort sources, licences and permitted uses: still per dataset; `dataset/1` makes licence and access terms mandatory fields (ADR-010A). Each public dataset needs its own permission record before any download.
- WSI formats: Unit 010-003 (G10-FORMATS approved with conditions): Aperio JPEG single/multi-level and JPEG 2000 33005/33003 multi-level real-fixture validated and scientifically eligible; generic TIFF `unverified` (JPEG/YCbCr validated except spatial metadata), engineering extraction only (C-F3); no complete target dataset certified (`010-format-compatibility.md`).
- Endpoints and label authorities per disease: per research project (task binding), not in the framework.
- Compute: CPU-only scientific execution until G9-GPU-VALIDATION (report 010 §9).
- Decisions D-1 … D-15 for G10-ARCHITECTURE: report 010 §12; review decisions in §13.
