# TASK-011-000 — SPEC-010 Closure and Researcher Experience Architecture

## 1. Architecture authority

The architect has reviewed and accepted:

- `.claude/architecture/011-researcher-interface-inventory.md`
- `.claude/reports/010-004-implementation-report.md`
- Unit 010-004 consolidation commit `5fd3cd1`.

The following decisions are normative:

- Unit 010-004: APPROVED.
- C-I1 through C-I5: ACCEPTED.
- A1 through A20: ACCEPTED.
- I-1 through I-10: individually RATIFIED.
- DC-1 through DC-4: RATIFIED, subject to the researcher-interface requirements below.
- G10-INSTANCE: APPROVED.
- G10-FORMATS: APPROVED for the validated format and variant scope only.
- SPEC-010 R1 implementation: COMPLETE.
- G10-RELEASE-CPU: PENDING.
- G10-RELEASE-GPU: PENDING.
- G9-GPU-VALIDATION: PENDING.

This is not an operational AGDX release or a scientific validation claim.

Persist this task verbatim before making changes.

## 2. Phase A — Close and publish SPEC-010

Verify that local commit `5fd3cd1` contains the accepted consolidation and that its code and tests match the validated tree.

Accepted validation:

- Default: 1617 passed, 161 skipped.
- Extended: 1670 passed, 108 skipped.
- Extended with all authorized real fixtures: 1730 passed, 48 skipped.
- Zero failures.
- Ruff, formatting and strict mypy clean.
- C2 integrity: 11/11.
- Smoke listing: unchanged.
- Historical identities and storage goldens: unchanged.

Perform the following documentation-only corrections:

1. Update the SPEC-010 gate ledger.
2. Record the individual ratification of I-1 through I-10 and DC-1 through DC-4.
3. Mark A20 and C-I5 as accepted.
4. Correct report §22 using the actual Git diff statistics for `bd4a938..5fd3cd1`.
5. Reconcile the report header and historical sections with the final committed state.
6. Update ADR-010B and the project roadmap.
7. Preserve historical findings, first-run failures and limitations.
8. Clarify that ephemeral storage acknowledgement permits engineering execution only.
9. Reconcile the inventory's engineering-status wording with the actual refusal of research-intended projects containing ineligible formats. Do not imply a silent downgrade to engineering.
10. Correct the proposed wrapper exit-code requirement: direct runners can preserve child exit codes, whereas GNU Make generally returns its own failure code.
11. Reconcile the inventory's identity annotations with the documented distinction between scientific parameters and operational batch sizes, paths and budgets. Inspect the actual identity construction; do not change it.

Do not amend `5fd3cd1` or rewrite history.

Create a separate documentation closure commit. Verify that the closure introduces no runtime or test changes.

Inspect the complete outgoing diff for private paths, credentials, restricted weights, WSIs, embeddings, predictions and other prohibited artifacts.

Publish the accepted consolidation and closure commits through a normal fast-forward push.

If the remote has diverged, STOP. Do not force-push, rebase or silently resolve conflicts.

Record the published SPEC-010 baseline.

## 3. Phase B — Design SPEC-011

Prepare the normative architecture for:

**SPEC-011 — Researcher Experience and Experiment Usability**

The primary objective is to allow independent researchers and students to configure and execute digital pathology experiments without modifying framework source code.

The intended deployment environment is an independent notebook instance accessed through its terminal.

Do not assume SSH access, administrative privileges, persistent notebook storage or exclusive access to host GPUs.

Use the published SPEC-010 baseline and the reconciled researcher interface inventory as the source of truth.

Do not introduce a second scientific pipeline, orchestration subsystem or centralized service.

## 4. Proposed development units

### Unit 011-001 — Researcher Interface and Preflight

Design:

- A thin researcher command runner.
- A Makefile delegating to that runner.
- Explicit independent-instance profile activation.
- Environment and dependency diagnostics.
- Checkpoint preflight.
- Machine-readable readiness checks.
- Accurate project status.
- Explicit stage execution.
- Actionable refusal messages.

### Unit 011-002 — Dataset Preparation and EDA

Design:

- Student-facing dataset and project templates.
- Binary and multiclass examples.
- Official split and generated split examples.
- Explicit `slide_is_patient` limitations.
- UNI research project template.
- Dataset metadata preparation and validation.
- Exploratory data analysis.
- Storage and patch-volume estimates.

### Unit 011-003 — Documentation and HOWTO

Design the complete Portuguese-language researcher documentation.

### Unit 011-004 — Researcher Acceptance

Design acceptance scenarios covering:

- Fresh installation.
- Independent researcher instances.
- Binary and multiclass projects.
- Dataset preparation.
- Explicit stage execution.
- Full pipeline execution.
- Verified embedding reuse.
- Interrupted extraction recovery.
- Interrupted MIL restart.
- Evaluation and report inspection.

Use synthetic engineering fixtures for automated acceptance.

A real research-status run requires separate owner authorization.

## 5. Researcher command contract

Assess and define the following proposed targets:

```text
make help
make install
make doctor
make init
make check
make eda
make plan
make extract
make train
make evaluate
make report
make status
make run
```

Define exact arguments, required variables, prerequisites, outputs and failure semantics.

Requirements:

- Individual stage targets must not execute preceding stages implicitly.
- `make run` is the explicit full-pipeline entry point.
- Define its exact sequence and fail-fast behavior.
- No automatic deletion, migration, repair or replacement of historical artifacts.
- No hidden scientific defaults or automatic configuration changes.
- No automatic dataset or checkpoint downloads.
- No automatic GPU allocation.
- No silent CPU fallback.
- Researcher execution remains CPU-only under the currently approved scientific contract.
- Do not expose operator-only commands through researcher wrappers.
- Direct runner invocations preserve underlying exit codes.
- Makefile failure behavior must be documented accurately.
- Original refusal codes and messages must remain visible.
- Setup and help targets may operate before instance creation, but must not execute experiments or discover GPUs.
- Experiment targets must explicitly activate a valid independent-instance profile.

Do not invent CLI arguments or configuration keys. Any proposed addition must be identified as a new interface requiring approval.

## 6. Mandatory findings to address

### R-11-1 — UNI checkpoint preflight

The current UNI project can pass validate and plan without an available checkpoint.

Design early verification of:

- Effective checkpoint source.
- File existence and readability.
- Adapter-pinned digest.
- Declared digest consistency.
- Local checkpoint authorization requirements.

Support the existing project-level checkpoint binding and `PATHOLOGY_AI_CHECKPOINTS` semantics.

Do not load model weights, initialize CUDA or download files during lightweight diagnostics.

Distinguish lightweight availability checks from full integrity verification.

### R-11-2 — Machine-readable readiness

The existing project validate command can return exit 0 while reporting preflight refusals or extraction blockers.

Define a researcher readiness contract that inspects structured output.

A successful underlying command must not automatically imply experiment readiness.

The researcher check and full-run entry points must refuse to proceed when required prerequisites are missing.

Preserve the existing CLI contract unless an explicit compatibility change is approved.

### R-11-3 — Extraction index status

The existing plan command can describe an unverified extraction index as reusable.

Design a distinction between:

- Missing.
- Present but not verified.
- Verified and compatible.
- Incompatible or corrupt.
- Blocked by missing prerequisites.

Do not claim verified reuse based only on the existence of an index or store.

Keep lightweight status inspection separate from potentially expensive verification.

### R-11-4 — Repeated index verification cost

Current index reuse re-runs tissue detection and patch planning for every eligible slide and re-reads every referenced store.

Design a benchmark to measure:

- Source verification time.
- Tissue detection time.
- Patch planning time.
- Store verification time.
- Total overhead per stage.
- Scaling with slide and patch counts.

Do not implement an optimization in this planning task.

Any future optimization must preserve the complete scientific compatibility chain and require architecture approval if it changes identity or provenance contracts.

### R-11-5 — UNI storage estimation

The current extraction estimate is unavailable for pipelines that do not declare `embedding_dim`.

Investigate whether the existing encoder contract can provide the dimension without loading weights.

Design an estimate based on verified encoder dimensions, precision, patch budgets and documented storage overhead.

Distinguish:

- Raw embedding payload.
- Estimated artifact storage.
- Available filesystem space.
- Storage reserve.
- External notebook quota.

Never describe estimates as reservations or guarantees.

## 7. Dataset preparation and EDA

Design a researcher-facing EDA interface covering, where the data supports it:

- Number of slides and patients.
- Tissue, specimen and site distributions.
- Raw labels and mapped classes.
- Missing and excluded labels.
- Class imbalance.
- Official and generated partitions.
- Patient leakage checks.
- File availability and checksum coverage.
- Detected formats and variants.
- Spatial resolution and missing spatial metadata.
- WSI sizes.
- Estimated patch counts.
- Estimated embedding storage.
- Scientific eligibility and limitations.

Separate metadata-only EDA from operations requiring WSI decoding.

EDA must not train models, generate embeddings or modify source datasets.

Do not use test-set information for model selection or hyperparameter tuning.

Define outputs suitable for student inspection and reproducible experiment records.

Dataset-specific onboarding and certification remain separate activities.

## 8. Documentation requirements

Propose the following documentation structure:

```text
README.md
docs/
  QUICKSTART.md
  HOWTO.md
  CONFIGURATION.md
  DATASET_GUIDE.md
  AGDX_SETUP.md
  EXPERIMENTS.md
  RESULTS.md
  TROUBLESHOOTING.md
  ARCHITECTURE.md
```

Inspect existing documentation before deciding how to integrate this structure.

Student-facing documentation must be in Portuguese.

The HOWTO must explain:

1. Framework architecture.
2. Repository directories and their responsibilities.
3. Independent researcher environment.
4. Installation and dependency setup.
5. Dataset directory structure.
6. `dataset.yaml`.
7. `slides.csv`.
8. `research-project.yaml`.
9. Encoder checkpoint configuration.
10. Tissue detection parameters.
11. Patch dimensions, spacing, stride and selection.
12. Embedding configuration.
13. MIL architectures and hyperparameters.
14. Binary and multiclass classification.
15. Patient-aware partitioning.
16. Every researcher command and its prerequisites.
17. Generated artifacts and their locations.
18. Evaluation metrics and interpretation.
19. Experiment comparison.
20. Verified embedding reuse.
21. Interruption and recovery.
22. Common failures and their remedies.
23. Storage and resource requirements.
24. Scientific versus engineering execution.
25. AGDX deployment prerequisites and current restrictions.

Document every supported researcher configuration field with:

- Purpose.
- Type.
- Required or optional status.
- Allowed values.
- Default, when one exists.
- Scientific or operational significance.
- Valid example.
- Typical configuration errors.

Use actual implemented contracts, not illustrative invented configuration keys.

Clearly distinguish currently available features from planned or uncertified features.

## 9. Templates

Design templates for:

- Synthetic binary engineering project.
- Synthetic multiclass engineering project.
- UNI research project.
- Dataset with declared patient identity.
- Dataset with an official split.
- Dataset without an official split.
- Dataset using `slide_is_patient` with mandatory limitations.

Templates must use `research-project.yaml`, not the legacy `project.yaml`.

New datasets should use `namespaced@1`.

Do not redistribute UNI checkpoints or restricted derived artifacts.

Do not present an unverified dataset or format as scientifically certified.

## 10. Architecture constraints

Preserve:

- Existing scientific and artifact identities.
- Default identity version 1.
- SPEC-010 dataset and project contracts.
- Patient-aware split semantics.
- Official test partitions.
- Verified embedding reuse.
- Write-once artifact semantics.
- Independent researcher ownership.
- Fail-closed behavior.
- SPEC-009 operator behavior.
- Existing C2 and smoke artifacts.

Do not add runtime dependencies without explicit justification and approval.

Do not implement multilabel or ordinal tasks.

Do not expand scientific CUDA authorization.

Do not implement F-B7 in this task.

Do not execute SPEC-009 Units 005-B or 005-C.

No AGDX access, SSH, hardware inventory, NVIDIA workloads, downloads, real-cohort training, SurGen retraining or Phase D execution.

## 11. Proposed gates

Define measurable acceptance criteria for:

- G11-ARCHITECTURE.
- G11-INTERFACE.
- G11-DATASET-UX.
- G11-DOCUMENTATION.
- G11-RESEARCHER-ACCEPTANCE.

G11-RESEARCHER-ACCEPTANCE must not imply GPU certification, dataset certification or operational AGDX release.

Keep G10-RELEASE-CPU, G10-RELEASE-GPU and G9-GPU-VALIDATION separate.

## 12. Deliverables

Phase A:

- Published SPEC-010 closure baseline.
- Updated gate ledger, ADR and roadmap.
- Publication evidence and actual diff statistics.

Phase B:

- `.claude/specs/011-researcher-experience.md`
- `.claude/adr/ADR-011A-researcher-interface.md`
- `.claude/architecture/011-researcher-experience-design.md`
- `.claude/reports/011-000-readiness-assessment.md`
- Draft implementation tasks for Units 011-001 through 011-004.

Follow existing repository naming conventions where they differ.

The readiness report must include:

- Current interfaces inspected.
- Existing functionality to reuse.
- Proposed new interfaces.
- Architecture decisions requiring ratification.
- Compatibility risks.
- Acceptance matrix.
- Documentation inventory.
- Remaining deployment blockers.
- Proposed implementation sequence.

## 13. STOP condition

Phase A publication is authorized.

Phase B is architecture and planning only.

Do not implement the Makefile, command runner, EDA, templates, student documentation or runtime changes.

Do not commit or push the SPEC-011 planning package before architecture review.

STOP at G11-ARCHITECTURE and submit the complete planning package for review.

No Unit 011-001 implementation is authorized yet.
