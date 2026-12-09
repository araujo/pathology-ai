# TASK-010-004 — Format Consolidation and Independent Researcher Execution

## 0. Persist the architecture instructions

This document is the authoritative architecture authorization for Unit 010-003 consolidation and Unit 010-004 implementation.

Before modifying production code:

1. Save this complete document as `.claude/prompts/010-004-independent-instance-execution.md`.
2. Record the architecture decisions in SPEC-010 and the gate ledger.
3. Reference this task from the project roadmap and the relevant implementation reports.
4. Preserve previous specifications, reports and historical evidence.
5. Do not rely on conversational memory as the sole record of architecture decisions.

This is an implementation task, not a request for another general planning cycle.

## 1. Architecture authorization

The architect accepts the following state:

- Published baseline: `2b592ef`.
- G10-ARCHITECTURE: APPROVED.
- G10-DATASET: APPROVED.
- G10-PROJECT: APPROVED.
- G10-FORMATS: APPROVED WITH CONDITIONS.
- Unit 010-003: accepted for consolidation subject to C-F1 through C-F5.
- Unit 010-004: implementation authorized after successful Unit 010-003 consolidation.
- G10-INSTANCE: PENDING.
- G10-RELEASE-CPU: PENDING.
- G10-RELEASE-GPU: PENDING.
- G9-GPU-VALIDATION: PENDING.

The developer was correct to stop rather than publish against undocumented conditions.

### 1.1 Accepted Unit 010-003 evidence

| Environment | Passed | Skipped |
|---|---:|---:|
| Default | 1536 | 157 |
| Extended, previous fixtures | 1589 | 104 |
| Extended, all authorized real fixtures | 1645 | 48 |

Accept the reported:

- Zero final failures.
- 178 additional collected tests relative to Unit 010-002.
- C2 integrity: 11/11.
- Historical 200-file smoke listing unchanged.
- Identity and storage goldens unchanged.
- Default identity version unchanged.
- Four Aperio variants validated against authorized real fixtures.
- Development-only tifffile dependency.
- No additional runtime dependency.

Ratify F-1 through F-7 subject to the conditions below.

### 1.2 Ratification of developer-proposed conditions

Accept all three conditions proposed in the final Unit 010-003 report:

1. Generic TIFF remains unverified until an authorized real fixture with valid physical resolution metadata passes.
2. Ratify the smaller-axis downsample correction, sub-pixel decoder provenance and generic TIFF spacing plausibility range, subject to C-F1 and C-F2.
3. No complete dataset, including CAMELYON, PANDA, TCGA or CPTAC, is certified by this unit.

## 2. Consolidate Unit 010-003

### C-F1 — Spatial consistency

Verify that the smaller-axis downsample correction does not introduce unacceptable accumulated coordinate errors.

Verify consistency between:

- Tissue-mask coordinates.
- Patch-plan coordinates.
- Level-0 coordinates.
- Actual OpenSlide region locations.
- Extracted pixel regions.
- Stored patch coordinates.
- Spatial provenance.

Test central regions, distant regions, pyramid edges and non-integer downsamples.

Quantify the maximum observed spatial discrepancy in level-0 pixels and physical units where spacing is known.

Distinguish documented decoder sub-pixel interpolation from accumulated coordinate-mapping error.

Do not introduce an arbitrary tolerance solely to make tests pass.

If the current coordinate representation cannot preserve the required spatial semantics, STOP and report the architectural issue before introducing a new coordinate contract.

### C-F2 — Scientific identity and cache compatibility

Inspect existing extraction, embedding and artifact compatibility contracts against the reader corrections.

Determine whether changes in the following are adequately represented in scientific identity or compatibility checks:

- Reader implementation.
- Pyramid geometry.
- Spatial metadata.
- Decoder transformations.
- Patch coordinates.
- Patch-plan content.
- Effective encoder inputs.

Add regression tests demonstrating that incompatible historical embedding stores cannot be silently reused.

Where existing contracts already distinguish the changes, document the relevant identity fields and verification path.

Preserve historical artifacts and identities.

Do not change the global default identity version.

Do not introduce a new identity version, silently invalidate historical artifacts or reuse scientifically incompatible embeddings.

If an unresolved identity conflict exists, STOP and request architecture review.

### C-F3 — Generic TIFF scientific eligibility

Keep generic-tiff at unverified.

Distinguish:

- Format detection.
- Engineering extraction.
- Real-fixture conformance.
- Scientific eligibility.

The scientific researcher execution path must refuse unverified format variants.

Engineering extraction may remain available when the required spatial metadata and other input contracts are valid.

Engineering-only outputs must be explicitly identified and must not be silently accepted as scientific artifacts.

Ratify the 0.05–20 µm/px plausibility range as a generic TIFF adapter policy, not a universal scanner or biological specification.

Missing or invalid physical spacing must remain unknown.

Do not substitute inferred or default spacing.

A real generic TIFF with valid resolution metadata remains a future certification requirement.

Do not download additional fixtures in this task.

### C-F4 — JPEG colour consistency

The complete Unit 010-003 report distinguishes generic TIFF per-tile JPEG checks from Aperio JPEG handling.

Verify whether an Aperio JPEG tile with explicit contradictory colour declarations can silently produce incorrect pixels.

Use bounded synthetic fixtures.

If the risk exists:

- Apply the minimum compatible protection.
- Add regression tests.
- Verify all four authorized Aperio fixtures remain compatible.

If the risk does not exist, document the evidence supporting that conclusion.

Do not claim validation of unread tiles or colour declarations that cannot be independently determined.

### C-F5 — Documentation reconciliation

Update:

- Unit 010-003 report header and scope summary.
- Format compatibility matrix.
- Dataset compatibility matrix.
- SPEC-010 gate ledger.
- Relevant architecture references.
- Project roadmap.

Clearly identify earlier synthetic-only results as historical intermediate findings.

Preserve all earlier findings, failures and evidence.

Distinguish:

- Real-fixture validated variants.
- Synthetic-only variants.
- Partially validated variants.
- Unsupported variants.
- Scientific eligibility.
- Dataset-specific onboarding.

Record that no complete target dataset has been certified by Unit 010-003.

## 3. Unit 010-003 consolidation and publication

Complete C-F1 through C-F5 before starting Unit 010-004.

### 3.1 Validation

Run:

- Ruff lint.
- Ruff format check.
- Strict mypy.
- Default test suite.
- Extended suite with previous fixtures.
- Extended suite with all authorized real fixtures.
- Architecture dependency tests.
- Identity and storage golden verification.
- C2 integrity verification.
- Historical smoke listing integrity verification.

Use the same environments and fixture configurations as the previous validation.

Use `caffeinate -dims` during long macOS validation runs.

Preserve first-run failures and their investigation.

Reconcile all passed, skipped and failed test counts against the accepted baseline.

Do not rerun or regenerate historical scientific artifacts merely to establish integrity.

### 3.2 Publication

Review the complete Unit 010-003 diff against `2b592ef`.

Exclude:

- WSIs.
- Model checkpoints.
- Embeddings.
- Scientific predictions.
- Credentials.
- Machine-specific paths.
- Private data.
- Unrelated modifications.

Sanitize evidence before committing.

Record C-F1 through C-F5 outcomes in the implementation report.

Once all conditions are satisfied, the architect authorizes:

1. A separate Unit 010-003 consolidation commit.
2. Publication to main through a normal fast-forward push.

Suggested commit message:

`SPEC-010: certify WSI format variants and spatial compatibility`

No Co-Authored-By trailer.

No force-push.

No history rewrite.

Record the published commit as the Unit 010-004 baseline.

The persisted TASK-010-004 may accompany the consolidation as an architecture authorization document. No Unit 010-004 implementation code may be included in that commit.

If any material consolidation condition remains unresolved, STOP before committing, pushing or implementing Unit 010-004.

## 4. Unit 010-004 — Implementation objective

Implement independent researcher execution according to SPEC-010, ADR-010B and the approved readiness assessment.

The deployment model is:

- Each researcher accesses AGDX through an allocated notebook.
- The researcher opens a terminal inside that notebook.
- Each researcher operates an independent logical framework instance.
- Each instance has its own environment, configuration, project directories and writable artifacts.
- Several researchers may execute different tissue datasets and tasks simultaneously.

No centralized application, API, web server, scheduler service or shared experiment manager is required.

Do not redesign the existing scientific pipeline.

Reuse the existing domain contracts, application services, infrastructure and plugins.

## 5. Explicit GPU grants — F-10-1 / D-15

Correct the production GPU-selection gap identified during SPEC-010 planning.

Researcher instances may only select GPUs explicitly granted through:

- CUDA_VISIBLE_DEVICES; or
- An authorized instance-local GPU grant file.

### Requirements

1. No explicit grant means zero authorized GPUs.
2. A request exceeding the grant is refused.
3. The all selector means all granted GPUs, never all physical host GPUs.
4. Explicit empty visibility must not expose host GPUs.
5. Disabled visibility must remain disabled.
6. Invalid, conflicting or ambiguous grants fail closed.
7. A grant file must not expand restrictions imposed by the notebook environment.
8. When both sources exist, effective access must remain within the environment grant.
9. A researcher-editable grant file is not proof of administrator authorization or exclusive ownership.
10. Researcher configuration must not bypass the grant using physical GPU identifiers.
11. Preserve existing operator-managed SPEC-009 behaviour.
12. Never silently fall back to CPU.
13. Preserve the existing scientific CUDA prohibition.

Use fake GPU inventories and synthetic grants.

Do not initialize CUDA or execute NVIDIA workloads.

Do not implement F-B7 in this unit. F-B7 concerns the separate hardware-certification harness.

## 6. Filesystem and storage preflight — D-13

Implement the approved local-filesystem and storage policies.

Validate:

- Resolved project roots.
- Resolved artifact roots.
- Symlink confinement.
- Input/output separation.
- Local source storage.
- Writable filesystem type.
- Available storage.
- Configured storage limits.
- Required permissions.
- Lock namespace suitability.

Remote WSI sources remain refused in R1.

Network filesystems must not be silently accepted for writable artifacts or locks.

Unknown filesystem types must not be assumed safe.

The supported Linux deployment work-root policy remains local ext4/XFS.

Preserve the existing macOS engineering environment.

For overlay and tmpfs, follow the existing SPEC-010 and ADR-010B policy:

- Identify the filesystem explicitly.
- Warn about its limitations.
- Require explicit acknowledgement where engineering execution is permitted.
- Do not treat acknowledgement as scientific deployment certification.
- Do not promise persistence across notebook termination.

If existing approved filesystem policies conflict, STOP and report the conflict instead of silently broadening the supported deployment scope.

Storage estimates are estimates, not guaranteed quotas or reservations.

Expose actionable refusal reasons.

## 7. Independent researcher instances

Verify that independent researcher projects can operate without sharing writable artifact state.

Cover:

- Independent configuration.
- Project ownership.
- Project-local locks.
- Private instance lock namespaces.
- Artifact isolation.
- Independent logs.
- Independent reports.
- Explicit resource assignments.
- Concurrent execution.
- Verified read-only cache reuse within an instance.

Cross-researcher writable cache sharing remains unsupported in R1.

Reuse existing SPEC-009 locking, orchestration and storage mechanisms where appropriate.

Do not introduce a second orchestration subsystem.

Do not introduce a centralized coordination service.

Cross-researcher isolation, exclusive GPU ownership and storage quotas remain responsibilities of the notebook environment and its resource manager.

Application-level checks must not be described as OS-level security.

Preserve the approved researcher-owned source threat model: source changes are detected, not prevented against the source owner.

## 8. Recovery and notebook lifecycle

Verify and document:

- Normal process termination.
- Interrupted extraction.
- Safe restart after interruption.
- Chunk-level extraction recovery.
- Verified reuse of finalized embedding stores.
- Refusal of incompatible partial artifacts.
- Lock release and contention behaviour.
- MIL restart from the beginning.
- Preservation of finalized checkpoints and predictions.
- Persistence requirements for project and artifact directories.

Do not claim full MIL optimizer-state continuation.

Do not promise persistence across notebook termination unless the environment guarantees it.

Do not automatically start missing prerequisite stages.

Preserve explicit stage execution and existing CLI exit-code semantics.

## 9. Scientific execution restrictions

Keep scientific CUDA execution blocked.

Keep G9-GPU-VALIDATION pending.

Preserve identity version 1 as the default.

Preserve the existing research-project execution scope.

Do not silently migrate research projects to identity version 2.

Do not enable orchestrated v2 execution as a new scientific project path.

Any existing v2 engineering capability remains subject to its current authorization and provenance rules.

Synthetic fixture encoders and unverified image formats must not produce artifacts presented as scientifically eligible.

Successful fake-GPU tests do not constitute hardware certification.

Record the remaining prerequisites for researcher GPU release:

- F-B7 correction.
- SPEC-009 Unit 005-B.
- SPEC-009 Unit 005-C.
- Certification scope covering the actual notebook environment.
- G9-GPU-VALIDATION.
- Separate scientific CUDA authorization.

## 10. Researcher interface inventory for SPEC-011

Prepare a complete inventory of actual implemented interfaces.

Create:

`.claude/architecture/011-researcher-interface-inventory.md`

This is an interface inventory, not the implementation of SPEC-011.

### 10.1 Repository structure

Document the actual locations and responsibilities of:

- Domain.
- Ports.
- Application services.
- Infrastructure.
- Imaging plugins.
- Preprocessing plugins.
- Encoder plugins.
- MIL plugins.
- Pipeline definitions.
- Configuration loaders.
- CLI entry points.
- Example projects.
- Tests.
- Architecture documentation.

### 10.2 Researcher project structure

Document the actual project layout, including:

- research-project.yaml.
- Dataset descriptor.
- Slide table.
- Task binding.
- Pipeline references and overrides.
- Encoder checkpoint configuration.
- MIL configuration.
- Artifact root.
- Optional read-only cache.
- Lock namespace.
- Generated manifests.
- Embedding stores.
- Checkpoints.
- Predictions.
- Reports.

Use the actual implementation, not proposed paths from older planning documents.

Use research-project.yaml rather than the legacy SPEC-001 project.yaml.

### 10.3 Configuration inventory

For each supported configuration parameter, record:

- Exact key.
- Data type.
- Required or optional.
- Default value, if any.
- Allowed values.
- Validation constraints.
- Scientific or operational significance.
- Effect on identity and artifact reuse.
- Relevant error or refusal.

Include:

- Dataset metadata.
- Image identity rules.
- Patient identity.
- Raw labels.
- Class mappings.
- Official splits.
- Generated splits.
- Tissue detection.
- Patch size and spacing.
- Patch selection and limits.
- Encoder input contract.
- Encoder checkpoint SHA-256.
- Embedding batch configuration.
- MIL architecture.
- Training hyperparameters.
- Evaluation metrics.
- Device configuration.
- GPU grants.
- Storage configuration.

Use namespaced@1 for new datasets where required by the canonical identity contract.

Do not reintroduce lowercase@1 as the generic default for new datasets.

### 10.4 Command inventory

Record the actual syntax and arguments of:

- Environment installation.
- Project initialization.
- Dataset validation.
- Dataset description.
- Task binding.
- Project validation.
- Extraction planning.
- Embedding extraction.
- MIL training.
- Evaluation.
- Report generation.
- Recovery and restart.

Record prerequisites, outputs and exit codes for each command.

Identify which commands already exist and which convenience wrappers must be implemented in SPEC-011.

Do not invent command syntax.

### 10.5 Preparation for student documentation

The inventory must enable SPEC-011 to deliver:

- QUICKSTART.md.
- HOWTO.md.
- CONFIGURATION.md.
- Tested project templates.
- Tested dataset templates.
- Makefile convenience targets.
- Troubleshooting guide.
- Notebook execution instructions.

Student-facing documentation will be written in Portuguese during SPEC-011.

Do not implement the Makefile or the complete student documentation in this unit.

## 11. G10-INSTANCE acceptance criteria

Every criterion requires traceable evidence.

| ID | Acceptance criterion |
|---|---|
| A1 | No GPU grant exposes zero authorized GPUs. |
| A2 | Empty or disabled visibility never exposes host GPUs. |
| A3 | Valid single-GPU and multiple-GPU grants are respected. |
| A4 | Excess requests, invalid identifiers and conflicting grants are refused. |
| A5 | The all selector is restricted to explicitly granted devices. |
| A6 | Grant files cannot expand environment restrictions. |
| A7 | Operator-managed SPEC-009 behaviour remains unchanged. |
| A8 | Unsupported writable filesystems and remote WSI sources are refused according to approved policy. |
| A9 | Storage and permission failures produce actionable refusals. |
| A10 | Path escape, symlink escape and incompatible artifact ownership are refused. |
| A11 | Two independent projects execute concurrently with separate writable roots and private instance namespaces. |
| A12 | Lock contention prevents concurrent incompatible writes. |
| A13 | Interrupted extraction recovers safely without corrupting finalized artifacts. |
| A14 | Interrupted MIL training follows the existing restart semantics. |
| A15 | Compatible finalized stores are verified before reuse; incompatible or modified stores are refused. |
| A16 | Scientific CUDA execution remains refused without fallback. |
| A17 | Unverified formats and engineering-only artifacts cannot enter the scientific execution path silently. |
| A18 | Existing binary and multiclass CPU project workflows remain functional. |
| A19 | Historical identities, storage goldens, C2 files and smoke artifacts remain unchanged. |
| A20 | The SPEC-011 researcher interface inventory is complete and grounded in actual implemented interfaces. |

### 11.1 Required integration scenarios

Execute at least:

1. Two independent CPU projects using different synthetic tissue datasets.
2. Two independent projects using different classification tasks.
3. Concurrent execution in separate processes with separate instance namespaces.
4. Contention for the same writable artifact or project.
5. Interrupted extraction followed by safe recovery.
6. Interrupted MIL execution followed by documented restart.
7. Fake GPU inventory containing eight devices, with an explicit grant for only two.
8. The same fake inventory with no grant.
9. A request exceeding the explicit grant.
10. A grant file attempting to expand environment visibility.
11. Scientific execution refusal for an unverified image-format variant.

No NVIDIA workload is authorized.

### 11.2 Acceptance classification

Report each criterion as:

- PASS.
- FAIL.
- BLOCKED.
- NOT APPLICABLE, with justification.

Do not mark an unexecuted test as passed.

Do not claim G10-INSTANCE approval on behalf of the architect.

## 12. Validation and regression

Measure the baseline immediately after Unit 010-003 publication.

Run the same checks after Unit 010-004 implementation:

- Ruff lint.
- Ruff format.
- Strict mypy.
- Architecture dependency tests.
- Default suite.
- Extended suite with previous fixtures.
- Extended suite with all authorized real fixtures.
- Identity goldens.
- Storage goldens.
- C2 integrity.
- Historical smoke listing integrity.

Use caffeinate -dims on macOS.

Preserve first-run failures.

Reconcile every test count and skip category.

Do not remove or weaken existing tests solely to obtain a passing suite.

Any changed existing test must have a documented justification.

Do not modify the scientific baseline to accommodate operational changes.

## 13. Deliverables

Produce:

1. Persisted TASK-010-004.
2. Consolidated and published Unit 010-003.
3. Unit 010-004 implementation.
4. Unit 010-004 acceptance tests.
5. `.claude/reports/010-004-implementation-report.md`.
6. `.claude/reports/evidence/010-004/`.
7. Updated SPEC-010 gate ledger.
8. Updated ADR-010B.
9. Updated project roadmap.
10. `.claude/architecture/011-researcher-interface-inventory.md`.
11. Documented remaining AGDX deployment and certification prerequisites.

The implementation report must include:

- Published baseline.
- Files changed.
- Architecture decisions.
- C-F1 through C-F5 consolidation outcomes.
- Unit 010-003 publication commit.
- A1 through A20 traceability matrix.
- Validation environments.
- Before/after test counts.
- First-run failures and corrections.
- Known limitations.
- Deviations from this task.
- Unresolved decisions.
- Remaining deployment prerequisites.
- Explicit recommendation for G10-INSTANCE.

Sanitize all evidence.

## 14. Restrictions

- No AGDX access.
- No SSH.
- No AGDX inventory.
- No NVIDIA workloads.
- No CUDA initialization.
- No F-B7 implementation.
- No SPEC-009 Units 005-B or 005-C execution.
- No scientific CUDA authorization.
- No additional dataset downloads.
- No additional checkpoint downloads.
- No real-cohort training.
- No SurGen retraining.
- No C2 changes.
- No SPEC-008 changes.
- No default identity-version change.
- No new runtime dependency without architecture approval.
- No SPEC-011 implementation.
- No Makefile implementation.
- No unrelated refactoring.
- No centralized experiment management service.

G9-GPU-VALIDATION remains PENDING.

C2 remains paused.

Phase D remains unstarted.

## 15. Stop condition

Publication authorization applies only to the successfully consolidated Unit 010-003 and its architecture authorization records.

Do not commit or push Unit 010-004 implementation changes before architecture review.

If Unit 010-003 consolidation reveals a material unresolved scientific or architectural issue, STOP before publication.

Otherwise, proceed directly with Unit 010-004.

STOP at the G10-INSTANCE architecture review with the complete implementation report and validation evidence.

Do not start SPEC-011 until explicitly authorized.
