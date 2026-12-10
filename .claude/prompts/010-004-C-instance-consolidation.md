# TASK-010-004-C — Independent Instance Consolidation and SPEC-011 Readiness

## 1. Persist the architecture review

Save this complete task as:

`.claude/prompts/010-004-C-instance-consolidation.md`

Record the architecture review in SPEC-010, ADR-010B, the gate ledger and the project roadmap.

Do not rely on conversational memory as the sole source of architecture authorization.

## 2. Architecture verdict

- Unit 010-003 consolidated revision `bd4a938`: accepted.
- G10-FORMATS: APPROVED WITH CONDITIONS.
- Unit 010-004 implementation: accepted for consolidation.
- G10-INSTANCE: APPROVED WITH CONDITIONS.
- G10-RELEASE-CPU: PENDING.
- G10-RELEASE-GPU: PENDING.
- G9-GPU-VALIDATION: PENDING.

Accept the reported Unit 010-004 validation:

- Default: 1586 passed, 161 skipped.
- Extended previous fixtures: 1639 passed, 108 skipped.
- Extended all real fixtures: 1699 passed, 48 skipped.
- 39 additional tests.
- Zero reported full-suite failures.
- C2 integrity 11/11.
- Historical smoke listing unchanged.
- A1–A19 reported PASS.
- A20 pending inventory review.

Ratify the described decisions concerning explicit GPU grants, conflicting grant refusal, operator-mode preservation, independent instances, local filesystem restrictions and recovery semantics.

Provide the complete I-1 through I-10 decision table for final review. Do not assume that decisions omitted from the summary have been individually ratified.

## 3. Consolidation conditions

### C-I1 — Pre-upgrade extraction index compatibility

Investigate the reported limitation that an existing project's extraction index from before the reader correction may be reused as-is.

Verify the complete compatibility chain:

- Source identity.
- Current reader and extraction semantics.
- Patch plan.
- Patch manifest.
- Embedding store.
- Project extraction index.
- Training dataset construction.

Demonstrate that a pre-fix extraction index cannot cause scientifically incompatible embeddings to be accepted by the current research project.

Add regression tests using representative synthetic historical artifacts.

If compatibility cannot be established, refuse reuse with an actionable reason.

Do not silently delete, rewrite or migrate historical artifacts.

Do not change the default identity version.

If a new identity or artifact schema is necessary, STOP and request architecture review.

### C-I2 — Storage reserve

Ratify the default reserve:

max(10 GiB, 5% of filesystem capacity).

Preserve the explicit override through PATHOLOGY_AI_STORAGE_RESERVE_BYTES.

Verify:

- Valid override values.
- Invalid and negative values.
- Boundary behaviour.
- Small-volume behaviour.
- Actionable refusal messages.
- Correct units.
- No claim of guaranteed storage reservation.

Document the difference between filesystem capacity, free space, user-available space and external notebook quotas.

Do not claim that real notebook quotas or ENOSPC behaviour have been certified.

Use bounded synthetic failure tests where appropriate. Do not fill the engineering host's disk.

### C-I3 — Researcher profile activation

Verify that the instance profile cannot fall back to unrestricted host GPU discovery when the researcher entry point is used.

Preserve legitimate operator-managed SPEC-009 behaviour.

Document:

- The role of PATHOLOGY_AI_INSTANCE_ROOT.
- How the researcher profile is activated.
- The behaviour when the variable is missing.
- The difference between direct operator commands and researcher commands.
- The requirements that SPEC-011 wrappers must enforce.

The future researcher-facing Makefile and CLI convenience commands must activate the appropriate profile explicitly and fail closed when required instance configuration is missing.

Do not implement SPEC-011 in this task.

Do not enable scientific CUDA execution.

### C-I4 — Final revision validation

Re-run all validation on the final working tree, including the typing corrections.

Run:

- Ruff lint.
- Ruff format check.
- Strict mypy.
- Architecture dependency tests.
- Default suite.
- Extended suite with previous fixtures.
- Extended suite with all authorized real fixtures.
- Identity goldens.
- Storage goldens.
- C2 integrity verification.
- Historical smoke listing integrity verification.

Use caffeinate -dims on macOS.

Preserve first-run failures.

Reconcile all test counts and skip categories.

Document any changed existing tests.

Do not regenerate historical scientific artifacts.

### C-I5 — Researcher interface inventory

Review and reconcile:

`.claude/architecture/011-researcher-interface-inventory.md`

Verify every documented interface against the actual implementation.

The inventory must contain:

- Actual repository structure.
- Actual researcher project structure.
- Complete supported configuration keys.
- Dataset descriptor and slides.csv schemas.
- Task binding and split configuration.
- Preprocessing and patch configuration.
- Encoder configuration and checkpoint requirements.
- MIL configuration and training parameters.
- Resource and storage configuration.
- Actual CLI commands and arguments.
- Prerequisites for each command.
- Generated artifacts and their locations.
- Exit codes and refusal reasons.
- Recovery behaviour.
- Engineering versus scientific execution restrictions.

Explicitly identify functionality that does not yet exist.

Do not invent Makefile targets, configuration keys or command arguments as existing capabilities.

Provide the complete inventory document to the architect for SPEC-011 review.

## 4. Final SPEC-010 reconciliation

Update the gate ledger, ADR-010B, implementation reports, architecture references and roadmap.

Distinguish:

- Framework implementation completeness.
- CPU scientific eligibility.
- Synthetic engineering validation.
- Real-format conformance.
- Dataset-specific onboarding.
- Actual notebook compatibility.
- GPU scientific authorization.

Do not claim an operational AGDX release.

Keep generic TIFF unverified and scientifically ineligible.

Keep multilabel and ordinal classification outside R1.

## 5. Publication

Once C-I1 through C-I4 are satisfied and the inventory is internally reconciled:

- Review the complete diff against bd4a938.
- Sanitize evidence.
- Exclude private data, credentials, WSIs, checkpoints, embeddings and machine-specific paths.
- Record the final consolidation results.
- Create a separate local Unit 010-004 consolidation commit.

Suggested commit message:

`SPEC-010: complete independent researcher instance execution`

No Co-Authored-By trailer.

Do not push before final architecture approval of the inventory and remaining decisions.

No force-push or history rewrite.

## 6. Deliverables

Provide:

1. Persisted TASK-010-004-C.
2. Updated Unit 010-004 implementation report.
3. C-I1 through C-I5 traceability matrix.
4. Complete I-1 through I-10 decision table.
5. Final A1 through A20 acceptance matrix.
6. Final validation results and sanitized evidence.
7. Complete 011-researcher-interface-inventory.md.
8. Local consolidation commit identifier.
9. Updated SPEC-010 gate ledger.
10. Remaining AGDX certification prerequisites.

## 7. Restrictions

- No AGDX access or inventory.
- No SSH.
- No NVIDIA workloads.
- No CUDA initialization.
- No F-B7 implementation.
- No SPEC-009 005-B or 005-C execution.
- No scientific CUDA authorization.
- No additional dataset or checkpoint downloads.
- No real-cohort training.
- No SurGen retraining.
- No C2 changes.
- No SPEC-008 changes.
- No default identity-version change.
- No SPEC-011 implementation.
- No Makefile implementation.
- No unrelated refactoring.

C2 remains paused.

Phase D remains unstarted.

G9-GPU-VALIDATION remains PENDING.

STOP after consolidation and delivery of the complete researcher interface inventory.

The next architecture review will finalize G10-INSTANCE, assess G10-RELEASE-CPU, authorize publication and establish the SPEC-011 implementation task.
