# ADR-009C — Identity Versioning and Artifact Preservation

**Status:** Accepted with conditions. G9-ARCHITECTURE was approved with conditions on 2026-11-29, and the review decisions are incorporated below. Implementation is authorized for SPEC-009 Unit 001 only.
**Date:** 2026-11-27
**Related:** SPEC-009 (all units), ADR-009A, ADR-009B, ADR-005 (store format), ADR-007 (checkpoints), ADR-008 (C2 binding, immutable manifests)

## Context

**Existing artifacts must stay valid.** Several important artifacts were produced under the current (v1) contracts:
- the smoke E2E run `smoke-20261111T130922Z`: five UNI stores, one MIL checkpoint plus its repeat, and the prediction manifests;
- the C2 pilot preparation, which is bound by `c2-binding.json` (SHA-256 `14fd2818…3039`);
- the SPEC-008 cohort manifests v1, which are pinned by SHA-256.

**Unit 002 changes digests.** Separately, Unit 002 changes the content of identities, by removing the ordinal and adding the execution profile, so every new digest differs from the old one.

**Current schema identifiers (all version 1):**
- `pathology-ai.embedding-store/1`, `embedding-manifest/1`, `embedding-chunk/1`, `embedding-content/1`;
- `mil-dataset/1`, `mil-split/1`, `mil-checkpoint/1`, `slide-prediction/1`;
- `patch-manifest/1`, `cohort/1`, `wsi-inventory/1`, `pilot-selection/1`.

## Decisions

### D1 — v1 artifacts are immutable and verifiable forever

**Readers.** Readers for every v1 schema stay in the code base: v1 stores, checkpoints, manifests and identities keep verifying exactly as at `73fd6fc`.

**No writes to v1 artifacts.** Nothing writes into a v1 artifact's directory or file. That includes lock files, which live in sibling `.locks/` directories (TASK-009-001), never inside an artifact directory.

**No side effects from reading.** Read-only access creates no file at all.

### D2 — New execution contracts get v2

**Unit 002 introduces:**
- `embedding-store/2` and `embedding-manifest/2` (device kind plus execution profile);
- `mil-checkpoint/2` (the provenance record outside the descriptor digest);
- a v2 experiment identity (device kind plus profile in the runtime);
- `exact@2`.

**Unchanged.** Schemas whose content does not change stay at version 1: patch manifest, chunk, content, cohort, inventory, pilot selection, split.

**Version independence.** Unit 001 changes no format, so it introduces no version. Each later version bump is justified in its unit report.

### D3 — No migration, rewrite or recomputation

There is no tool, code path or default that converts, rewrites, re-hashes, renames or recomputes a v1 artifact as a v2 one. Producing v2 equivalents is an ordinary new run with new identities, and needs whatever authorization that run needs.

### D4 — No implicit mixing of v1 and v2

**Datasets**
- A MIL dataset is built from bags of a single store schema version.
- `exact@1` accepts v1 bags only, and `exact@2` accepts v2 bags only.
- A mixed request fails with a typed `EmbeddingCompatibilityError` that names the versions.

**Experiments and checkpoints**
- An experiment declared on a v1 dataset produces a v1 identity, and a v2 dataset produces a v2 identity.
- A checkpoint is loaded only against a dataset of the same version.

**Reports.** Comparing v1 and v2 results is a descriptive analysis only. It is never mixed into one dataset or metric.

### D5 — The smoke E2E artifacts and the C2 binding are preserved

**Smoke E2E artifacts**
- The artifacts under `~/pathology-ai-data/smoke_e2e/smoke-20261111T130922Z/` are never modified.
- From Unit 001 on, an opt-in read-only regression test (`PATHOLOGY_AI_SMOKE_E2E_ROOT`) verifies, after each unit:
  - every store and checkpoint, and every file's SHA-256 against a recorded listing;
  - that no file was created anywhere under that root.

**C2 binding**
- `c2-binding.json` and every file it lists stay byte-identical, and the bound C2 scripts are never edited.
- The binding does not pin `infrastructure/`, `plugins/` or `application/` code. **Review decision Q7:** C2 stays paused. Before any future resume, the approved code revision and the relevant transitive implementation dependencies (the store, checkpoint, embedding and MIL code that the resume executes) must be explicitly bound. A merged SPEC-009 unit never implicitly becomes the code that C2 runs.

### D5a — Existing partial or corrupt artifacts (review decision Q3)

- An existing partial artifact (for example a checkpoint directory without `checkpoint.json`) is preserved as found, and so is a corrupt one (for example one that fails its SHA-256).
- Neither is moved, deleted, replaced or repaired automatically. A typed integrity error is raised.
- Recovery requires explicit authorization.
- The explicit `DISCARD_CORRUPT` recovery policy of embedding stores is unchanged: it is such an authorization, given per run by the caller.

### D6 — Golden digests guard every unit

**Before a unit changes any code,** golden values are captured at the baseline commit for fixed synthetic fixtures:
- store id, run identity, content and manifest digests;
- chunk-record bytes;
- checkpoint id and descriptor digest;
- dataset and split digests.

**After the unit,** every v1 path must still reproduce them exactly, and only declared v2 paths may differ.

### D7 — Unit 002 review decisions (2026-11-30)

- **Q-A2:** `mil-dataset/1` and `mil-split/1` stay at version 1, because their structure and semantics are unchanged. `exact@2` is a new value of the existing, digested `compatibility_policy` field. If either contract changes, it gets an explicit new schema version.
- **Q-A3:** the default identity version stays 1 until G9-NUMERICS is approved. No shipped pipeline declares `identity_version`, so v2 is reachable only explicitly (an in-memory pipeline definition or the service API).
- **Version dispatch:** stores, manifests and checkpoints are read by the parser that their `schema_version` selects. Unknown versions, v1/v2 cross-presentation, and header/manifest version disagreement are typed errors. No artifact is migrated or rewritten.

### D8 — G9-IDENTITY conditions (2026-12-01)

- `identity_version = 1` stays the default until explicitly authorized (I-4).
- Every v1 artifact, identity and compatibility policy is preserved (I-10).
- Declarative v2 configuration must be supported and validated before Unit 004 (I-9), without editing C2-bound pipeline files.
- Version-domain separation means a v1/v2 match would need a SHA-256 collision. It is not mathematical impossibility (I-11).

### D9 — Legacy execution policy and recovery (Unit 003)

- **Q-N6 is an intentional legacy execution-policy change.** New v1 CUDA extraction and training requests are refused. v1 artifacts remain readable and verifiable, and no v1 artifact, digest or CPU/MPS behaviour changes. SPEC-008 is untouched.
- **Q-N7.** Continuing a partially written store requires the same physical device (`same-physical-device@1`). This is enforced from operational provenance, never from identity. A refused attempt is recorded but is not evidence of authorship. A partial store without provenance cannot be continued.

### D10 — F-1 legacy execution policy (2026-12-03)

- New v1 MIL training on MPS is refused (`LEGACY_EXECUTION_REFUSED`). v1 CPU training, MPS embedding extraction, reading, verification and CPU inference are preserved.
- Historical v1 MPS validation metrics and checkpoint selection are potentially unreliable. No historical artifact is modified, and SurGen is not retrained.

## Consequences

### Benefits

- Past evidence stays valid and checkable.
- Identity changes are explicit and reviewable.
- No silent drift between old and new results.

### Trade-offs

- Readers for two versions have to be maintained.
- Some v2 runs recompute work that a v1 artifact already holds.
- Lock directories appear beside existing artifact directories when they are next *written*, though never when they are read.

## Deferred

- Retiring v1 writers. After Unit 002, new runs write v2 by default; whether v1 writing is still offered is decided in Unit 002.
- A tool that compares v1 and v2 results (descriptive only).

## Acceptance

Accept with G9-ARCHITECTURE. Every unit report must include:
- the golden-digest comparison;
- the smoke E2E read-only verification result, or the reason it was not run.

## Implementation note — Unit 004 (2026-12-03)

No decision of this ADR changes. Orchestration adds an **operational** job identity, `pai-job-<digest>` (`pathology-ai.job/1`).
- **Kept apart from artifact identity.**
  - The job identity never enters an artifact identity, and an artifact identity is never derived from it.
  - Workers compute artifact identities exactly as before.
  - The ledger records an artifact identity only once the worker reports it.
- **Orchestrated jobs.** They are identity version 2 under `strict-fp32@1`. The default `identity_version` stays 1 (I-4, N-4).
- **No overwrite, no repair.** Orchestration never replaces, repairs or discards an existing artifact (Q-O5). Running the same work again after a terminal state is a new job generation.
- **Unit report.** The Unit 004 report includes the golden-digest comparison and the smoke E2E read-only verification against the durable baseline in `.claude/reports/009-verification-record.md`.
