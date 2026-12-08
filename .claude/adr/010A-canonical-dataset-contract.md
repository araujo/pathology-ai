# ADR-010A — Canonical Dataset Contract and Task Binding

**Status:** Accepted with conditions (G10-ARCHITECTURE, 2026-12-06). Implemented by Unit 010-001. G10-DATASET: **APPROVED** (final, 2026-12-07); conditions C-D2, C-D3 and C-D5 recorded below and verified (report 010-001 §10). C-D5 propagation into experiments and reports implemented by Unit 010-002 (pending G10-PROJECT).
**Date:** 2026-12-06
**Related:** SPEC-010, report 010-readiness-assessment (§1.1, §5, §6, §12), ADR-007 (MIL datasets and splits), ADR-008 (immutable cohort manifests, C2 binding), ADR-009C (identity versioning and artifact preservation)

## Context

Researchers must onboard WSI datasets from different tissues and diseases without changing framework source code. Today three dataset notions exist (report §1):

- `DatasetDefinition` / `DatasetVersion` (SPEC-001): in-memory, for the Analysis API;
- `CohortManifest` (`pathology-ai.cohort/1`, SPEC-008): multi-source label reconciliation with an owner decision ledger. It is bound to **one target**, supports **imported splits only**, reads CSV sources identified by a **regular expression**, and every eligible record needs a partition;
- `MILDatasetManifest` (`pathology-ai.mil-dataset/1`, SPEC-007): labelled embedding bags. It starts after extraction and expects a hand-written label table with store ids.

None of them records, task-agnostically, which slides a dataset contains, which patient each belongs to, where and in what format the file is, and which raw labels it carries. One public dataset (for example CAMELYON17) supports several tasks (slide-level metastasis class, patient-level pN stage). Binding the class vocabulary at the dataset level forces one manifest per task and invites silent re-labelling.

`cohort/1` is C2-bound (SurGen manifest v1) and its semantics are SPEC-008 protocol: "a cohort manifest never generates or repairs a split".

## Decisions

### D1 — A new task-agnostic dataset contract: `pathology-ai.dataset/1`

A dataset is a YAML descriptor plus a CSV slide table (report §5.2). It records facts only:

- dataset identity and version; provenance, licence and access terms (mandatory fields, recorded, not judged);
- one row per slide: `slide_id`, `patient_id`, named root + relative path, declared format, optional SHA-256, tissue and specimen metadata, site, raw label values in declared `label.<field>` columns, optional official partition, optional annotation references (path, SHA-256, format);
- declared label fields with their level (`slide` or `patient`) and kind (`categorical` in R1);
- the patient-identity mode (`declared` or `slide_is_patient`) and the slide→image id rule.

It never declares a class vocabulary, a positive class or a task type.

**Why.** Facts and interpretation are separated: one dataset manifest serves any number of tasks, and every class is introduced in exactly one reviewed place (D3).

### D2 — `cohort/1` is preserved, not reused or extended

`cohort/1`, its readers, its manifests and its semantics do not change. A **read-only adapter** projects the eligible records of a `cohort/1` manifest into a `dataset/1` document:

- `slide_id`, `group_id` → `patient_id`, the image file name under a named root, the verified SHA-256 when present, `cohort` → `site`;
- the reconciled label as one raw label field named after the cohort target;
- the imported partition as the official split;
- the cohort digest, version and decision ids as provenance.

The adapter writes a new document; it never writes into `projects/cohorts/**`. SurGen remains supported as the historical baseline through this path, without retraining.

**Alternatives rejected.**
- *Extend `cohort/1` (or a `cohort/2`) to generated splits and several targets.* Rejected: it changes SPEC-008 semantics ("never generates a split") and mixes reconciliation with interpretation.
- *Make researchers write `cohort-config/1`.* Rejected as the default: an identifier regex, pinned source digests and a decision ledger per dataset are a high barrier for a single curated table. It stays available for multi-source datasets, followed by the adapter.

### D3 — Labels become classes only in the task binding

A project's task binding (SPEC-010 §6) names one label field and maps every raw value to a class or to an explicit exclusion:

- an unmapped, unexcluded value refuses the binding (`LABEL_MAPPING`);
- an empty cell is a missing label, never a class. The policy is explicit: `refuse` (default) or `exclude` (recorded as SPEC-007 `unlabeled` with reason `missing_label` in the bound record; amended 2026-12-07, deviation I-2);
- an explicitly excluded raw value is recorded as `unlabeled` with reason `excluded_value:<raw>` and its raw value. A binding never produces SPEC-007 `excluded` (a valid label withheld from training): a mapped value is always used. The four cases (missing, explicitly excluded, withheld, unmapped) stay distinguishable in `bound-dataset/1` (reference §2);
- a patient-level label field used by a slide-level task needs `patient_label_inheritance: declared`, recorded in the bound digest. Otherwise refused (generalises the SPEC-008 rule "inheriting a case label across slides is a decision, never implied");
- filters (for example `tissue == lung`, `specimen == FFPE`) are explicit and recorded.

The binding produces existing contracts: `SlideLabel` records with `group_id = patient_id`, ready for `MILDatasetService.build`.

### D4 — Patient identity is declared, never inferred

`patient_identity: declared` requires a non-empty `patient_id` on every row. `slide_is_patient` sets `patient_id = slide_id` **only when declared**, and adds the fixed limitation "patient identity not available: patient-level leakage cannot be checked" to the dataset manifest, every bound dataset, every split and every report. No patient id is ever derived from a file name, a barcode prefix or a slide id by the framework. Deriving one (for example a TCGA barcode prefix) is the researcher's preprocessing, recorded as provenance.

Propagation (C-D5, 2026-12-07): the bound dataset records `patient_identity` and `metric_unit: slide` in its derivation and, under `slide_is_patient`, must carry the dataset limitation and a second one stating that its metrics are slide-level and claim no patient-level independence. A bound document lacking them is refused. SPEC-007 label records reference it through `label_source_version` = `bound_id`; no historical schema carries the limitation directly. Unit 010-002 carries both into experiment records and reports.

### D5 — Splits: official splits are preserved; one new strategy

- `external@1` (existing): imports an official train/validation/test assignment unchanged.
- `group-stratified@1` (existing): generates a patient-grouped, class-stratified split when none exists.
- `official-test+group-stratified@1` (new): keeps the official test partition exactly; generates validation by patient inside the official training partition with the existing ranking (`domain/mil.py` `rank`). The derivation (official assignment digest, seed, validation fraction) is recorded in the **bound-dataset document**, and the resulting assignment enters SPEC-007 through the existing `import_split` (`external@1`). `mil-split/1` is not changed: its digest covers every field, so adding one would alter existing split digests (ADR-009C D1). A `mil-split/2` that names the hybrid strategy directly is the alternative (open question Q-D2 of TASK-010-001).

A patient with slides in two official partitions is refused (`GROUP_LEAKAGE`). Official splits are never repaired. Label policies and filters never move a slide between partitions; when they leave official test slides without a class or outside scope, the bound dataset records the count per reason, the digest of the whole official test membership, and a limitation saying the test metrics describe a subset (added 2026-12-07). Ignoring an official split requires `official_split: ignore` with a written justification, recorded.

### D6 — Slide→image identity (amended 2026-12-07, condition C-D2)

`ImageId` (`[a-z0-9][a-z0-9._-]{0,127}`) is stricter than slide ids (`[A-Za-z0-9._:-]`) and enters the embedding run identity. Its grammar does not change. A dataset declares one rule; the rule name is part of the dataset digest.

- **`namespaced@1`** (for new datasets): `image_id = <slug>-<tag>`. Canonical inputs: the literal `pathology-ai.image-id/namespaced@1`, the namespace (the `dataset_id`) and the exact, case-sensitive slide id, joined by `\n` and UTF-8 encoded. `tag` = the first 32 hex characters (128 bits) of their SHA-256; `slug` = the slide id lowercased with `:` → `-`, cut to 95 characters, for readability only. The original slide id is kept unchanged in every record.
- **`lowercase@1`** (ids already in use): the lowercased slide id; `:` and collisions after lowercasing are refused. It is not namespace-qualified. It is kept because the historical SurGen stores use exactly these ids; the `cohort/1` adapter uses it, so SurGen identities and artifacts are preserved.
- **`column`**: an explicit `image_id` column; uniqueness across datasets is the researcher's responsibility.

Consequences, per change: moving files or rebinding roots, and changing labels, tasks, bindings, filters or splits, never change an image id. A new dataset **version** with the same `dataset_id` keeps `namespaced@1` ids, so verified stores remain reusable when the source SHA-256 and the rest of the run identity match. A new **`dataset_id`** changes every `namespaced@1` id: the new namespace gets new run identities and does not reuse the old namespace's stores.

Collisions: two slides of one dataset with the same image id are refused under every rule. Across datasets a `namespaced@1` collision needs a 128-bit SHA-256 prefix collision, and would still not alias different files because the run identity also binds the source SHA-256 (`EmbeddingRunIdentity.source_integrity`). Versioning: any change to inputs, encoding or length is a new rule name (`namespaced@2`), never a new meaning of an existing one.

### D7 — Determinism and integrity

The dataset document is write-once (`{"body","digest"}`), sorted by `slide_id`, with no paths or timestamps in any digest. File checksums are verified by the existing WSI inventory (`sha256/full-file/v1`); a slide without a verified checksum may be validated and planned, but not extracted.

## Consequences

- Positive: one dataset manifest per dataset version; tasks are cheap to add and fully auditable; SurGen is reachable without any change to C2-bound files.
- Positive: the existing MIL dataset, split, compatibility and training contracts are reused unchanged.
- Negative: two curated formats coexist (`cohort/1` for reconciliation, `dataset/1` for onboarding). The adapter is the only bridge.
- Negative: `official-test+group-stratified@1` is a new split identity that existing tools must learn to display.
- Risk: researchers may encode interpretation in raw labels (e.g. pre-merged classes). Provenance fields and the bound-dataset report make this visible; the framework cannot detect it.

## Conditions (G10-DATASET review, 2026-12-07)

| ID | Condition | Where it is met |
|---|---|---|
| C-D2 | Deterministic, namespace-qualified slide→image identity; existing `ImageId` grammar unchanged; historical SurGen identities preserved | D6; `domain/dataset_contract.py` `image_id_for`; tests `test_namespaced_image_ids`, `test_projection_reproduces_the_eligible_records_and_imported_split` |
| C-D3 | Dataset facts and raw labels independent of tasks; task labels and class mappings never enter embedding identities; two bindings over identical encoder inputs reuse verified embeddings | D1, D3; tests `test_two_task_bindings_share_identical_extraction_inputs`, `test_two_tasks_reuse_the_same_verified_embeddings` |
| C-D5 | `slide_is_patient` explicit; leakage not checkable and patient-level independence never claimed; slide-level metrics distinguished; limitations bound to the scientific identities through a separate digest-bound document | D4; `domain/task_binding.py`; test `test_slide_is_patient_limitations_survive_binding_and_serialization`. Propagation into experiments and reports: Unit 010-002 |

C-D1 and C-D4 concern execution and instances: ADR-010B D9 and SPEC-010 §18.

## Open questions (for G10-ARCHITECTURE)

See report §12: D-2 (descriptor format), D-3 (`slide_is_patient`), D-4 (hybrid split), D-9 (patient-level aggregation), D-10 (site-aware splits).
