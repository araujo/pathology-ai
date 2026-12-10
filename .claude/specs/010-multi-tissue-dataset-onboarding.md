# SPEC-010 — Multi-Tissue Dataset Onboarding and Generic Training Framework

**Status:** Accepted with conditions (2026-12-06). **R1 implementation COMPLETE** (TASK-011-000, 2026-12-10; §24). Not an operational AGDX release and not a scientific validation claim.
- G10-ARCHITECTURE: **APPROVED WITH CONDITIONS** (2026-12-06). D-1 … D-12 as recommended in report §12; D-13 … D-15 decided as recorded in §17.
- Unit 010-001: **COMPLETE**. G10-DATASET: **APPROVED** (final, 2026-12-07); consolidated baseline `c053afe` published (§19).
- Unit 010-002: **COMPLETE**. G10-PROJECT: **APPROVED WITH CONDITIONS** (2026-12-08); consolidated and published (§20; report `.claude/reports/010-002-implementation-report.md` §17).
- Unit 010-003: G10-FORMATS **APPROVED WITH CONDITIONS** (TASK-010-004 §1); confirmed by TASK-011-000 as APPROVED for the validated format and variant scope only; consolidated under C-F1 … C-F5 (2026-12-09, §22; report `.claude/reports/010-003-implementation-report.md` Part C) and published as `bd4a938` (fast-forward `2b592ef..bd4a938`), the Unit 010-004 baseline.
- Unit 010-004: **APPROVED** (TASK-011-000, 2026-12-10; report `.claude/reports/010-004-implementation-report.md` Part D); G10-INSTANCE **APPROVED** (earlier: approved with conditions, TASK-010-004-C), C-I1 … C-I5 and A1 … A20 accepted, I-1 … I-10 individually ratified, DC-1 … DC-4 ratified subject to SPEC-011 requirements (§24). Consolidation `5fd3cd1` and the documentation closure published (§24).
- Units 010-005, 010-006: not authorized. SPEC-011 (researcher experience): architecture planning authorized by TASK-011-000, no implementation. G10-RELEASE-CPU, G10-RELEASE-GPU, G9-GPU-VALIDATION: **PENDING**.
**Priority:** P0 (the researcher release now precedes AGDX hardware certification)
**Dependencies:** SPEC-003 (readers), SPEC-004 (preprocessing), SPEC-005/006 (embeddings), SPEC-007 (MIL), SPEC-008 (governance patterns; protocol unchanged), SPEC-009 Units 001–004 and 005-A (storage, identity, numerics, orchestration)
**Decisions:** ADR-010A (canonical dataset contract and task binding), ADR-010B (independent researcher instances and project isolation)
**Assessment:** `.claude/reports/010-readiness-assessment.md`
**Baseline:** `main` at `c8aa285fb1f17e7d5d3d35d0f2a3a5f9036beeb3` (accepted as the current published baseline, 2026-12-06); Unit 010-002 baseline `c053afec1ebd0fd73720ddcb554c5d4be1b7e221` (§19)
**Repository:** `pathology-ai`

## 1. Context

The project priority has changed: the immediate objective is a generic digital-pathology framework that researchers use independently to train models on different tissues and diseases.

AGDX is reached through notebooks with a terminal, not SSH. Each researcher runs an independent logical instance of the framework in their assigned environment. There is no central application, API, web server or experiment-management service.

**Baseline carried forward.**

| Item | State |
|---|---|
| SPEC-009 Units 001–004 | Approved |
| Unit 005-A | Approved and published |
| Units 005-B, 005-C | **Deferred until the researcher deployment phase.** AGDX inventory is not a prerequisite for SPEC-010 or SPEC-011 development |
| F-B7 (hardware-harness GPU selection) | **Mandatory correction before hardware certification.** Not resolved in SPEC-010: it does not block a framework contract (report §13) |
| G9-GPU-VALIDATION | **PENDING**. Deferral does not certify NVIDIA execution |
| SPEC-008 C2 | Paused (2/5 pinned); Phase D unstarted |
| Default identity version | 1 |
| SurGen | Historical scientific baseline; not retrained |

The readiness assessment found that the framework core is already dataset-, tissue- and task-agnostic (report §2–§3). What is missing is the researcher-facing layer: a canonical dataset contract, the binding of labels to a task, an official-split-preserving split strategy, a project contract, broader WSI format coverage, and an execution model for notebooks (report §4).

## 2. Objectives

1. A canonical, task-agnostic dataset manifest that a researcher writes without changing source code.
2. Explicit task binding: labels become classes in exactly one reviewed place; nothing is inferred.
3. Patient-level leakage prevention and preservation of official splits.
4. A research project contract that composes dataset, task, preprocessing, patching, encoder, MIL, training, metrics, resources and artifact directories.
5. Isolation between independent projects and between independent researcher instances.
6. Format coverage for the target datasets, each format backed by a tested fixture.
7. The contracts SPEC-011 needs (`make init / validate / train / evaluate / report`), without implementing SPEC-011.
8. SurGen kept as a supported historical baseline, with every SPEC-008 and C2-bound artifact unchanged.

## 3. Scope

### In scope

- `pathology-ai.dataset/1` and its loader, validator and builder.
- Task binding: label field, mapping, exclusions, missing-label policy, patient-label inheritance, filters.
- Split strategy `official-test+group-stratified@1`.
- Generators: orchestration slide list, MIL label table, split table.
- Read-only adapter `cohort/1` → `dataset/1`.
- `pathology-ai.research-project/1` and the project CLI.
- Generic pyramidal TIFF and multi-level / JPEG 2000 Aperio SVS conformance.
- Independent-instance execution defaults and preflight.
- Multilabel MIL and ordinal classification, after the first release.

### Out of scope

- SPEC-011: Makefile, project templates, report rendering, researcher documentation site.
- AGDX inventory, deployment, hardware validation and any NVIDIA workload.
- Dataset, checkpoint or WSI downloads. Real-cohort training.
- SurGen retraining; any change to SPEC-008 protocol values, the C2 binding or the files it lists.
- A change of the default identity version, or of any SPEC-009 gate condition.
- New encoders, new MIL architectures, survival or regression endpoints, segmentation.
- DICOM WSI.
- Cross-researcher coordination of GPUs and storage (the managed SPEC-009 deployment covers that and needs an operator).
- F-B7 and any other change to the hardware-validation harness.

## 4. Architectural principles

- **P1 — Facts and interpretation are separate.** A dataset records what exists. A task decides what it means (ADR-010A).
- **P2 — Nothing is inferred.** Missing labels, patient identities, formats, spacing and classes fail closed with typed errors. Declared exceptions are recorded as limitations.
- **P3 — Official splits are preserved, never repaired.**
- **P4 — Reuse before redesign.** `cohort/1`, `mil-dataset/1`, `mil-split/1`, compatibility policies, MIL architectures, metrics, stores and orchestration are used as they are.
- **P5 — Configuration, not code.** No dataset-specific business rule enters `domain`, `application`, `infrastructure` or `plugins`.
- **P6 — Independent instances.** No shared service, no shared lock namespace, no administrator (ADR-010B).
- **P6a — Granted devices only.** An instance uses only the GPUs the notebook environment grants explicitly. It never assumes access to every physical GPU on the host; with no explicit grant it has none (ADR-010B D3, finding F-10-1).
- **P7 — Hardware claims need hardware.** SPEC-010 does not relax N-4, N-5, N-6, Q-N6 or I-6.
- **P8 — Thin wrappers.** Makefiles and notebooks call the CLIs; no scientific value lives in them.

## 5. Dataset contract

Normative detail: ADR-010A D1, D4, D6, D7; report §5.2–§5.3.

| Field | Required | Notes |
|---|---|---|
| `dataset_id`, `version` | yes | Tokens; the pair names the dataset |
| `provenance.source`, `.license`, `.access_terms` | yes | Recorded, not judged |
| `roots` | yes | Named roots, bound to paths at run time |
| `slides` table + `slides_sha256` | yes | CSV; pinned |
| `label_fields` | yes (may be empty for inference-only datasets) | Name, level (`slide` / `patient`), kind (`categorical`) |
| `official_split` | no | Source partition names → `train` / `validation` / `test` |
| `patient_identity` | yes | `declared` or `slide_is_patient` (with fixed limitation) |
| `image_id_rule` | yes | `namespaced@1` (new datasets), `lowercase@1` (image ids already in use, e.g. SurGen) or `column` (ADR-010A D6, C-D2) |
| Row: `slide_id`, `patient_id`, `root`, `path`, `format` | yes | `patient_id` may be empty only under `slide_is_patient` |
| Row: `sha256` | before extraction | Verified by the WSI inventory |
| Row: `tissue`, `specimen`, `site` | no | Free tokens; filters reference them explicitly |
| Row: `label.<field>` | per `label_fields` | Raw values; empty = missing |
| Row: `official_partition` | when `official_split` is present | |
| Row: `annotation.path`, `.sha256`, `.format` | no | Referenced, not consumed in R1 |

Several slides per patient are supported. A patient spanning two official partitions is refused (`GROUP_LEAKAGE`).

## 6. Scientific-task contract

Normative detail: ADR-010A D3, D5; report §6.

| Item | Binary | Multiclass | Multilabel | Ordinal |
|---|---|---|---|---|
| R1 | **yes** | **yes** | no (010-005) | no (010-006, ADR first) |
| Target | one categorical label field | one categorical field | several fields or a set field | one ordered field |
| Class mapping | raw → 2 classes, negative first, `positive_class` second | raw → K ≥ 2 classes | per label | raw → ordered levels |
| Head | 1 logit | K logits | L logits | to be decided |
| Loss | `bce-with-logits` | `cross-entropy` | per-label BCE | to be decided |
| Prediction | `slide-prediction/1`, positive-class score | softmax over K | per-label sigmoid (new schema version) | to be decided |
| Metrics | existing binary report | existing macro report | per-label + macro (new) | QWK and ordinal metrics (new) |

Rules:
- The task type is declared, never derived from the data. No substitution between types.
- An ordinal endpoint declared as multiclass is accepted as written and reported as "unordered multiclass; ordinal metrics not computed".
- Unsupported types fail at `validate` (`UNSUPPORTED_TASK`).
- Head, loss, prediction format and metrics are derived from the task by the existing code and recorded in the experiment identity.

## 7. Research project contract

`pathology-ai.research-project/1` (Unit 010-002; implemented, normative reference `.claude/architecture/010-research-project-contract.md`, which supersedes the sketch below where they differ: the file is `research-project.yaml`, the task sections are `task` / `labels` / `filters` / `split`, the encoder is the one the pipeline declares, and `resources` is `{device: cpu, gpus: 0}`). One YAML file per project:

```yaml
schema: pathology-ai.research-project/1
project_id: breast-cancer-her2
display_name: HER2 status from H&E (research)
intended_use: research
dataset: {path: ../datasets/my-breast, roots: {wsi: ${WSI_ROOT}}}   # roots may come from env
task: {...}                       # §6 / ADR-010A D3
filters: {tissue: [breast], specimen: [ffpe]}
split: {strategy: group-stratified@1, seed: 7, fractions: {train: 0.6, validation: 0.2, test: 0.2}}
extraction:
  pipeline: wsi-patch-embedding-uni@1.0.0
  overrides: [[plan, target_spacing_um, 0.5], [plan, max_patches, 20000]]
  encoder_checkpoint: {path: ${UNI_CHECKPOINT}, sha256: <pinned>}
  identity_version: 1             # default unchanged (N-4)
mil:
  architecture: attention-mil
  hyperparameters: {...}
  training: {...}                 # existing mil-experiment-config training block
evaluation: {selection_metric: validation_loss, report: [auroc, balanced_accuracy]}
resources: {device: cpu, gpus: 0, cpu_workers: 4, disk_reserve: 10GiB}
artifacts: {root: ./artifacts, embedding_cache: ../../cache/embeddings}
```

Rules:
- Unknown keys are errors. Every path is relative to the project file or comes from a named environment variable; paths never enter a digest.
- The project generates the existing `mil-experiment-config` document and loads it through the existing loader unchanged.
- `device: cuda` is refused at `validate` until G10-RELEASE-GPU (§11).
- The CLI `pathology-ai-project` exposes `init`, `validate`, `plan`, `extract`, `train`, `evaluate`, `report`, each with JSON output and a non-zero exit code on refusal. These are the targets SPEC-011's Makefile wraps one-to-one.

## 8. Isolation and notebook execution

Normative detail: ADR-010B. Summary:

- Each researcher instance has its own root, private lock namespace (`<instance>/locks`), optional embedding cache and projects.
- Device and storage coordination applies inside one instance only. Cross-researcher exclusivity must come from the notebook environment's GPU grant and storage quota. Without that, sharing is unsupported.
- Only explicitly granted GPUs are used (`CUDA_VISIBLE_DEVICES`, or an instance-local grant file); with neither, zero GPUs. `nvidia-smi` listing a GPU is never a grant. Project files never name physical GPUs; a request above the granted count is refused.
- WSI sources must be on supported local filesystems (SPEC-009 Q-V16); remote sources are open decision D-13.
- Work roots must be local POSIX filesystems; network filesystems are refused; `tmpfs`/`overlay` need an explicit acknowledgement.
- Outputs outside the project root are refused. The embedding cache is read by verified compatibility, never by name.

**Deployment prerequisites (to be confirmed by each researcher; UNVERIFIED for AGDX):** a writable local work root with enough space for stores; Python 3.12 with `uv` (no administrator); the `openslide` / `czi` / `embedding` extras installed from wheels; the encoder checkpoint present locally with its licence accepted by the researcher; datasets present locally with their licence and access terms recorded.

## 9. Implementation units

| Unit | Title | Depends on | Gate | Release |
|---|---|---|---|---|
| **010-001** | Multi-tissue foundation: `dataset/1`, task binding, hybrid split, generators, `cohort/1` adapter, `pathology-ai-dataset` | — | G10-DATASET | R1 |
| **010-002** | Research project contract and `pathology-ai-project` | 010-001 | G10-PROJECT | R1 |
| **010-003** | Format conformance: generic pyramidal TIFF, multi-level and JPEG 2000 SVS, spacing metadata | D-5 | G10-FORMATS | R1 (at least one format) |
| **010-004** | Independent instance execution and preflight, including the explicit GPU grant (F-10-1) | 010-002 | G10-INSTANCE | R1 |
| 010-005 | Multilabel MIL | 010-001 | G10-MULTILABEL | after R1 |
| 010-006 | Ordinal classification (ADR first) | ADR | G10-ORDINAL | after R1 |

Unit 010-001 is specified in `.claude/prompts/010-001-multi-tissue-foundation.md`. Units 010-002 … 010-006 get their own task documents after G10-DATASET.

## 10. Dependency graph

```text
           ┌──────────────┐
           │   010-001    │ dataset/1, binding, splits, adapter
           └──────┬───────┘
         ┌────────┼──────────────┐
         ▼        ▼              ▼
     010-002   010-005        (010-006 ADR)
         │                       │
         ▼                       ▼
     010-004                  010-006
         │
 010-003 ┤ (independent; needs D-5)
         ▼
  G10-RELEASE-CPU ──(+ G9-GPU-VALIDATION + N-6 authorization)──▶ G10-RELEASE-GPU
```

## 11. Acceptance gates (gate ledger)

| Gate | Criteria | Status | Conditions |
|---|---|---|---|
| G10-ARCHITECTURE | Spec, ADR-010A/B and the assessment reviewed; D-1 … D-15 decided | **APPROVED WITH CONDITIONS** (2026-12-06) | D-1 … D-12 as recommended (report §12), D-13 … D-15 (§17); C-D1 … C-D5 (§18, recorded 2026-12-07) |
| G10-DATASET | 010-001 acceptance (task document §8) | **APPROVED** (final, 2026-12-07) | I-1 approved; I-2 approved with conditions; R-1 … R-4 accepted; C-D2, C-D3, C-D5 verified in Unit 010-001; C-D1, C-D4 recorded as requirements (report 010-001 §10); §19 |
| G10-PROJECT | Two synthetic projects run validate → report end to end on CPU; isolation tests pass | **APPROVED WITH CONDITIONS** (2026-12-08) | C-D1, C-D4, C-D5 propagation met; TASK-010-002 A1 … A10 PASS; P-1 approved; P-2, P-3 approved with conditions, verified (report 010-002 §17); CPU-only until Unit 010-004 |
| G10-FORMATS | Per format: conformance suite passes on an authorized real fixture; matrix updated | **APPROVED WITH CONDITIONS** (TASK-010-004 §1, 2026-12-09); C-F1 … C-F5 consolidated (§22). **TASK-011-000: APPROVED for the validated format and variant scope only.** Real-fixture validated: Aperio JPEG single/multi-level, JPEG 2000 33005 and 33003 multi-level (F-SVS-01…04); generic TIFF JPEG/YCbCr except physical spacing (F-TIFF-01). No complete target dataset certified | `generic-tiff` stays `unverified` (never scientifically eligible) until a real file with valid spatial metadata passes; F-1…F-7 ratified; R-1 (smaller-axis downsample), R-2 (sub-pixel provenance), R-3 (0.05–20 µm/px generic-TIFF plausibility range: adapter policy, not a scanner or biological specification) ratified subject to C-F1, C-F2; matrices `.claude/architecture/010-format-compatibility.md` |
| G10-INSTANCE | Preflight refuses every detectable unsupported configuration (ADR-010B table); an instance never selects an ungranted GPU (fake inventories, no CUDA); two instances run concurrently without interference; TASK-010-004 A1 … A20 | **APPROVED** (final, TASK-011-000, 2026-12-10; approved with conditions by TASK-010-004-C, 2026-12-09); C-I1 … C-I5 and A1 … A20 accepted (§23, §24) | F-10-1, D-13, D-15; C-D1, C-D4; I-1 … I-10 individually ratified; DC-1 … DC-4 ratified subject to SPEC-011 (R-11-2, R-11-3); actual notebook environment UNVERIFIED (D-14) |
| G10-RELEASE-CPU | DATASET, PROJECT, INSTANCE, and at least one non-CZI format SUPPORTED | **PENDING** (not decided by TASK-011-000; facts in §23, §24) | C-D1: separate from GPU release. Not an operational AGDX release: no research-status project executed end to end, no dataset onboarded, notebook compatibility unverified |
| G10-RELEASE-GPU | RELEASE-CPU **and** F-B7 corrected **and** 005-B/005-C completed in the researcher deployment phase, with a scope covering the notebook environment (D-14) **and** G9-GPU-VALIDATION **and** a scientific-CUDA authorization (N-6) | PENDING; outside SPEC-010 | C-D1 |
| G9-GPU-VALIDATION (SPEC-009) | Hardware validation | **PENDING** | Not changed by SPEC-010 |

Every gate also requires the cross-cutting criteria of report §11.2: SurGen and C2-bound bytes unchanged, SPEC-009 goldens reproduced, default identity version 1, suite counts recorded with environment, dependency rules unchanged.

## 12. Testing strategy

Report §11.3 is normative. Synthetic fixtures and existing authorized local fixtures only (Gen-CZI, F-CZI-01, F-SVS-01 opt-in). No real-cohort training. New tests cover: multiple independent projects, tissue filters, label mappings, formats, patient-level split integrity, official split preservation, missing/invalid labels, unsupported formats, binary and multiclass, artifact isolation, reproducibility, compatible embedding reuse, concurrent independent experiments, and SurGen regression.

## 13. SPEC-011 interface (prepared, not implemented)

| `make` target (SPEC-011) | SPEC-010 command |
|---|---|
| `make setup` | `uv sync --extra …` (environment only) |
| `make init PROJECT=x` | `pathology-ai-project init --project projects/x` |
| `make validate PROJECT=x` | `pathology-ai-project validate …` (dataset, binding, formats, checksums, environment, devices, storage) |
| `make train PROJECT=x` | `pathology-ai-project extract …` then `train …` |
| `make evaluate PROJECT=x` | `pathology-ai-project evaluate …` |
| `make report PROJECT=x` | `pathology-ai-project report …` (JSON + Markdown facts; rendering is SPEC-011) |

The Makefile passes the project path and nothing else. *Superseded by SPEC-011 (`.claude/specs/011-researcher-experience.md`, planning under TASK-011-000). Superseded in detail by the reconciled interface inventory (`.claude/architecture/011-researcher-interface-inventory.md`, TASK-010-004-C): the target names above are proposals, not existing capabilities; wrappers must also activate the instance profile explicitly and fail closed without it (inventory §6.5).*

## 14. Constraints and governance

- Only authorized units are implemented (Unit 010-001 so far). No commit or push without the owner. No Co-Authored-By trailers.
- No AGDX inventory, deployment, NVIDIA workload, downloads or real-cohort training.
- No change to SPEC-008 protocol values, `c2-binding.json` or any file it lists; C2 stays paused, Phase D unstarted.
- No change to the default identity version or to SPEC-009 gate conditions. G9-GPU-VALIDATION stays PENDING.
- AGDX facts are deployment prerequisites, not development prerequisites: every unit is developed and accepted on the engineering host with synthetic fixtures and fake GPU inventories.
- Each new public dataset needs its own licence and data-permission record before any download (SPEC-008 pattern).

## 15. Open decisions

Report §12, D-1 … D-15; review decisions of 2026-12-06 in report §13. The most consequential is **D-1**: with CUDA scientific execution prohibited, the first release can be accepted on CPU, but cohort-scale foundation-model extraction on AGDX needs G9-GPU-VALIDATION.

## 17. Decisions D-13 … D-15 (G10-ARCHITECTURE, 2026-12-06)

**D-13 — Remote storage.** Local WSI sources are approved for R1. Remote WSI support stays deferred until a concrete dataset or deployment requirement justifies it. The local-filesystem requirements for writable artifact roots, ledgers and locks are preserved. Unsupported filesystems are never enabled silently.

**D-14 — Notebook and container certification.** The hardware certification scope is revisited during the researcher deployment phase and must cover the actual notebook execution environment. Bare-metal certification is never represented as certification of containerized, MIG or vGPU environments. Certification is neither expanded nor executed now.

**D-15 — Explicit GPU grants.** Approved for independent researcher instances; F-10-1 is implemented in Unit 010-004 (not 010-001). Requirements:
- never default to every physical GPU on the host; no explicit grant means zero available GPUs;
- requests exceeding the effective grant are rejected;
- `CUDA_VISIBLE_DEVICES` is respected, including empty and disabled (`-1`) values;
- a researcher configuration or grant file never expands an environment-imposed restriction; several restrictions combine by intersection;
- a grant file is not, by itself, proof of exclusive GPU ownership or administrator authorization; the trust boundary between the framework and the notebook resource allocator is documented;
- the SPEC-009 operator-managed execution mode is preserved;
- no silent fallback from CUDA to CPU;
- synthetic GPU inventories for development and tests; real hardware validation stays deferred.

**Finding disposition.** F-B7: mandatory before SPEC-009 hardware certification. F-10-1: mandatory in Unit 010-004. Neither blocks Unit 010-001.

## 18. Conditions C-D1 … C-D5 (architecture review; recorded 2026-12-07)

The architecture reviewer issued these conditions with G10-ARCHITECTURE; they were first persisted here at the Unit 010-001 implementation review. Verification: report 010-001 §10.

| ID | Condition | Recorded in | Unit 010-001 | Later units |
|---|---|---|---|---|
| **C-D1** Execution and release boundaries | CPU functional acceptance and scientific GPU release are separate gates. AGDX inventory is not a prerequisite for SPEC-010/011 development. Scientific CUDA execution stays prohibited until hardware validation and scientific authorization. F-B7 is mandatory before hardware certification. F-10-1 belongs to Unit 010-004 | §11, §17; ADR-010B D9 | Met: CPU only, no CUDA path, no GPU or inventory change, F-B7 and F-10-1 untouched | 010-002 refuses `device: cuda` (implemented: `ExecutionResources`, `test_cuda_requests_are_refused_at_validate`); 010-004 implements F-10-1 |
| **C-D2** Slide identity | Deterministic, namespace-qualified slide→image rule that keeps the slide id, yields a valid existing `ImageId`, separates datasets and case-sensitive ids, survives relocation, detects collisions, ignores labels and tasks, preserves historical SurGen identities; inputs, encoding, digest length, collisions, versioning and namespace/version consequences documented; `ImageId` grammar unchanged | ADR-010A D6; reference §1.1 | Met by `namespaced@1`; SurGen keeps `lowercase@1` | — |
| **C-D3** Dataset and task independence | Dataset records facts and raw labels; bindings interpret. Bindings reuse verified embeddings under existing identity and compatibility rules. Task labels and class mappings never enter embedding identities. Label inheritance, missing-label policies and exclusions preserved | ADR-010A D1, D3, conditions | Met; verified with two distinct bindings over identical encoder inputs | 010-002 reuses stores only through verification and the compatibility key (ADR-010B D5) |
| **C-D4** Researcher isolation | Independent instances only; no centralized service, API, container orchestration or shared experiment manager. Private lock namespaces give no cross-researcher GPU or storage coordination. Never assume access to every physical GPU | ADR-010B D9 | Met: nothing of the kind introduced | Requirements for 010-002 and 010-004 (ADR-010B D9) |
| **C-D5** Scientific integrity | Without patient ids: explicit `slide_is_patient`; leakage not checkable; no patient-level independence claim; slide-level and patient-level metrics distinguished; limitations kept through serialization and binding, and retainable downstream; no historical schema changed, a separate digest-bound document where needed | ADR-010A D4; reference §2 | Met within the unit: `bound-dataset/1` records `patient_identity` and `metric_unit`, and must carry both limitations; SPEC-007 labels point at it (`label_source_version` = `bound_id`) | **010-002**: experiment records and reports must carry the bound-dataset digest, its limitations and `metric_unit`, and label metrics as slide-level; no patient-level metric is reported until a patient-aggregation unit exists (D-9). **Implemented in 010-002** (pending G10-PROJECT): `project-experiment/1` and `project-report/1` (reference §5, §8) |

## 16. Deliverables

- `.claude/specs/010-multi-tissue-dataset-onboarding.md` (this document)
- `.claude/adr/010A-canonical-dataset-contract.md`, `.claude/adr/010B-independent-researcher-instances.md`
- `.claude/reports/010-readiness-assessment.md`
- `.claude/prompts/010-001-multi-tissue-foundation.md`, `.claude/architecture/010-dataset-contract.md`, `.claude/reports/010-001-multi-tissue-foundation.md`
- `.claude/architecture/project-roadmap.md` (updated)
- Unit 010-002: `.claude/prompts/010-002-research-project-contract.md`, `.claude/architecture/010-research-project-contract.md`, `.claude/reports/010-002-implementation-report.md`, `projects/research-examples/`

## 19. Unit 010-001 final approval and Unit 010-002 authorization (2026-12-07)

**Decisions recorded.** G10-ARCHITECTURE: approved with conditions. G10-DATASET: **APPROVED** (final). Unit 010-001: COMPLETE. Unit 010-002: authorized for implementation (TASK-010-002).

**Accepted Unit 010-001 results:** default 1328 passed / 97 skipped / 0 failed; extended 1377 passed / 48 skipped / 0 failed; 66 new tests relative to the SPEC-010 baseline; every applicable acceptance criterion passed; all 11 C2-bound files preserved; the historical 200-file smoke listing preserved; identity and storage goldens preserved; default identity version 1. Corrections R-1 … R-4 accepted. The recorded first-run failures and evidence limitations are preserved (report 010-001 §10.6, `evidence/010-001/review-first-run-failures.txt`).

**Publication.** Local commit `c053afe` was verified (clean tree; `origin/main` = `a1e05ae`, an ancestor of `c053afe`; no divergence; the reviewed diff `a1e05ae..c053afe` holds text files only, no data, credential, WSI, checkpoint, embedding or private inventory) and published by a normal fast-forward push (`a1e05ae..c053afe`). No history was rewritten; nothing was force-pushed; no trailer added.

**`a1e05ae` is an intermediate published snapshot** with known validation failures and incomplete evidence: its `domain/dataset_contract.py` docstring fails `test_core_has_no_hardcoded_dataset_vendor_model_or_target[domain]`, its review evidence files are partial run-1 outputs, and `review-default.txt` line 3 (and `review-extended.txt`) contain a local home path (pytest `rootdir`). That historical occurrence is preserved (no material security or privacy issue requiring a separate decision was found); `c053afe` carries the sanitized final evidence.

**Unit 010-002 conditions carried:** C-D1 (`device: cuda` refused at `validate`; no CUDA→CPU fallback; no GPU acquired), C-D4 (local command over local files; reports state that coordination is per instance), C-D5 propagation into experiment records and reports. Results: report 010-002.

## 20. G10-PROJECT decision and Unit 010-002 consolidation (2026-12-08)

**Decisions recorded (TASK-010-003).** G10-DATASET: APPROVED. G10-PROJECT: **APPROVED WITH CONDITIONS**. Unit 010-002 results accepted (baseline `c053afe` default 1328/97, extended 1377/48; final default 1415/97, extended 1464/48; 0 failures; 87 new tests; A1 … A10 PASS; 11 C2-bound files, the 200-file smoke listing and the identity and storage goldens preserved; default identity version 1). The first-run failure and its resolution are preserved (`evidence/010-002/first-run-failures.txt`).

**Deviations.** P-1 (`research-project.yaml`) APPROVED; P-2 (infrastructure placement) and P-3 (fixture pipeline) APPROVED WITH CONDITIONS. ADR-010B D10 and the contract reference §10 record them.

**Consolidation.** The fifteen verification items and the P-2/P-3 conditions were checked against the code (report 010-002 §17). No production change was needed; three tests were added for refusals that were implemented but not yet asserted (checkpoint mismatch at `extract`; re-signed record, predictions and evaluation documents; replacement of a finalized report). One statement was corrected: fixture checkpoint bytes depend on the file name (the archive prefix written by `torch.save`), not on chance.

**Unit 010-003** is authorized after the consolidated publication; its baseline is the consolidated Unit 010-002 revision. G10-FORMATS PENDING; G9-GPU-VALIDATION PENDING; C2 paused; Phase D unstarted.

**Consolidated revision (recorded after publication).** Unit 010-002 was committed as `2b592ef2ad00ab5cd0df05736611b297e5b6e24b` ("SPEC-010: integrate independent researcher project execution") and published by fast-forward `c053afe..2b592ef` (no force, no history rewrite, no trailer). It is the Unit 010-003 baseline; its code is byte-identical to the validated consolidation snapshot (default 1418/97, extended 1467/48).


## 21. Unit 010-003 decisions and real-fixture certification (TASK-010-003-B, 2026-12-08)

**Decisions recorded.** G10-DATASET and G10-PROJECT: APPROVED. `2b592ef`: accepted. Unit 010-003 implementation: APPROVED WITH CONDITIONS; synthetic results accepted (default 1518/117, extended 1567/68). F-1 (Aperio encoding gate), F-2 (generic TIFF `unverified`), F-3 (format-agnostic refusal reporting), F-5 (synthetic fixtures, `tifffile` development-only): APPROVED. F-4 (TIFF structure parser), F-6 (JPEG colour consistency), F-7 (format versus variant): APPROVED WITH CONDITIONS. Long validation runs on macOS use `caffeinate -dims`; wall-clock assertions unchanged.

**Real fixtures.** Four named OpenSlide test files acquired after verifying source, terms, size, publisher SHA-256 and disk space (F-SVS-02 … F-SVS-04, F-TIFF-01; `003-imaging-fixture-inventory.md`). Findings and corrections: per-level downsample overshooting level 0 on real pyramids (adapter now reports the smaller axis ratio); sub-pixel resampling at non-integer levels (recorded in provenance); generic TIFF placeholder resolution (reported as unknown); F-6 later-tile colour contradiction (checked per read tile). Outcome and evidence: report 010-003 §12–§19. G10-FORMATS: PENDING final review.

## 22. TASK-010-004: Unit 010-003 consolidation and Unit 010-004 authorization (2026-12-09)

Authority: `.claude/prompts/010-004-independent-instance-execution.md` (persisted verbatim). Decisions recorded:

- Published baseline `2b592ef`. G10-ARCHITECTURE, G10-DATASET, G10-PROJECT: APPROVED. **G10-FORMATS: APPROVED WITH CONDITIONS.** G10-INSTANCE, G10-RELEASE-CPU, G10-RELEASE-GPU, G9-GPU-VALIDATION: PENDING.
- Unit 010-003 evidence accepted (default 1536/157, extended 1589/104, extended + real 1645/48; C2 11/11; smoke listing unchanged; goldens unchanged; default identity 1; `tifffile` development-only). F-1 … F-7 ratified subject to C-F1 … C-F5.
- Developer conditions accepted: (1) `generic-tiff` stays unverified until a real file with valid resolution metadata passes; (2) R-1, R-2, R-3 ratified subject to C-F1, C-F2; (3) no complete dataset (CAMELYON, PANDA, TCGA, CPTAC) is certified by Unit 010-003.

Consolidation outcomes (report 010-003 Part C):

| Condition | Outcome |
|---|---|
| C-F1 spatial consistency | Met. The single-downsample representation maps level pixels to level 0 with an error linear in the position, below one level pixel at the far edge, never accumulated across levels; distinct from OpenSlide's ≤ 0.5 level-0 px sub-pixel decoder translation. Measured on real and synthetic pyramids; mask, plan, read, provenance and stored coordinates agree exactly. No new coordinate contract needed |
| C-F2 identity and cache | Met. Corrections reach the run identity through content (plan digest, patch-manifest digest); a store written under the 2b592ef geometry is never reused (regression test). `ADAPTER_VERSION` unchanged (shared with CZI; SurGen identities untouched). Limitation recorded: a project's own extraction index is reused as-is (010-002 semantics) |
| C-F3 generic TIFF eligibility | Met. Detection, engineering extraction, real-fixture conformance and scientific eligibility separated; research projects refuse unverified formats and non-real-fixture variants at extract and train; engineering projects carry the reason in their status. 0.05–20 µm/px ratified as an adapter policy |
| C-F4 JPEG colour | Risk existed for Aperio (explicit YCbCr declaration under Photometric RGB: silent max error 139). Per-read-tile check extended to Aperio JPEG levels; F-SVS-01 … 04 unaffected |
| C-F5 documentation | Reports, matrices, ledger and roadmap reconciled; earlier synthetic-only results marked historical |

**Publication.** Consolidation commit `bd4a938` (fast-forward from `2b592ef`, no trailer) = Unit 010-004 baseline.

**Unit 010-004 (2026-12-09).** Implemented per TASK-010-004 §4–§10: explicit GPU grants for the supervisor's instance profile (F-10-1, D-15), filesystem and storage preflight for every project and instance (D4, D-13), instance root and private lock namespace, recovery scenarios with real processes, SPEC-011 interface inventory (`.claude/architecture/011-researcher-interface-inventory.md`). Research projects stay CPU-only, identity version 1. Decisions I-1 … I-10: ADR-010B D11, report 010-004 §3. Remaining GPU-release prerequisites: report 010-004 §10. G10-INSTANCE PENDING; G10-RELEASE-CPU, G10-RELEASE-GPU, G9-GPU-VALIDATION PENDING.

## 23. TASK-010-004-C: architecture review of Unit 010-004 and consolidation (2026-12-09)

Authority: `.claude/prompts/010-004-C-instance-consolidation.md` (persisted verbatim). Recorded verdict:

- Unit 010-003 consolidated revision `bd4a938`: accepted. G10-FORMATS: APPROVED WITH CONDITIONS.
- Unit 010-004 implementation: accepted for consolidation. **G10-INSTANCE: APPROVED WITH CONDITIONS.**
- G10-RELEASE-CPU, G10-RELEASE-GPU, G9-GPU-VALIDATION: PENDING.
- Accepted Unit 010-004 validation: default 1586/161, extended 1639/108, extended + real 1699/48, +39 tests, 0 failures, C2 11/11, smoke listing unchanged; A1 … A19 PASS; A20 pending the inventory review.
- Ratified: explicit GPU grants, conflicting-grant refusal, operator-mode preservation, independent instances, local filesystem restrictions, recovery semantics. I-1 … I-10 resubmitted individually (report 010-004 Part C); no omitted decision is assumed ratified.

Consolidation conditions (detail: report 010-004 Part C; ADR-010B D12):

| Condition | Outcome |
|---|---|
| C-I1 pre-upgrade extraction index | The limitation was real: the index names no reader semantics. Every command that reuses an index now verifies it against the current reader without encoding and refuses a stale one with an actionable reason; regression tests with emulated 2b592ef artifacts (extract, train, evaluate, report, recovery, control). No new identity or schema; nothing deleted, rewritten or migrated |
| C-I2 storage reserve | Default and override ratified as implemented; override parsing hardened (ASCII digits); boundary, small-volume, invalid-value and wording tests; capacity / user-available space / quotas documented; no reservation or quota claimed; ENOSPC and notebook quotas not certified |
| C-I3 profile activation | Runtime proof that the researcher entry point never lists GPUs or initializes CUDA (with and without the profile); a set but invalid instance root is refused before GPU discovery; operator mode unchanged; SPEC-011 wrapper requirements recorded (inventory §6.5). Correction: GPU modules are loaded in the project process through `bootstrap` (no call reaches them) |
| C-I4 final validation | Report 010-004 Part C (counts, reconciliation, first-run failures, evidence `evidence/010-004/c-*`) |
| C-I5 interface inventory | Reconciled against the code; ten corrections to the draft; non-existing functionality listed |

Readiness distinctions (no operational AGDX release is claimed):

| Dimension | State |
|---|---|
| Framework implementation completeness | Units 010-001 … 010-004 implemented; binary and multiclass research projects run end to end on CPU with synthetic data |
| CPU scientific eligibility | Identity v1 on CPU, eligible formats and variants, non-synthetic encoder; no research-status project has been executed end to end (UNI never run in a project; no checkpoint configured) |
| Synthetic engineering validation | Complete for the six commands, recovery, isolation, instances and grants (fake GPU inventories) |
| Real-format conformance | CZI and the real-fixture Aperio variants; **`generic-tiff` unverified and scientifically ineligible** |
| Dataset-specific onboarding | None certified (SurGen remains the C2-bound baseline) |
| Actual notebook compatibility | UNVERIFIED (no AGDX access; filesystems, quotas, persistence, GPU allocation unknown; D-14) |
| GPU scientific authorization | None (N-6); G10-RELEASE-GPU and G9-GPU-VALIDATION PENDING |

Multilabel and ordinal classification remain outside R1 (Units 010-005, 010-006 not authorized). C2 paused; Phase D unstarted; SPEC-011 not started.

## 24. TASK-011-000: SPEC-010 closure (2026-12-10)

Authority: `.claude/prompts/011-000-spec-010-closure-and-researcher-experience.md` (persisted verbatim). Recorded verdict:

- Accepted: the reconciled interface inventory, report 010-004, consolidation commit `5fd3cd1`.
- **Unit 010-004: APPROVED.** C-I1 … C-I5: ACCEPTED. A1 … A20: ACCEPTED (A20 = the inventory).
- **I-1 … I-10: individually RATIFIED** (ADR-010B D11; report 010-004 §16), including I-5 (grants govern the supervisor's instance profile; research projects CPU-only), I-8 (storage refusal only at the reserve; extraction estimate a warning), I-9 (preflight for every project) and I-10 (acknowledgement in the project file, operational).
- **DC-1 … DC-4: RATIFIED**, subject to the researcher-interface requirements of SPEC-011: DC-1 (`plan` does not verify the index) with R-11-3 (status must not claim verified reuse); DC-3 (`validate` exit 0 with preflight refusals) with R-11-2 (readiness decided from structured output).
- **G10-INSTANCE: APPROVED. G10-FORMATS: APPROVED for the validated format and variant scope only. SPEC-010 R1 implementation: COMPLETE.**
- G10-RELEASE-CPU, G10-RELEASE-GPU, G9-GPU-VALIDATION: **PENDING**. Not an operational AGDX release; not a scientific validation claim.

Accepted validation of `5fd3cd1` (report 010-004 §18): default 1617 passed / 161 skipped; extended 1670 / 108; extended with all authorized real fixtures 1730 / 48; 0 failures; ruff, format and strict mypy clean; C2 11/11; smoke listing unchanged; historical identities and storage goldens unchanged. The code and tests of `5fd3cd1` are the validated tree (fingerprint re-computed, report 010-004 §23.2).

Documentation corrections (no runtime or test change): report 010-004 §22 diff statistics (actual `bd4a938..5fd3cd1`: 31 files, 9 modified, 22 added, +4629 / −128) and header; ephemeral acknowledgement = engineering execution only (not enforced on the status: finding R-11-6 for SPEC-011); research projects with ineligible formats are refused, not downgraded; wrapper exit codes (direct runner vs GNU Make); identity annotations (inventory §3.9). Historical findings, first-run failures and limitations kept.

**Publication.** `5fd3cd1` and the documentation closure commit are published to `origin/main` by a normal fast-forward push from `bd4a938`; the resulting baseline is the **published SPEC-010 baseline** for SPEC-011. The closure commit's own identifier is recorded in the SPEC-011 planning package (`.claude/specs/011-researcher-experience.md`, baseline line) and the delivery record (a commit cannot contain its own hash).

