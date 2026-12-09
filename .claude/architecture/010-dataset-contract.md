# 010 — Dataset Contract and Task Binding (reference)

**Status:** Implemented by SPEC-010 Unit 001 (2026-12-06); consolidated after implementation review (2026-12-07): `namespaced@1` image ids (C-D2), official-test accounting, patient-identity and metric-unit facts (C-D5). G10-DATASET: APPROVED WITH CONDITIONS, final approval pending.
**Related:** `../specs/010-multi-tissue-dataset-onboarding.md`, `../adr/010A-canonical-dataset-contract.md`, `../prompts/010-001-multi-tissue-foundation.md`, `../reports/010-001-multi-tissue-foundation.md`
**Code:** `domain/dataset_contract.py`, `domain/task_binding.py`, `application/dataset_service.py`, `infrastructure/dataset_sources.py`, `infrastructure/format_support.py`, `cli.py` (`pathology-ai-dataset`)

A researcher describes a dataset once (facts), then binds it to one task per project (interpretation). Nothing is inferred: every gap is a typed refusal or an explicit, recorded declaration.

## 1. Dataset directory (`pathology-ai.dataset/1`)

```text
my-dataset/
  dataset.yaml
  slides.csv
```

```yaml
schema: pathology-ai.dataset/1
dataset_id: camelyon16-local        # lowercase [a-z0-9._-]
version: "1"
display_name: CAMELYON16 (local copy)
provenance:                         # source, license, access_terms required; other keys allowed
  source: "<where the copy came from>"
  license: "<licence>"
  access_terms: "<data use agreement / terms>"
  retrieved_on: "2026-12-01"
roots: [wsi]                        # named roots; bound to directories at run time (--root wsi=PATH)
slides: slides.csv                  # a file next to dataset.yaml
slides_sha256: <sha256 of slides.csv>   # verified before any row is parsed
label_fields:
  tumor_status: {kind: categorical, level: slide, description: "metastasis present"}
official_split:                     # optional
  partitions: {train: train, test: test}   # source value -> train | validation | test
patient_identity: declared          # declared | slide_is_patient
image_id_rule: namespaced@1         # namespaced@1 (new datasets) | lowercase@1 (ids already in use) | column
limitations: []                     # optional free text, recorded
```

`slides.csv` (UTF-8, header required; unknown columns are refused):

| Column | Required | Notes |
|---|---|---|
| `slide_id` | yes | Token `[A-Za-z0-9._:-]`, ≤ 128, unique |
| `root`, `path` | yes | Declared root + normalised relative POSIX path (no `..`, no leading `/`) |
| `format` | yes | A known code (§4) |
| `patient_id` | unless `slide_is_patient` | Token; several slides per patient allowed |
| `image_id` | exactly when `image_id_rule: column` | Valid lowercase image id, unique |
| `sha256` | before extraction | Lowercase hex; verified by `validate --verify-checksums` |
| `tissue`, `specimen`, `site` | no | Tokens; usable as binding filters |
| `official_partition` | exactly when `official_split` is declared | One of the declared source values |
| `label.<field>` | one per declared field | Raw values; empty = missing label |
| `annotation.root`, `annotation.path`, `annotation.sha256`, `annotation.format` | no, all four together | Referenced, not consumed in R1 |

Cells are stripped of surrounding whitespace.

### Rules

| Rule | Error |
|---|---|
| Missing `patient_id` under `declared` (never inferred) | `PATIENT_IDENTITY` |
| `slide_is_patient`: patient = slide, fixed limitation added to every document | — (declared) |
| Patient-level label field disagreeing between slides of one patient | `PATIENT_IDENTITY` |
| Patient with slides in two official partitions (never repaired) | `GROUP_LEAKAGE` |
| Two slides with the same image id (any rule); an image id that is not what the declared rule derives | `DATASET_CONTRACT` |
| `lowercase@1`: slide id with `:`, or two slide ids equal after lowercasing | `DATASET_CONTRACT` |
| Unknown format code, malformed code | `DATASET_FORMAT` |
| Table bytes differ from `slides_sha256`; unknown keys or columns; path escaping its root | `DATASET_CONTRACT` |

The manifest digest contains no bound directory and no row order. The written document (`dataset-manifest.json`) is write-once and re-validated on read.

### 1.1 Slide → image identity (ADR-010A D6, condition C-D2)

The image id enters the embedding run identity (`EmbeddingRunIdentity.image_id`), so the rule decides which stores two datasets or two tasks can share. The `ImageId` grammar (`[a-z0-9][a-z0-9._-]{0,127}`) is unchanged.

| Rule | Image id | Use |
|---|---|---|
| `namespaced@1` | `<slug>-<tag>` | **New datasets** |
| `lowercase@1` | Lowercased slide id | Datasets whose image ids already exist under this form (the historical SurGen stores, e.g. `sr1482_40x_he_t130_01`). Not namespace-qualified |
| `column` | The `image_id` cell, as written | Image ids fixed by an earlier process; the researcher owns their uniqueness across datasets |

`namespaced@1`, normatively:

- **Canonical inputs:** the literal `pathology-ai.image-id/namespaced@1`, the namespace (the `dataset_id`) and the exact slide id (case-sensitive). Nothing else: not the dataset version, paths, roots, formats, checksums, labels, tasks or bindings.
- **Encoding:** the three strings joined by `\n`, UTF-8; `tag` = the first 32 hex characters (128 bits) of their SHA-256. `slug` = the slide id lowercased, `:` replaced by `-`, cut to 95 characters (readability only; uniqueness comes from `tag`). Total ≤ 128 characters.
- **Collisions:** two slides of one dataset with the same image id are refused (`DATASET_CONTRACT`), whatever the rule. Across datasets a collision needs a 128-bit SHA-256 prefix collision; it would still not alias different files, because the run identity also binds the source SHA-256 (`source_integrity`).
- **Versioning:** a change to the inputs, encoding or length is a new rule name (`namespaced@2`), never a new meaning of `namespaced@1`. The rule name is part of the dataset digest.

| Change | `namespaced@1` image ids | Embedding consequence |
|---|---|---|
| Files moved, roots rebound | Unchanged | Stores stay valid (the slide list binds image id and SHA-256, not the locator) |
| Labels, label fields, tasks, bindings, filters, split | Unchanged | Stores reusable across tasks (C-D3) |
| New dataset **version**, same `dataset_id` | Unchanged | Reusable where the source SHA-256 and every other run-identity field match; a changed file gets a new store through `source_integrity` |
| New **`dataset_id`** (namespace) | All change | New run identities; stores of the old namespace are not reused by the new one (they stay valid for the old one) |
| Slide id differs only in case (`S1` / `s1`) | Distinct | Two images. `lowercase@1` refuses such a dataset |

## 2. Task binding (`pathology-ai.task-binding/1`)

```yaml
schema: pathology-ai.task-binding/1
task:
  id: camelyon16-tumor
  version: "1"
  type: binary_classification       # or multiclass_classification (R1)
  classes: [normal, tumor]          # binary: negative first
  positive_class: tumor
label_field: tumor_status
mapping: {"Normal": normal, "Tumor": tumor}   # quoted raw values -> classes
exclude_values: []                  # raw values with no class in this task
missing_label: refuse               # refuse | exclude
patient_label_inheritance: forbid   # forbid | declared
filters: {specimen: [ffpe]}         # tissue / specimen / site allow-lists (optional)
split:
  strategy: official-test+group-stratified@1
  seed: 7
  validation_fraction: 0.2
```

| Rule | Error |
|---|---|
| Raw value neither mapped nor excluded (all listed, with counts) | `LABEL_MAPPING` |
| Missing label under `refuse` | `LABEL_MAPPING` |
| A class no raw value maps to; a mapping to a non-class; a value both mapped and excluded | `LABEL_MAPPING` |
| Unquoted YAML raw values (`0`, `yes`) | `DATASET_CONTRACT` |
| Patient-level field, a patient with several slides in scope, inheritance not declared | `PATIENT_LABEL_INHERITANCE` |
| Task type other than binary / multiclass (multilabel, ordinal, regression …) | `UNSUPPORTED_TASK` (never substituted) |

Every raw value falls in exactly one category (deviation I-2, approved with conditions on 2026-12-07; SPEC-007 label semantics unchanged):

| Category | Bound record | SPEC-007 record |
|---|---|---|
| Mapped raw value | `eligible`, class, raw value kept | `eligible` |
| **Missing raw label** (empty cell) | Refused under `refuse`; under `exclude`: `unlabeled`, reason `missing_label`, raw value empty | `unlabeled` (no value, no reason) |
| **Explicit task exclusion** (`exclude_values`) | `unlabeled`, reason `excluded_value:<raw>`, raw value kept | `unlabeled` |
| **Valid label withheld from training** (SPEC-007 `excluded`) | Never produced by a binding: a mapped value is always used. A bound document containing `excluded` is refused. Upstream withholdings of a `cohort/1` manifest are counted by cohort status in the projection's limitations | `excluded`, mandatory reason (SPEC-007) |
| **Unmapped or unrecognised value** | Refused, every value listed with its count (`LABEL_MAPPING`), fail closed | — |
| Outside the filters | Absent; counted (`filtered_out`) | — |

The reasons live in `bound-dataset.json`, which survives serialization unchanged; SPEC-007 allows a reason only on `excluded`, so its label records point at the bound document instead (`label_source_version` = `bound_id`).

### Splits

| Strategy | Requires | Result |
|---|---|---|
| `external@1` | Official train, validation (and optionally test) | Official assignment unchanged |
| `group-stratified@1` | No official split, or `ignore_official: "<reason>"` (recorded) | Generated later by SPEC-007 `generate_split` with the binding's seed and fractions |
| `official-test+group-stratified@1` | Official train and test, **no** official validation | Official test unchanged; validation drawn by patient from official train, stratified, seeded SHA-256 rank |

The bound dataset (`bound-dataset.json`, `pathology-ai.bound-dataset/1`) records every in-scope slide, its status, class, raw value, patient and partition, and the derivation. Its assignment enters SPEC-007 through `import_split` (`external@1`); `mil-split/1` is unchanged.

| Derivation key | When | Meaning |
|---|---|---|
| `strategy`, `filtered_out` | always | Split strategy; slides outside the filters |
| `metric_unit` | always | `slide`: SPEC-007 evaluates one prediction per slide; no patient-level metric exists in R1 (D-9) |
| `patient_identity` | always | `declared` or `slide_is_patient`, copied from the dataset |
| `seed`, `validation_fraction` | generated / hybrid | Split parameters |
| `official_assignment_digest` | `external@1`, hybrid | Digest of the official partition of every eligible slide |
| `official_test_digest`, `official_test_slides` | `external@1`, hybrid | Digest and size of the **whole** official test membership of the dataset |
| `official_test_evaluated`, `official_test_missing_label`, `official_test_excluded_value`, `official_test_filtered_out` | `external@1`, hybrid | What became of each official test slide in this task |

When fewer official test slides are evaluated than the official partition holds, the binding adds the limitation "official test partition: N of M slide(s) are evaluated …". Label policies and filters never move a slide between partitions.

### Limitations

The bound dataset carries every dataset limitation. Under `slide_is_patient` it must also carry "metrics computed from this binding are slide-level; with slide_is_patient they make no claim of patient-level independence between partitions"; a bound document without either limitation, or without `metric_unit` / `patient_identity`, is refused on construction and on read. No SPEC-007 schema changed: the MIL dataset reaches these facts through `label_source_version`. Carrying them into experiment records and reports is Unit 010-002 (SPEC-010 §18, C-D5).

## 3. CLI (`pathology-ai-dataset`)

| Command | Effect |
|---|---|
| `validate --dataset D [--root N=P] [--check-files] [--verify-checksums] [--out O]` | Facts; files exist under their root, content format equals the declared one, reader installed; SHA-256; writes `dataset-manifest.json` |
| `describe --dataset D` | Counts by patient, partition, tissue, specimen, site, raw label value, format (with support status) |
| `bind --dataset D --binding B [--out O]` | Writes `dataset-manifest.json`, `bound-dataset.json` and, for imported or hybrid splits, `split.csv` |
| `from-cohort --manifest M --root N --format F --license L --access-terms T [--out O]` | Read-only projection of a `cohort/1` manifest (eligible records) |
| `slide-list --dataset D --bound B --root N=P --out F` | `image_id,source,sha256` for extraction; refuses slides without SHA-256 or with an unsupported format |
| `label-table --bound B --stores S --out F` | SPEC-007 label table; `S` is `image_id,store_id`. Prints the `label_source` / `label_source_version` to use in the experiment config |
| `split-table --bound B --out F` | SPEC-007 `slide_id,partition` |

`--dataset` accepts a dataset directory or a written `dataset-manifest.json`. Output is JSON; a refusal exits with status 3 and `pathology-ai-dataset: <CODE>: <message>`. Tables and documents are write-once.

## 4. Format codes and support

`infrastructure/format_support.py` (the core names no format; the table is injected). Within a code, the reader refuses every untested variant, and `validate --check-files` names it ("the content is in a refused variant (…)"). Accepted files are reported with their variant and its evidence class (`files.variants` / `file_variants`), so a supported code never implies that every variant is certified. Variant-level evidence: `010-format-compatibility.md`.

Scientific eligibility (C-F3, TASK-010-004): a `research` project accepts only `supported` codes whose files are of a real-fixture validated variant; it refuses others at `extract` and `train` (exit 3). `unverified` codes stay extractable for `engineering` projects, whose status records why. Unit 010-003 certifies reader variants, not datasets.

| Code | Support | Note |
|---|---|---|
| `zeiss-czi` | supported | F-CZI-01, generated CZI |
| `aperio-svs` | supported | Real-fixture validated variants: JPEG/RGB single and multi-level (F-SVS-01, F-SVS-02), JPEG 2000 33005 and 33003 multi-level (F-SVS-03, F-SVS-04); other level encodings refused (Unit 010-003) |
| `generic-tiff` | unverified (extractable for engineering; not scientifically eligible) | JPEG/YCbCr multi-level real-fixture validated except physical spacing (F-TIFF-01 has placeholder resolution); none / deflate / JPEG-RGB synthetic only; OME-TIFF, SubIFD pyramids, other encodings and pixel types refused |
| `hamamatsu-ndpi`, `leica-scn`, `mirax`, `ome-tiff`, `philips-tiff`, `ventana-bif` | unsupported | Need a dataset and a tested fixture |
| `dicom-wsi` | out of scope | SPEC-003 |

## 5. From dataset to training (today, before Unit 010-002)

```bash
pathology-ai-dataset validate --dataset my-dataset --root wsi=/data/wsi --check-files --verify-checksums
pathology-ai-dataset bind --dataset my-dataset --binding binding.yaml --out bound/
pathology-ai-dataset slide-list --dataset bound/dataset-manifest.json --bound bound/bound-dataset.json --root wsi=/data/wsi --out slides.csv
# extraction (existing CLIs), then:
pathology-ai-dataset label-table --bound bound/bound-dataset.json --stores stores.csv --out labels.csv
# mil-experiment-config: dataset.labels = labels.csv; label_source / label_source_version as printed;
# split: {strategy: external@1, file: bound/split.csv} for imported or hybrid splits, or
#        {strategy: group-stratified@1, seed, fractions} with the binding's values (generated).
```

Unit 010-002 replaces this glue with the research project contract.
