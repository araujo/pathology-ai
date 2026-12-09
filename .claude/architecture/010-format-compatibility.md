# 010 — Format Capability and Dataset Compatibility Matrices

**Status:** SPEC-010 Unit 010-003, completed by TASK-010-003-B (2026-12-08); G10-FORMATS **APPROVED WITH CONDITIONS** (TASK-010-004 §1); consolidated under C-F1 … C-F5 (TASK-010-004 §2, 2026-12-09; report 010-003 Part C). **No complete target dataset (CAMELYON16/17, PANDA, TCGA, CPTAC) is certified by Unit 010-003.** Supersedes the format and dataset tables of `.claude/reports/010-readiness-assessment.md` §7 for current status.
**Related:** `003-reader-capability-matrix.md` (reader-level detail, §3–§3.3), `003-imaging-fixture-inventory.md` (F-* fixtures and provenance), `010-dataset-contract.md` §4, `infrastructure/format_support.py`, `plugins/imaging/openslide/{reader,tiff_structure}.py`, report `.claude/reports/010-003-implementation-report.md`.

## Evidence classes

- **REAL-FIXTURE VALIDATED**: the applicable conformance checks pass on an authorized real file (F-*), with independent evidence (structure vs tifffile, spacing vs the file's own metadata, pixels vs an independent decoder).
- **SYNTHETIC ONLY**: automated tests on files generated at test time (`tests/tiff_support.py`, generated CZI); no real file of the variant.
- **REFUSED**: refused explicitly (named at detection, backend resolution, open, dataset and project validation).
- **UNRECOGNISED**: no reader claims the content.

- **SCIENTIFICALLY ELIGIBLE** (C-F3): the format is `supported` **and** the file's variant is REAL-FIXTURE VALIDATED without qualification. Only then may a `research` project extract or train from it; otherwise the research path refuses (`pathology-ai-project extract|train`, exit 3) and an `engineering` project proceeds with the reason recorded in its status. Detection, engineering extraction, real-fixture conformance and scientific eligibility are four different things.

Earlier SYNTHETIC ONLY results for variants now real-fixture validated (report 010-003 §6–§8, Part A) are **historical intermediate findings**, preserved as such.

Researcher-facing validation (`pathology-ai-dataset validate --check-files`, `pathology-ai-project validate --check-files`) reports, per file, the variant and its evidence class (`files.variants`, `file_variants`; e.g. `JPEG/RGB, 3-level: real-fixture validated (F-SVS-02)` or `JPEG/RGB, 3-level: synthetic only`). The label is that of the variant, not of the file: a researcher's file of a validated variant is still not itself validated.

## 1. Per-variant certification

The 13 checks (TASK-010-003-B §6): 1 detection, 2 structure, 3 level count, 4 level sizes and downsamples, 5 spatial metadata, 6 coordinates, 7 regions across levels and tile boundaries, 8 pixels and channels, 9 boundaries, 10 tissue detection, 11 patch planning, 12 patch extraction, 13 source integrity.

| Format code | Variant | Real fixture | Checks passing on the real fixture | Certification |
|---|---|---|---|---|
| `zeiss-czi` | single plane, Bgr24, JPEG XR | F-CZI-01 | SPEC-003/004 conformance (unchanged) | **REAL-FIXTURE VALIDATED** |
| `aperio-svs` | JPEG/RGB, single level | F-SVS-01 | 1–13 (pixels identical to Pillow) | **REAL-FIXTURE VALIDATED** |
| `aperio-svs` | JPEG/RGB, multi-level | F-SVS-02 `CMU-1.svs` | 1–13 (levels 1–2: sub-pixel model, §3 of the reader matrix) | **REAL-FIXTURE VALIDATED** |
| `aperio-svs` | JPEG 2000 33005 (RGB), multi-level | F-SVS-03 `CMU-1-JP2K-33005.svs` | 1–13 | **REAL-FIXTURE VALIDATED** |
| `aperio-svs` | JPEG 2000 33003 (YCbCr samples), multi-level | F-SVS-04 `JP2K-33003-1.svs` | 1–13 (Pillow vs adapter ≤ 1) | **REAL-FIXTURE VALIDATED** |
| `aperio-svs` | JPEG 2000, single level | — | — | SYNTHETIC ONLY |
| `aperio-svs` | any other level encoding (deflate, LZW, none, …) | — | — | REFUSED |
| `generic-tiff` | JPEG/YCbCr, top-level reduced directories, multi-level | F-TIFF-01 `Generic-TIFF/CMU-1.tiff` | 1–4, 6–13; **5: the fixture's resolution is a placeholder** (10 px/cm = 1000 µm/px), correctly reported as unknown; tissue, planning and extraction run in pixels at a level | **REAL-FIXTURE VALIDATED except physical spacing** (valid-resolution reading: synthetic only) |
| `generic-tiff` | none, Adobe deflate, JPEG/RGB; single-level JPEG/YCbCr | — | — | SYNTHETIC ONLY |
| `generic-tiff` | SubIFD pyramids, unmarked reduced levels, OME-XML, LZW, JPEG 2000, WebP, Zstandard, JPEG XR, 16-bit, RGBA, planar, signed/float samples | — | — | REFUSED |
| `generic-tiff` | JPEG level whose read tiles declare a colour space contradicting Photometric | — | synthetic: refused at the read that touches the tile | REFUSED (per tile read; tiles never read are not checked) |
| `aperio-svs` | JPEG level whose read tiles declare YCbCr (JFIF / Adobe transform 1) under Photometric RGB | — | synthetic (C-F4): decoded silently with max error 139 before the change; now refused at the read that touches the tile. Real Aperio tiles declare nothing (all 24,943 tiles of F-SVS-01/02) | REFUSED (per tile read; tiles never read, colour markers in shared JPEGTables, and YCbCr samples that declare nothing or declare RGB are not detectable and not claimed) |
| (stripped TIFF), `ome-tiff`, `hamamatsu-ndpi`, `leica-scn`, `mirax`, `philips-tiff`, `ventana-bif` | any | — | — | UNRECOGNISED / not claimed / REFUSED |
| `dicom-wsi` | any | — | — | out of scope |

Format statuses (`format_support.py`): `zeiss-czi` supported; `aperio-svs` **supported** (its accepted variants are all real-fixture validated, except single-level JPEG 2000: synthetic only); `generic-tiff` **unverified** (extractable for engineering, never scientifically eligible) until a real generic TIFF with valid spatial metadata passes.

| Variant class | Engineering extraction | Scientific eligibility (research projects) |
|---|---|---|
| `zeiss-czi` single plane; Aperio JPEG/RGB 1- and multi-level; Aperio JPEG 2000 33003/33005 multi-level | yes | **yes** |
| Aperio JPEG 2000 single level (synthetic only) | yes | no: refused |
| `generic-tiff`, any accepted variant (format unverified; F-TIFF-01 lacks valid spacing) | yes, with valid spatial metadata for target-spacing plans | no: refused |
| REFUSED / UNRECOGNISED variants | no | no |

**Spatial metadata.** From the file only. Aperio: `MPP` in the ImageDescription (equal to OpenSlide's `mpp-x/y` on F-SVS-01…04). Generic TIFF: XResolution/YResolution with ResolutionUnit cm or inch. Absent, unit none, non-positive, or outside the plausible whole-slide range 0.05–20 µm/px → unknown, listed in `missing_metadata`, the ignored value recorded (`tiff.resolution-ignored`); never a default. Target-spacing planning then refuses; pixel-unit planning at an explicit level works and records unknown spacing.

**Level geometry.** The domain receives each level's smaller axis ratio as its downsample (OpenSlide's mean ratio made the far edge of real levels overshoot level 0). Pixels are located with OpenSlide's own downsample; at non-integer downsamples OpenSlide applies a ≤ 0.5 level-0 pixel bilinear translation, recorded in the read provenance.

**Spatial consistency (C-F1, TASK-010-004).** One downsample per level maps level pixel `x` to level 0 at `x · ds`. Where a pyramid's true scale differs from every size ratio (levels floored or ceiled), the level-0 position is off by `x · (true − ds)`: linear in the position, largest at the far edge and below one pixel of that level there; it never accumulates across levels (each level maps to level 0 directly). Measured by registration against level 0: all real Aperio levels and generic TIFF levels 1–4 (integer ratios): no position-dependent drift (≤ 5 level-0 px at ds 16, ≤ 2.5 µm at 0.499 µm/px; registration noise of a box model, not a trend); F-SVS-04 (ds 4.0002 / 8.0005) ≤ 3 px (0.75 µm); F-TIFF-01 levels 5–8 (floor-halved, true ratio 2^k): drift up to 137 level-0 px at level 8 (0.53 of a level-8 pixel; physical size unknown, spacing unknown). Tissue mask, plan, read request, provenance and stored coordinates use the same mapping (exact equality, tested). Evidence: `.claude/reports/evidence/010-004/cf1-spatial-consistency.txt`; tests `tests/integration/test_spatial_consistency.py`.

## 2. Dataset compatibility matrix

Dataset facts come from public documentation and are **not verified against data in this repository** (no dataset was downloaded). "Real dataset validation" = this repository has run its reader on that dataset's own files. None of CAMELYON, PANDA, TCGA or CPTAC has been validated end to end.

| Dataset | Documented format | Tested reader capability | Real dataset validation | Spatial metadata requirement | Unsupported / unknown variants | Remaining onboarding prerequisites |
|---|---|---|---|---|---|---|
| **SurGen** (baseline) | Zeiss CZI | REAL (F-CZI-01, a SurGen archive slide) | Yes (C2 pilot slides, smoke run) | CZI scaling (present) | multi-plane CZI refused | none for the baseline; not retrained |
| CAMELYON16 | Generic pyramidal TIFF (to confirm per file: layout and encoding) | JPEG/YCbCr multi-level: real (F-TIFF-01, an OpenSlide conversion, not a CAMELYON file); none/deflate/JPEG-RGB: synthetic | **No** | valid resolution tags (cm or inch) in each file; a placeholder or missing resolution leaves spacing unknown and target-spacing planning refuses | refused per file: other layouts/encodings | an authorized local CAMELYON slide as a real fixture (would also exercise valid spacing); `dataset/1` table; hybrid split |
| CAMELYON17 | Generic pyramidal TIFF | as CAMELYON16 | **No** | as CAMELYON16 | as CAMELYON16 | as CAMELYON16; pN stage needs patient-level aggregation (D-9) |
| PANDA | Multi-level TIFF (generic) | as CAMELYON16 | **No** | as CAMELYON16; to confirm per provider | as CAMELYON16 | real fixture; `slide_is_patient` with its limitation; ISUP as ordinal needs 010-006 |
| TCGA-LUAD / TCGA-LUSC | Aperio SVS (FFPE `DX`, frozen `TS`) | JPEG/RGB single and multi-level, JPEG 2000 33003/33005 multi-level: real (OpenSlide CMU-1 family and aorta slides, not TCGA files) | **No** | `MPP` in the Aperio description | encodings other than JPEG/RGB and JPEG 2000 refused; each file's variant is reported | `dataset/1` table with checksums; preparation (FFPE / frozen) as a declared field and filter; site-aware splitting (D-10) |
| TCGA-KIRC / KIRP / KICH | Aperio SVS | as TCGA-LUAD | **No** | as TCGA-LUAD | as TCGA-LUAD | as TCGA-LUAD |
| CPTAC | Aperio SVS (TCIA); DICOM (IDC) | SVS as TCGA; DICOM out of scope | **No** | as TCGA-LUAD | DICOM out of scope | as TCGA; slide-level tissue type is not a patient label |
| Custom researcher datasets | any listed code | per variant (§1) | per dataset | per §1 | per §1 | `dataset/1` table with checksums; `validate --check-files --verify-checksums` reports each file's variant and evidence and names any refused variant |

No dataset-specific logic exists in the core: datasets declare format codes; readers decide per file from content.

## 3. What would change a status

- `generic-tiff` → `supported`: an authorized real generic pyramidal TIFF **with valid resolution metadata** (e.g. a CAMELYON or PANDA slide) passes `tests/integration/test_real_format_conformance.py` and the reader conformance subjects.
- A SYNTHETIC ONLY variant → REAL-FIXTURE VALIDATED: an authorized real file of that variant, a new F-* entry, the same tests, and its `_EVIDENCE` entry in `plugins/imaging/openslide/reader.py`.
- A REFUSED variant → accepted: a tested fixture for it and an allow-list change (`_TESTED_ENCODINGS`, layout checks).
