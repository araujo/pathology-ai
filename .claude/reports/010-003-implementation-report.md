# Report: TASK-010-003 — Unit 010-002 Consolidation and WSI Format Conformance (SPEC-010 Unit 003)

**Date:** 2026-12-08
**Consolidated Unit 010-002 revision (Unit 010-003 baseline):** `2b592ef2ad00ab5cd0df05736611b297e5b6e24b`, published by fast-forward `c053afe..2b592ef`
**Authorization:** G10-DATASET APPROVED; G10-PROJECT APPROVED WITH CONDITIONS; Unit 010-003 authorized after the consolidation (TASK-010-003)
**Gate:** G10-FORMATS — **APPROVED WITH CONDITIONS** (TASK-010-004 §1). Implementation approved with conditions (2026-12-08); completed by TASK-010-003-B (Part B, §12–§19); consolidated under C-F1 … C-F5 by TASK-010-004 (Part C, §20–§26, 2026-12-09) and published as a separate consolidation commit (§26). (§11 is the superseded pre-fixture recommendation.)
**Scope summary.** Real-fixture validated: Aperio JPEG/RGB single- and multi-level, Aperio JPEG 2000 33005 and 33003 multi-level (F-SVS-01 … 04); generic TIFF JPEG/YCbCr multi-level except physical spacing (F-TIFF-01). Synthetic only: Aperio JPEG 2000 single level; generic TIFF none / deflate / JPEG-RGB. Refused: every other layout, encoding and pixel type, and JPEG tiles a read touches that explicitly contradict Photometric (generic TIFF and, since C-F4, Aperio). Scientifically eligible (C-F3): supported formats in real-fixture variants only; `generic-tiff` stays `unverified` (engineering extraction only). **No complete target dataset (CAMELYON16/17, PANDA, TCGA, CPTAC) is certified by this unit.**
**Scope kept:** no Unit 010-004 code in the consolidation, no F-10-1, F-B7, SPEC-011 or Makefile; no AGDX, NVIDIA workload or scientific CUDA; no download (the four OpenSlide fixtures of Part B were the authorized acquisition); no real-cohort training or SurGen retraining; no C2-bound or SPEC-008 change; default identity version 1; no runtime dependency added. C2 paused; Phase D unstarted; G9-GPU-VALIDATION PENDING.

> **Historical intermediate findings (Part A, §1–§11).** At the time of Part A every generic TIFF and every multi-level or JPEG 2000 SVS file tested was generated at test time and no real file of those variants existed on this machine; the "BLOCKED BY FIXTURE" and "synthetic" statuses there are preserved as written. Part B replaced them with real-fixture evidence where §19.3 says so. Synthetic conformance and real-format validation are reported separately throughout.

---

## 1. Unit 010-002 consolidation (TASK-010-003 §2–§5)

Full record: report 010-002 §17. Summary:

- The fifteen verification items and the P-2/P-3 conditions were checked against the code. No production defect. Three tests added for refusals that were implemented but not asserted: checkpoint mismatch at `extract`; re-signed record / predictions / evaluation documents; replacement of a finalized report. Traceability A1 … A10, P-1 … P-3: report 010-002 §17.2.
- Correction: fixture checkpoint bytes are deterministic for a given file name and PyTorch version; `torch.save` prefixes archive members with the file stem, so a different file name gives different bytes (the earlier "not deterministic" statement was inaccurate).
- Validation on a snapshot byte-identical to the commit: default **1418 passed, 97 skipped**; extended **1467 passed, 48 skipped**; C2 11/11; smoke listing identical. Two earlier extended runs failed (1 and 2 SPEC-009 orchestration tests) because the host entered macOS idle sleep and those tests use wall-clock deadlines; established from `pmset -g log`; preserved in `evidence/010-002/consolidation-first-run-failures.txt`. Later runs use `caffeinate -dims`.
- Diff against `c053afe` reviewed (text only; no data, WSI, checkpoint, embedding, credential or private path; evidence sanitized). Commit `2b592ef` without trailer; `origin/main` = `c053afe` was its ancestor (0 behind, 1 ahead); normal push.

## 2. Step 0 — baseline at `2b592ef`

The commit's code and tests are byte-identical (`diff -r`, documentation excluded) to the snapshot validated in §1, so those runs are the baseline: static clean (347 formatted, mypy 239 files), default 1418/97, extended 1467/48, C2 11/11, smoke listing identical. Evidence: `evidence/010-002/consolidation-*.txt`.

## 3. Capability assessment

Before changing support, the existing adapter, detection, matrix, spacing, pyramid, coordinate, region, channel and integrity code was inspected (TASK-010-003 §7 checklist; task document §3), and the backend was probed in scratch with an ephemeral `tifffile`:

| Probe (OpenSlide 4.0.1) | Observation |
|---|---|
| tifffile pyramid, top-level levels without NewSubfileType | `generic-tiff`, **1 level** (reduced levels silently ignored) |
| same, levels marked NewSubfileType=1 | 3 levels, downsamples 1/2/4, exact pixels (none, deflate) |
| tifffile SubIFD pyramid | `generic-tiff`, **1 level** |
| Resolution cm / inch / absent / unit none | mpp 0.5 / 0.5 / none / none |
| JPEG tiles (Pillow), generic TIFF YCbCr or RGB | max error 1 / 0 |
| JPEG tiles declaring YCbCr (JFIF) under Photometric RGB | **wrong colours, max error 168, no error raised** |
| Aperio layout, JPEG/RGB multi-level; JPEG 2000 33005; 33003 | decoded; errors 0 / 0 / 2 |
| JPEG 2000 33005 in a generic TIFF | OpenSlide: `Unsupported TIFF compression: 33005` |
| sparse tile (byte count 0) | alpha 0 |
| `tifffile` writing JPEG / JPEG 2000 / LZW | needs `imagecodecs` (not authorized) |

Conclusions: a vendor allow-list is not a sufficient gate (silent level loss and silent colour errors); the existing adapter also accepted any Aperio encoding without evidence. Minimum change: allow-list `generic-tiff`, and read the TIFF structure in the adapter to refuse untested layouts, encodings and pixel types before OpenSlide decodes.

## 4. Implementation

| Area | File | Change |
|---|---|---|
| TIFF structure | `plugins/imaging/openslide/tiff_structure.py` (new) | Standard-library reader of the directory chain (classic and BigTIFF, both byte orders; bounded: 64 directories, cyclic and out-of-file offsets refused); only the tags needed; first-tile offset without loading per-tile arrays; `jpeg_colour`: the colour space a JPEG tile declares explicitly (JFIF, Adobe transform, component ids `R,G,B`), else none |
| Adapter | `plugins/imaging/openslide/reader.py` | `generic-tiff` vendor allow-listed (`GENERIC_TIFF_FORMAT`); `check_structure`: tiled first directory, no SubIFDs, no OME-XML, 8-bit RGB 3 contiguous unsigned samples, tested (compression, photometric) per vendor, generic JPEG colour consistency, generic reduced levels marked, every tiled directory exposed by OpenSlide with the same size. Run at probe (refused variant reported with its format code and reason), and at open before and after OpenSlide opens. Generic TIFF descriptions record `tiff.level-encoding` and a TIFF-resolution spacing source; **Aperio descriptions are unchanged** |
| Port | `ports/__init__.py` | `SourceProbe` docstring: not recognised + format code = a refused variant (no field added) |
| Application (generic) | `application/imaging_service.py`, `application/dataset_service.py` | Backend resolution and `check_files` name a refused variant ("is in a refused variant (openslide: refused: …)") instead of "no reader recognises"; each backend probes once. No format name |
| Status table | `infrastructure/format_support.py` | `generic-tiff` → `unverified` (extractable; D-5 forbids `supported` without a real fixture); `aperio-svs` note records variant evidence |
| Package | `plugins/imaging/openslide/__init__.py` | exports `GENERIC_TIFF_FORMAT` |
| Dependency | `pyproject.toml`, `uv.lock` | `tifffile>=2025.1` in the development group only (D-5). The readers do not import it |

Tested encodings: Aperio JPEG/RGB, JPEG 2000 33003 and 33005 (Photometric RGB); generic TIFF none, Adobe deflate, JPEG/RGB, JPEG/YCbCr. Everything else is refused.

## 5. Synthetic fixtures

`tests/tiff_support.py` (new): deterministic 1536×1024 level 0 at 0.25 µm/px, 3 levels, 256-px tiles, 128-px blocks whose colour encodes (column, row) so any pixel's position is identifiable. Writers: `tifffile` (none/deflate, resolution variants, SubIFD, unmarked, 16-bit, RGBA, OME) and a minimal classic-TIFF writer for tiles encoded by Pillow (JPEG, JPEG 2000, Aperio layout, sparse tiles, deliberately refused encodings). Parameters, library versions and SHA-256 of every variant (each written twice: identical bytes): `evidence/010-003/synthetic-fixtures.txt`. Nothing generated is committed. `tests/project_support.py` gained an `image_format` option (CZI default unchanged) writing the example slides as 3-level generic TIFF (JPEG/YCbCr) or Aperio SVS (JPEG/RGB) whose level 1 equals the CZI pixels.

## 6. Supported and unsupported capabilities

Normative matrices: `.claude/architecture/010-format-compatibility.md` (format variants and datasets), `003-reader-capability-matrix.md` §3–§3.2.

| Variant | Synthetic | Real | Format status |
|---|---|---|---|
| CZI single plane | TESTED (Gen-CZI) | TESTED (F-CZI-01) | supported (unchanged) |
| Aperio single-level JPEG | — | TESTED (F-SVS-01) | supported (unchanged) |
| Aperio multi-level JPEG | TESTED | **BLOCKED BY FIXTURE** | within `aperio-svs` |
| Aperio JPEG 2000 33005 / 33003 | TESTED (detection, metadata, decoding, spatial, conformance) | **BLOCKED BY FIXTURE** | within `aperio-svs` |
| Generic pyramidal TIFF (tested layout, 4 encodings) | TESTED | **BLOCKED BY FIXTURE** | unverified (extractable) |
| SubIFD pyramids, unmarked levels, OME-TIFF, JPEG colour contradiction, LZW, JPEG 2000 in generic TIFF, 16-bit, RGBA, Aperio deflate | REFUSED (tested) | — | — |
| Other compressions, planar, signed/float samples | REFUSED (same gate; not individually tested) | — | — |

## 7. Acceptance criteria

| ID | Criterion | Evidence | Status |
|---|---|---|---|
| A1 | Existing reader, CZI and SVS regression | Full suites; conformance subjects gen-czi, f-czi-01, f-svs-01, array-rgba unchanged and passing; `test_real_wsi_fixtures.py`, CZI tests; one existing test edited (`test_unrecognised_content_reports_the_declared_format_status` now uses `hamamatsu-ndpi`, since `generic-tiff` is no longer unsupported) | PASS |
| A2 | Synthetic generic pyramidal TIFF conformance | Conformance subjects `gen-tiff`, `gen-tiff-jpeg` (all 9 checks); `test_content_detection_and_pyramid_metadata` (7 variants); `test_lossless_generic_tiff_is_equivalent_to_the_in_memory_reference` (exact pixels, masks, decisions) | PASS (synthetic) |
| A3 | Pyramid and coordinate semantics | level sizes and downsamples; `test_region_reads_follow_level_and_coordinate_semantics` (7 variants × 3 levels: pixels, level-0 mapping, block identity); `test_boundaries_are_enforced_before_decoding`; sparse tile | PASS (synthetic) |
| A4 | Spatial metadata; missing-metadata refusal | `test_spatial_resolution_is_read_from_the_file_or_unknown` (cm, inch, anisotropic, absent, unit none); `test_target_spacing_planning_refuses_missing_or_unusable_spacing` (4); `test_pixel_units_with_an_explicit_level_need_no_spacing` | PASS |
| A5 | Patch planning and pixel extraction | `test_tissue_detection_patch_planning_and_extraction` (generic deflate exact; Aperio JPEG; generic JPEG): level 1 selected, exactly the stained blocks, pixels equal | PASS (synthetic) |
| A6 | Explicit format and compression refusals | `test_untested_variants_are_refused_explicitly` (11 cases: probe, resolution, open); `test_dataset_validation_detects_checks_and_names_refused_variants` (also checksum verification and mismatch); `tests/unit/test_tiff_structure.py` (malformed, cyclic, BigTIFF, JPEG colour rules) | PASS |
| A7 | Multi-level SVS conformance (real) | `test_real_svs_fixture_conformance[multi-level-svs]`, conformance subject `f-svs-multilevel`: prepared, skipped | **BLOCKED BY FIXTURE** (synthetic: PASS) |
| A8 | JPEG 2000 SVS conformance (real) | `test_real_svs_fixture_conformance[jpeg2000-svs]`, subject `f-svs-jp2k`: prepared, skipped | **BLOCKED BY FIXTURE** (synthetic: PASS) |
| A9 | Integration through dataset and project contracts | `tests/integration/test_research_project_formats.py`: binary example over generic TIFF and multiclass example over Aperio SVS, unchanged project files; `pathology-ai-dataset validate --check-files --verify-checksums`; `pathology-ai-project` validate (checksums verified), plan, extract (all stores created with `torch-fixture`), train, evaluate, report (engineering); independence of the two projects | PASS (synthetic, CPU) |
| A10 | Matrices with accurate evidence classes | `010-format-compatibility.md`; 003 matrix and fixture inventory; dataset contract §4; `test_format_statuses_match_the_evidence` | PASS |
| A11 | Historical artifacts and identities | Identity and storage goldens in both suites; C2 11/11 and smoke listing before/after; Aperio description strings unchanged (spacing source, decoder transformations enter manifests); default identity version 1 | PASS (§8) |

## 8. Test results

Evidence: `evidence/010-003/` (paths sanitized: `~`, `<tmp>`, `<user>`, `<host>`).

| Run | Static | Default | Extended (same six variables) | Integrity |
|---|---|---|---|---|
| Baseline `2b592ef` (§2) | clean; 347; mypy 239 | 1418 passed, 97 skipped | 1467 passed, 48 skipped | C2 11/11; smoke identical |
| **Final** (`final-*`) | clean; 352 formatted; mypy 244 files | **1518 passed, 117 skipped**, 0 failed (701 s) | **1567 passed, 68 skipped**, 0 failed (752 s) | C2 11/11 (`14fd2818…3039`) before and after; smoke listing identical (200 files) |

**Reconciliation.** New tests: 120 collected = 55 reader-conformance cases (subjects 4 → 10, × 9 checks = +54, and 1 new cross-backend test) + 65 in the new files (`test_tiff_structure` 14, `test_tiff_formats` 45, `test_research_project_formats` 6). Default: +100 passed, +20 skipped (18 conformance cases of the two blocked real SVS subjects, 2 blocked real tests); 1418 + 100 = 1518; 97 + 20 = 117. Extended: the same 20 skip (no authorized file exists for either variable); 1467 + 100 = 1567, 48 + 20 = 68. Skips remain categorized (`real fixture not configured` / `BLOCKED BY FIXTURE`); none counts as passed. No existing test changed outcome. Development first runs (test defects only): `evidence/010-003/development-first-runs.txt`. The historical smoke pipeline was not rerun.

## 9. Remaining fixture requirements

| Need | Prepared | Candidate (not downloaded) |
|---|---|---|
| Real multi-level Aperio SVS | `PATHOLOGY_AI_WSI_FIXTURE_SVS_MULTILEVEL` (size and SHA-256 pinned) | OpenSlide `Aperio/CMU-1.svs`, CC0, 177,552,579 bytes |
| Real JPEG 2000 Aperio SVS (33005) | `PATHOLOGY_AI_WSI_FIXTURE_SVS_JP2K` (pinned) | `Aperio/CMU-1-JP2K-33005.svs`, CC0, 132,565,343 bytes |
| Real JPEG 2000 Aperio SVS (33003) | not prepared | `Aperio/JP2K-33003-1.svs` |
| Real generic pyramidal TIFF | not prepared (no candidate named) | OpenSlide `Generic-TIFF/CMU-1.tiff`, or an authorized slide of a target dataset (CAMELYON, PANDA) |

Each needs owner approval to obtain; then set the variable and run the suites: no code change.

## 10. Architectural deviations and decisions for review

| # | Topic | What was done | Why |
|---|---|---|---|
| F-1 | Aperio encoding gate (behaviour change) | Aperio levels other than JPEG/RGB and JPEG 2000 33003/33005 are now refused; previously any encoding OpenSlide decoded was accepted | "Unverified compression variants explicitly identified" and "do not expand support because a backend recognizes a format"; F-SVS-01 and the tested variants pass; no historical store involved |
| F-2 | Generic TIFF status `unverified` | Extractable, labelled synthetic-only | D-5: `supported` needs a real fixture |
| F-3 | Refusal reporting in the application layer | A probe that is not recognised but carries a format code is reported as a refused variant (resolution and `check_files`) | Explicit refusals at validation time, not only at extraction; generic, no format name; the port gains no field |
| F-4 | Own TIFF parser instead of `tifffile` at runtime | Standard-library reader (263 lines) | No runtime dependency allowed; OpenSlide exposes no compression or SubIFD information |
| F-5 | Pillow used by test generators | JPEG and JPEG 2000 tiles encoded by Pillow (already installed by the `openslide` extra) via a minimal TIFF writer | `tifffile` cannot encode them without `imagecodecs` (not authorized) |
| F-6 | JPEG colour check scope | Only generic TIFF JPEG levels (tile 0 of each level); Aperio JPEG unchanged | Aperio tiles declare no colour space (F-SVS-01); checking one tile per level does not prove every tile |
| F-7 | Aperio multi-level / JPEG 2000 under the `supported` code | The format code stays `supported` (real single-level evidence); variant evidence is recorded per variant | Format codes are per format, not per variant; the dataset contract has no variant field |

## 11. Recommendation for G10-FORMATS (superseded by §19)

**Do not approve the complete gate.** G10-FORMATS requires, per format, the conformance suite on an authorized real fixture; for generic TIFF, multi-level SVS and JPEG 2000 SVS that evidence is **BLOCKED BY FIXTURE**. Recommended: (1) accept the implementation and the synthetic conformance (A1–A6, A9–A11 PASS); (2) ratify F-1 … F-7; (3) authorize obtaining the CC0 OpenSlide fixtures of §9 (and, for a dataset, an authorized local slide), then run the prepared tests; (4) keep `generic-tiff` at `unverified` until then; G10-RELEASE-CPU still needs a non-CZI format at `supported` beyond single-level SVS for multi-tissue datasets.

**STOP for implementation review at G10-FORMATS.** Unit 010-003 is not committed or pushed.

---

# Part B — TASK-010-003-B: real-fixture certification and consolidation (2026-12-08)

## 12. Decisions applied

G10-DATASET, G10-PROJECT: APPROVED; `2b592ef` accepted; Unit 010-003 APPROVED WITH CONDITIONS; synthetic results above accepted (default 1518/117, extended 1567/68, 120 tests). F-1, F-2, F-3, F-5 approved; F-4, F-6, F-7 approved with conditions (§14–§16). The torch.save correction and the macOS-sleep evidence stay preserved; every suite run here used `caffeinate -dims`; no wall-clock assertion was changed.

## 13. Fixture acquisition and provenance

| Step | Result |
|---|---|
| Official source | `https://openslide.cs.cmu.edu/download/openslide-testdata/` answered HTTP 200; `index.json` fetched 2026-12-08, byte-identical to the 2026-10-16 copy |
| Terms | CC0 for `CMU-1.svs`, `CMU-1-JP2K-33005.svs`, `Generic-TIFF/CMU-1.tiff` (listing links the CC0 1.0 deed). `JP2K-33003-1.svs`: `index.json` says `distributable`; the listing states "Free to use and distribute, with or without modification" (no standard licence id, no credit) — terms verifiable, recorded verbatim |
| Size and checksum | Publisher sizes and SHA-256 from `index.json`; after download, every local size and SHA-256 (computed with `hashlib`) **equals** the publisher's; F-SVS-01 re-verified |
| Disk | 39 GiB free before; ~552 MB downloaded, stored in the local fixture directory outside the repository; nothing committed |
| Record | `evidence/010-003/acquisition-record.txt`; inventory F-SVS-02 … F-SVS-04, F-TIFF-01 (`003-imaging-fixture-inventory.md`); structure `evidence/010-003/real-structure.txt` |

No candidate was unavailable; nothing was substituted; no dataset, checkpoint or embedding was downloaded.

## 14. F-4 — TIFF structure parser

Reviewed and hardened (structural inspection only; no decoder):

| Concern | Behaviour |
|---|---|
| Offsets and lengths | every out-of-line array must lie entirely inside the file (the whole array, not only the part read); tile entries must lie inside the file or be empty |
| Integer arithmetic, counts | Python integers (no overflow); per-tile arrays ≤ `MAX_TILES` (2^20) entries, other arrays ≤ 64 KiB, descriptions read ≤ 4 KiB; refused before any allocation (a 2^40 count is refused, tested) |
| Cycles, excess | visited-offset set; ≤ 64 directories, ≤ 512 tags per directory |
| Truncation | every prefix cutting the chain refused (tested) |
| Variants | classic and BigTIFF × little and big endian (tested; BigTIFF inline values left-justified) |
| Geometry | zero image or tile sizes refused; tile grid must match the entry count |
| JPEG markers | segment length < 2, missing SOI, stray bytes refused; scan stops at SOS; ≤ 64 KiB read per tile |
| Typed refusals | `TiffStructureError` inside the plugin, surfaced as `UNSUPPORTED_READ_OPERATION` (structure) or `CORRUPT_IMAGE` (tile table at read) |

Tests: `tests/unit/test_tiff_structure.py` (30).

## 15. F-6 — JPEG colour consistency

- **Probe (preserved):** a synthetic generic TIFF (JPEG/YCbCr) whose tile 0 is consistent but tile 7 declares RGB (Adobe transform 0) opened and read tile 7 **with max error 200, silently** (`evidence/010-003/real-independent-reference.txt`).
- **Correction:** every pixel the pipeline consumes (tissue mask, patches) goes through `read_region`; before OpenSlide decodes, the adapter now checks the marker segments of exactly the tiles the region covers (once per tile; ≤ 64 KiB each; tile table bounded), and refuses a contradiction (`UNSUPPORTED_READ_OPERATION`, tile named). Consistent tiles are unaffected (max error 1).
- **Tests:** `test_a_later_tile_contradicting_photometric_is_refused_before_decoding[level 0, level 1]` — detection and open accept the file; reads touching the bad tile and the preprocessing pipeline are refused.
- **Limit (stated, not claimed):** tiles never read are never checked; no full-slide scan is done at validation. Aperio JPEG is not checked per tile (its tiles declare no colour space; Photometric governs). Silent streams follow Photometric (TIFF TN2).

## 16. F-7 — format versus variant

Additive diagnostics, no schema change: the OpenSlide probe detail names the variant and its evidence class (`variant JPEG/RGB, 3-level: real-fixture validated (F-SVS-02)`; generic none/deflate/JPEG-RGB → `synthetic only`; refused variants → `refused: …`; unknown content → not recognised); `FileCheck.variant` (new optional field, default None); `pathology-ai-dataset validate --check-files` adds `files.variants`, `pathology-ai-project validate --check-files` adds `file_variants`. Format codes, the dataset schema and every identity are unchanged. F-SVS-01 remains compatible (its probe reports `JPEG/RGB, 1-level: real-fixture validated (F-SVS-01)`; all its existing tests pass).

## 17. Real-format conformance

Evidence for the 13 checks per variant: `tests/integration/test_real_format_conformance.py` (detection on a renamed file; structure equal to tifffile; level sizes; downsample rule; spacing vs the Aperio `MPP` or the TIFF tags; pixels at three levels and across four tiles vs **Pillow decoding of the raw tile bytes**; coordinates; boundaries at every level; source fingerprint), reader conformance subjects `f-svs-multilevel`, `f-svs-jp2k`, `f-svs-jp2k-ycbcr`, `f-tiff-01` (tissue detection, planning, extraction, determinism, handles, at a coarse level), `test_real_svs_fixture_conformance` (prepared in 010-003; byte-identical to OpenSlide), and `tests/integration/test_real_format_projects.py`.

**Findings on real files (preserved first runs: `evidence/010-003/real-first-runs.txt`):**

| # | Finding | Outcome |
|---|---|---|
| R-1 | 19/45 real conformance cases failed: OpenSlide's per-level downsample is the mean of the axis ratios (CMU-1 level 2: 16.0 / 16.00097 → 16.0005), so the far edge of every such level maps beyond level 0 and tissue detection (full mask-level read) was refused. Every real multi-level slide with unequal ratios would have been unusable; synthetic pyramids (exact ratios) could not show it | **Corrected** in the adapter: the domain gets the smaller axis ratio (footprint error < 1 level pixel on the other axis); OpenSlide reads are located with OpenSlide's downsample, so returned pixels are those of the requested level coordinates. Domain unchanged |
| R-2 | Non-integer levels: OpenSlide applies a bilinear sub-pixel translation (≤ 0.5 level-0 px). Measured: unshifted vs Pillow up to 22; bilinear model max 2.3 | Behaviour documented and **recorded in read provenance** (`DECODE_SUBPIXEL`); tests compare with the model (max ≤ 3, mean ≤ 0.6) |
| R-3 | F-TIFF-01 resolution 10 px/cm → 1000 µm/px for a 0.499 µm/px scan | **Corrected**: generic-TIFF spacing outside 0.05–20 µm/px is reported unknown and the ignored value recorded; never a default. Valid generic resolution on a real file stays unproven |
| R-4 | JP2K-33003: first independent reference disagreed by ~50 | Reference defect: chroma 2:1 subsampled, OpenJPEG already returns RGB; Pillow vs OpenSlide then agree (≤ 1) |
| R-5 | Two prepared-test failures after R-1 (reference location computed with the domain downsample) and test resource leaks / a sanity threshold in the new file | Test defects corrected; no bound weakened |

**Per-variant results:**

| Variant (fixture) | 1 detect | 2 struct | 3 levels | 4 sizes/ds | 5 spacing | 6 coords | 7 regions | 8 pixels (independent) | 9 bounds | 10–12 tissue/plan/extract | 13 integrity |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Aperio JPEG 1-level (F-SVS-01) | PASS | PASS | 1 | PASS | 0.499 = MPP | PASS | PASS | identical | PASS | PASS | PASS |
| Aperio JPEG 3-level (F-SVS-02) | PASS | PASS | 3 | PASS | 0.499 = MPP | PASS | PASS | L0 identical; L1–2 model ≤ 1.6 | PASS | PASS (8 µm/px) | PASS |
| Aperio JPEG 2000 33005 (F-SVS-03) | PASS | PASS | 3 | PASS | 0.499 = MPP | PASS | PASS | L0 identical; L1–2 model ≤ 1.7 | PASS | PASS (8 µm/px) | PASS |
| Aperio JPEG 2000 33003 (F-SVS-04) | PASS | PASS | 3 | PASS | 0.2498 = MPP | PASS | PASS | L0 ≤ 1; L1–2 model ≤ 2.3 | PASS | PASS (2 µm/px) | PASS |
| Generic TIFF JPEG/YCbCr (F-TIFF-01) | PASS | PASS | 9 | PASS | placeholder → unknown (correct refusal); valid reading **not demonstrated** | PASS | PASS | L0–1 identical; L2 model ≤ 1.7 | PASS | PASS (pixels, level 4) | PASS |

## 18. Research project integration (engineering only)

`tests/integration/test_real_format_projects.py`: a `dataset/1` over F-SVS-02, F-SVS-03, F-SVS-04 and F-TIFF-01 (publisher checksums pinned, invented labels, limitation stated), root bound by `${NAME}` (symlinks escaping a root are refused by the existing confinement, observed). `pathology-ai-dataset validate --check-files --verify-checksums`: 4 verified, formats `aperio-svs` ×3 / `generic-tiff`, each variant reported real-fixture validated. `pathology-ai-project init → validate --verify-checksums → plan → extract`: bounded extraction (pixels at stored level 2) with the random-weight `torch-fixture` encoder, 4 stores created, status `engineering`; CMU-1 as JPEG and as its JPEG 2000 export plan the same patches (13). No training (not required). The synthetic binary and multiclass end-to-end tests are unchanged and pass.

## 19. Validation, traceability and recommendation

### 19.1 Final validation (TASK-010-003-B §9)

All runs under `caffeinate -dims`, on the final tree (no file outside `.claude/` changed after the runs started). Evidence: `evidence/010-003/b-final-*.txt` (sanitized: `~`, `<fixture root>`, `<tmp>`, `<user>`, `<host>`).

| Run | Result |
|---|---|
| Static | ruff clean; 357 files formatted; mypy strict: no issues in 246 source files |
| Default | **1536 passed, 157 skipped**, 0 failed (661 s) |
| Extended, previous fixture environment (six variables) | **1589 passed, 104 skipped**, 0 failed (702 s) |
| Extended + the four new real fixtures | **1645 passed, 48 skipped**, 0 failed (716 s) |
| Goldens | identity v1 / v2 / v2-enforced and storage goldens reproduced inside every suite |
| C2 integrity (before and after) | `c2-binding.json` `14fd2818…3039`, **11/11** |
| Smoke listing (before and after) | identical to `a680a938` (200 files); smoke pipeline not rerun |

**Reconciliation against the accepted 010-003 results (1518/117, 1567/68).** New tests: 58 = parser hardening 16 (`test_tiff_structure` 14 → 30) + F-6 2 + reader-conformance subjects `f-svs-jp2k-ycbcr`, `f-tiff-01` 18 (2 × 9) + `test_real_format_conformance` 20 (4 × 5 fixtures) + `test_real_format_projects` 2. Default: +18 passed (16 + 2), +40 skipped (18 + 20 + 2, no real fixture configured) → 1536 / 157. Extended (previous env, F-SVS-01 set): +22 passed (+ the 4 F-SVS-01 real-conformance cases), +36 skipped → 1589 / 104. Extended + real: the 56 skipped real-fixture cases now run (18 conformance cases of `f-svs-multilevel`/`f-svs-jp2k` prepared in 010-003, 2 prepared `test_real_svs_fixture_conformance`, 18 new subject cases, 16 remaining real-conformance cases, 2 project cases) → 1589 + 56 = **1645**, 104 − 56 = **48**. The 48 remaining skips are exactly the long-standing categories (39 BLOCKED BY HARDWARE incl. V14/V15 Linux host, 1 BLOCKED BY PLATFORM, 6 UNI checkpoint not configured, 2 in-memory UNSUPPORTED); **no fixture-specific blocker remains**. No existing test changed outcome. First runs preserved: `evidence/010-003/real-first-runs.txt`, `development-first-runs.txt`. Existing tests edited in Part B: `test_reader_conformance.py` (subjects, bounded overrides; the missing-spacing branch now passes `()` explicitly so it still tests the default target spacing), `test_tiff_formats.py` (F-6, F-7 assertions, status test, prepared real test's reference location), `test_dataset_formats.py` unchanged since Part A — its edit keeps the original assertion (unrecognised TIFF-header bytes declared as an unsupported code → `DatasetFormatError` "… is unsupported", the code's status UNSUPPORTED, `dicom-wsi` OUT_OF_SCOPE), only the example code changed from `generic-tiff` to the still-unsupported `hamamatsu-ndpi`.

**Diff against `2b592ef`.** Code: `plugins/imaging/openslide/{reader,tiff_structure,__init__}.py`, `application/{imaging_service,dataset_service}.py`, `ports/__init__.py` (docstring), `infrastructure/{format_support,research_project_service}.py`, `cli.py` (`files.variants`), `pyproject.toml`/`uv.lock` (`tifffile` dev). Tests and generators under `tests/`. Documents under `.claude/`. `domain/`, `pipelines/`, `projects/cohorts/` unchanged; no WSI, checkpoint, embedding, credential or local path; text only.

### 19.2 Traceability

| ID | Requirement | Evidence | Status |
|---|---|---|---|
| A1 | Reader, CZI, SVS regression | full suites; gen-czi, f-czi-01, f-svs-01, array-rgba subjects unchanged | PASS |
| A2 | Generic pyramidal TIFF conformance | synthetic (Part A) + F-TIFF-01 real: 1–4, 6–13 | PASS (real except spacing) |
| A3 | Pyramid and coordinate semantics | synthetic; real: sizes = tifffile, downsample rule, level-0 mapping, sub-pixel model (§17) | PASS |
| A4 | Spatial metadata, missing-metadata refusal | synthetic; real Aperio = `MPP`; real generic placeholder → unknown | PASS |
| A5 | Planning and pixel extraction | synthetic exact; real subjects (tissue, planning, extraction) + research project | PASS |
| A6 | Format and compression refusals | 11 synthetic refusal cases; F-6 per-tile refusal | PASS |
| A7 | Multi-level SVS (real) | F-SVS-02: 1–13 | **PASS** (was BLOCKED BY FIXTURE) |
| A8 | JPEG 2000 SVS (real) | F-SVS-03 (33005), F-SVS-04 (33003): 1–13 | **PASS** (was BLOCKED BY FIXTURE) |
| A9 | Dataset and project contracts | synthetic projects (Part A) + real fixtures through dataset/project validate and extract (§18) | PASS |
| A10 | Matrices with evidence classes | `010-format-compatibility.md` §1; reader matrix §3–§3.3; inventory; `test_format_statuses_match_the_evidence` | PASS |
| A11 | Historical artifacts and identities | goldens; C2 11/11; smoke 200; Aperio description fields unchanged; default identity 1 | PASS |
| F-1 | Aperio encoding gate | F-SVS-01…04 accepted; untested encodings refused (tests) | APPROVED; verified |
| F-2 | Generic TIFF `unverified` | kept: real valid spacing not demonstrated | APPROVED; kept |
| F-3 | Format-agnostic refusal reporting | application code names no format | APPROVED; unchanged |
| F-4 | Parser bounded and structural only | §14; 30 unit tests | APPROVED WITH CONDITIONS; met |
| F-5 | Synthetic fixtures, `tifffile` dev-only | deterministic evidence kept | APPROVED; unchanged |
| F-6 | Colour consistency beyond tile 0 | §15: per-read-tile check; probe before/after | APPROVED WITH CONDITIONS; met, with the stated limit |
| F-7 | Variant evidence visible to researchers | §16: probe detail, `FileCheck.variant`, `variants` / `file_variants` | APPROVED WITH CONDITIONS; met |

### 19.3 Per-variant certification

| Variant | Certification |
|---|---|
| Aperio JPEG/RGB, single level (F-SVS-01) | REAL-FIXTURE VALIDATED |
| Aperio JPEG/RGB, multi-level (F-SVS-02) | REAL-FIXTURE VALIDATED |
| Aperio JPEG 2000 33005, multi-level (F-SVS-03) | REAL-FIXTURE VALIDATED |
| Aperio JPEG 2000 33003, multi-level (F-SVS-04) | REAL-FIXTURE VALIDATED |
| Aperio JPEG 2000, single level | synthetic only |
| Generic TIFF JPEG/YCbCr, multi-level (F-TIFF-01) | REAL-FIXTURE VALIDATED **except physical spacing** |
| Generic TIFF none / Adobe deflate / JPEG/RGB | synthetic only |
| All other layouts and encodings | refused |
| Format codes | `zeiss-czi`, `aperio-svs` supported; `generic-tiff` **unverified** |

### 19.4 Remaining limitations

- No real generic TIFF with valid resolution metadata: positive spacing reading of generic TIFF is synthetic only; target-spacing planning on F-TIFF-01 is refused by design.
- The F-6 check covers tiles that reads touch; unread tiles are not validated; Aperio JPEG tiles are not checked per tile.
- Sub-pixel resampling at non-integer OpenSlide levels (≤ 0.5 level-0 pixel) is inherent to OpenSlide; it is recorded, not removed. The reported level downsample (smaller axis ratio) approximates the footprint on the other axis by less than one level pixel.
- Independent pixel evidence uses Pillow's libjpeg-turbo/OpenJPEG; it is independent of OpenSlide's tile placement and colour handling, not of the codec libraries' families.
- The real fixtures are OpenSlide test slides (two scans); no CAMELYON, PANDA, TCGA or CPTAC file was read. Dataset onboarding prerequisites stay as listed in `010-format-compatibility.md` §2.
- The plausibility range 0.05–20 µm/px for generic TIFF resolution is a new rule (adapter-only) for review.

### 19.5 Recommendation

**G10-FORMATS: APPROVED WITH CONDITIONS.**

Evidence: every applicable check passes on authorized real fixtures for the four Aperio variants (A7, A8 now PASS) and on F-TIFF-01 except spatial metadata; pixels match an independent decoder (identical at level 0 and integer levels; at other levels equal to the documented sub-pixel model); three real defects found by the fixtures were corrected minimally in the adapter, with first runs preserved; all suites pass with 0 failures and no remaining fixture blocker; C2, smoke listing, goldens and the default identity version are unchanged.

Conditions proposed: (1) `generic-tiff` stays `unverified` until an authorized real generic TIFF with valid resolution metadata (preferably a target-dataset slide) passes the same tests; (2) ratify the three real-fixture corrections — smaller-axis level downsample (R-1), sub-pixel provenance (R-2), generic-TIFF plausibility range (R-3); (3) dataset onboarding (CAMELYON, PANDA, TCGA, CPTAC) still requires each dataset's own authorized files through `validate --check-files --verify-checksums`; no dataset is validated by this unit.

**STOP** (Part B). At that point nothing of Unit 010-003 was committed or pushed. G9-GPU-VALIDATION PENDING; C2 paused; Phase D unstarted. Consolidation and publication: Part C.



---

# Part C — TASK-010-004: Unit 010-003 consolidation under C-F1 … C-F5 (2026-12-09)

Authority: `.claude/prompts/010-004-independent-instance-execution.md` §1–§3. Accepted state: baseline `2b592ef`; G10-FORMATS **APPROVED WITH CONDITIONS**; F-1 … F-7 ratified subject to C-F1 … C-F5; the three developer conditions of §19.5 accepted. Recorded in SPEC-010 §11 and §22.

## 20. C-F1 — Spatial consistency

**Question.** Does the smaller-axis downsample (R-1) introduce accumulated coordinate error between tissue mask, plan, level 0, OpenSlide read locations, extracted pixels, stored coordinates and provenance?

**Representation.** The domain has one downsample `ds` per level and maps level coordinates to level 0 as `x · ds` (`domain/patching.py`, `domain/tissue.py` `MaskGrid`, `domain/reading.validate_region`). Every level maps to level 0 directly, so nothing is chained across levels. The adapter reports `ds = min(W0/w, H0/h)` and locates OpenSlide reads at `round(x · native)` (native = OpenSlide's mean ratio), so OpenSlide returns the pixels of level coordinate `x` (± its sub-pixel translation).

**Two separate effects.**

| Effect | Size | Depends on position | Where recorded |
|---|---|---|---|
| Coordinate mapping: true level-0 position of level pixel `x` minus `x · ds` = `x · (true − ds)` when the pyramid's true scale differs from `ds` (floored or ceiled level sizes) | below one pixel of that level at the far edge on each axis (the level's integer size cannot fix its scale more precisely); 0 when `ds` equals the true scale | yes, linear; largest at the far edge | the stored `level_rect` (integers) is exact; `level0` is derived |
| Decoder: OpenSlide's bilinear sub-pixel translation at non-integer native downsamples (R-2) | ≤ 0.5 level-0 px | no | `DECODE_SUBPIXEL` in read provenance and patch records |

**Measurements** (`evidence/010-004/cf1-spatial-consistency.txt`):

- *Geometry* of the four real multi-level fixtures: Aperio levels are floored with an exact integer ratio on one axis (CMU-1: 4 and 16 exactly in x), so `ds` is the nominal scale; F-SVS-04 (JP2K-33003) `ds` = 4.000229 / 8.000457; F-TIFF-01 levels 5–8 are floor-halved, so no size ratio equals the true `2^k`.
- *Real fixtures, registration* (level patch vs box-averaged level-0 pixels, at tissue nearest origin, ¼, centre, ¾, far corner of every reduced level): integer-ratio levels (all Aperio, F-TIFF-01 L1–L4) show no position-dependent drift: offsets 0 … ±5 level-0 px at ds 16 (≤ 2.5 µm at 0.499 µm/px), unordered in position (registration noise of a box model against the scanner's filter), ≤ 1 px at ds 4; F-SVS-04 ≤ 3 px (0.75 µm at 0.2498 µm/px); F-TIFF-01 L5–L8 drift linearly as predicted (−3 → −12 px at L5, up to −137 px at L8 = 0.53 of a level-8 pixel; physical size not stated: spacing unknown). The 2b592ef mean downsample would have been no better (e.g. F-TIFF-01 L5 32.014 vs `ds` 32.011 vs true 32) and made far-edge regions unreadable (R-1).
- *Synthetic, exact* (positional colour code, odd level-0 size, ceil and floor pyramids, levels 1–3, origin / centre / far edge): measured true-minus-claim equals `x · (2^k − ds)` within 1.5 level-0 px everywhere (0.5 sub-pixel translation + < 1 colour unit of OpenSlide's 8-bit fixed-point blending, measured −0.92 … +0.5 against the exact bilinear position); the analytic error itself is < one level pixel. A first assertion with 1.0 px (0.5 + 0.5, assuming round-to-nearest blending) failed by 0.011 px; the blend was then measured to truncate, and the bound was derived from that measurement, not fitted.
- *Chain consistency*: on a non-integer floored pyramid run through the preprocessing pipeline: mask grid cell = mask level `ds` (last cell stretched by `0 ≤ adj < cell`); plan `resolved.downsample` = level `ds`; every patch record's `level0` = `level_rect · ds` exactly; each region's provenance `level0` equals its record; every rectangle inside level 0; the planned level rectangles are exactly the stained blocks; extracted pixels equal a fresh adapter read. Embedding stores copy `level0` from the patch records (`domain/embedding.records_from_manifest`).

**Tests:** `tests/integration/test_spatial_consistency.py` (synthetic ceil/floor; chain; real registration for F-SVS-02, 03, 04, F-TIFF-01, opt-in).

**Outcome: met.** The error is bounded by one pixel of the level the coordinates are expressed in and does not accumulate; mask cells are at least one mask-level pixel, so mask–patch association is unaffected beyond the level grid. No arbitrary tolerance was introduced; the representation preserves the required semantics for planning and extraction. Recorded limitation: sub-level-pixel level-0 accuracy at coarse levels of pyramids whose true scale is not a size ratio (e.g. overlaying level-0 annotations on a level-8 mask) would need a per-axis or true-scale contract; nothing in R1 requires it.

## 21. C-F2 — Scientific identity and cache compatibility

| Change in Unit 010-003 | Represented in | Verification path |
|---|---|---|
| Reader implementation | `PatchManifest.reader` / `.backend` component versions; `ADAPTER_VERSION` **unchanged** (it is shared with the CZI adapter: bumping it would change CZI and SurGen manifests). Behaviour changes reach identity through the content below | store header = run identity; `CachedStoreProvider` reuses only an exactly equal header |
| Pyramid geometry (R-1) | `PatchPlan.plan_digest` (`resolved.downsample`, every candidate's `level0`, mask digest via `MaskGrid.cell_x`) → `EmbeddingRunIdentity.plan_digest`; per-patch `downsample`, `level0` in `PatchRecord` → `patch_manifest_digest` | as above |
| Spatial metadata (R-3, spacing source) | `ResolvedPatchGeometry.effective_spacing_um`, level selection, `PatchRecord.effective_spacing_um` → plan and manifest digests; `EmbeddingRecord.effective_spacing_um`, `field_of_view_um` | as above; `ModelInputSpec` spacing checks at encode time |
| Decoder transformations (R-2) | `PatchRecord.decoder_transformations`, `read_provenance_digest` → `patch_manifest_digest` | as above |
| Patch coordinates, plan content | plan and manifest digests; `records_digest` | as above |
| Effective encoder inputs | unchanged for given level coordinates (reads were already located at `round(x · native)` in 2b592ef); `input_spec`, `transforms` in the identity | encoder input contract |

Regression tests (`tests/integration/test_reader_identity_compatibility.py`): a "historical" project extracted with the 2b592ef geometry emulated (mean downsample, no sub-pixel note) on a pyramid whose level-1 ratios differ per axis; a second project reading it as its embedding cache re-extracts every slide (`created` = all, nothing `reused_from_cache`), its store ids are disjoint, the plan and patch-manifest digests differ, level rectangles are equal and level-0 rectangles and effective spacing differ; the cache bytes are unchanged. Control: the same pyramid with both projects on the current adapter reuses every store. Observed while building the test: under the 2b592ef geometry such pyramids could be extracted only with a level-0 tissue mask and no patch touching the far edge; otherwise extraction failed (R-1 reproduced: `INVALID_SPATIAL_REFERENCE`). Existing coverage of modified, incomplete and incompatible cached stores: `test_corrupt_incomplete_and_incompatible_cached_stores_are_refused` (010-002).

**Outcome: met; no identity conflict.** No new identity version, default identity 1, historical artifacts untouched (CZI adapter and descriptions unchanged; Aperio description fields unchanged; goldens reproduce). **Limitation recorded:** a project's *own* extraction index written before the upgrade is reused as-is by `extract` (010-002 semantics: an index is reused, never recomputed). For pyramids the old geometry could process at all, the embeddings are numerically identical (same pixels); only the recorded level-0 rectangles (< one level pixel) and the sub-pixel note differ. To regenerate them, a researcher extracts into a fresh artifact root. No such project is known (010-002 was published 2026-12-08).

## 22. C-F3 — Generic TIFF scientific eligibility

Four notions are now distinct in code and documents:

| Notion | Meaning | Where |
|---|---|---|
| Format detection | a reader recognises the content as a format code (or as a refused variant of it) | `SourceProbe`; `validate --check-files` |
| Engineering extraction | the format is `supported` or `unverified` (`EXTRACTABLE`), the variant is accepted and its input contracts hold (spacing etc.) | dataset `slide_list`, project `extract` |
| Real-fixture conformance | the file's variant is REAL-FIXTURE VALIDATED (`_EVIDENCE`) | probe detail, `file_variants` |
| Scientific eligibility | format `supported` (`SCIENTIFIC`) **and** variant real-fixture validated without qualification | `application/dataset_service.variant_ineligibility`, `ResearchProjectService._require_scientific_inputs`, `_format_notes` |

Changes: `ports` gains the evidence vocabulary (`VARIANT_MARKER`, `REAL_FIXTURE_EVIDENCE`, `SYNTHETIC_EVIDENCE`; the OpenSlide adapter uses it, probe text unchanged); `application.dataset_service` gains `SCIENTIFIC` and `variant_ineligibility` (no format name); a `research` project refuses at `extract` and again at `train` (an extraction index may come from an engineering run of the same project) any eligible slide in a non-`supported` format or whose probed variant is not real-fixture validated (exit 3, actionable message: declare `intended_use: engineering`); every project's status carries a reason per non-scientific format, so an engineering extraction is never reported as `research`. Engineering extraction of `generic-tiff` stays available. No schema changed (the extraction index is not extended: adding a field would make existing indexes fail their round-trip digest).

Tests: `tests/integration/test_scientific_format_eligibility.py` (unverified format engineering-only and refused for research; synthetic-only variant — single-level Aperio JPEG 2000 — refused for research and extracted for engineering; engineering extraction re-labelled research refused at `train`; a real-fixture variant passes the gate).

Ratified as an **adapter policy**: generic-TIFF spacing outside 0.05–20 µm/px is reported unknown (not a universal scanner or biological specification). Missing or invalid spacing stays unknown; nothing is inferred or defaulted. A real generic TIFF with valid resolution metadata remains a future certification requirement. No fixture was downloaded.

**Outcome: met.**

## 23. C-F4 — JPEG colour consistency (Aperio)

- *Real tiles:* all 24,943 JPEG tiles of F-SVS-01 and F-SVS-02 (every level) declare no colour space; their shared `JPEGTables` hold DQT/DHT only. Photometric RGB governs; the independent reference decodes them as RGB and equals OpenSlide (§17).
- *Probe* (synthetic one-level Aperio JPEG/RGB, six tiles): a tile **explicitly declaring YCbCr (JFIF)** decoded with **max error 139, silently**; consistent tiles (Adobe RGB, unmarked RGB samples, ids `R,G,B`) exact. Tiles holding YCbCr samples that declare nothing or declare RGB also decode wrongly (157, 133) but are indistinguishable from their markers.
- **Risk existed.** Minimum compatible protection: the F-6 per-tile check (tile 0 at open, every tile a read covers, markers only) now applies to Aperio JPEG levels as well as generic TIFF. After the change the explicit contradiction is refused (`UNSUPPORTED_READ_OPERATION`, tile named); every other tile reads as before.
- *Compatibility:* F-SVS-01 … F-SVS-04 and F-TIFF-01 pass every real-fixture test (format tests with all real fixtures: 215 passed); Aperio descriptions unchanged; no identity change (only refusals added).
- *Not claimed:* tiles never read; colour markers inside `JPEGTables`; samples that contradict a declaration they do not make.
- Tests: `test_an_aperio_tile_contradicting_photometric_is_refused_before_decoding[level 0, level 1]` (`tests/integration/test_tiff_formats.py`). Evidence: `evidence/010-004/cf4-aperio-jpeg-colour.txt`.

**Outcome: risk found and closed for explicit declarations.**

## 24. C-F5 — Documentation reconciliation

Updated: this report (header and scope summary; Part A marked as historical intermediate findings; Part C), `010-format-compatibility.md` (status, scientific-eligibility classes, Aperio colour row, C-F1 spatial paragraph), `003-reader-capability-matrix.md` (status; Aperio colour and spatial rows; historical SPEC-003 statement annotated), `010-dataset-contract.md` §4 (eligibility), SPEC-010 (status lines, gate ledger, §22), `project-roadmap.md`. All earlier findings, failures and evidence are preserved unchanged (`evidence/010-003/`). **No complete target dataset is certified by Unit 010-003.**

## 25. Consolidation validation (TASK-010-004 §3.1)

Same environments and fixture variables as Part B, every suite under `caffeinate -dims`, on the final consolidation tree (no file outside `.claude/` changed after the runs started). Evidence: `evidence/010-004/consolidation-*.txt` (sanitized).

| Run | Result | Reconciliation with the accepted 010-003 results |
|---|---|---|
| Static | ruff clean; 361 files formatted; mypy strict: no issues in 249 source files | 357 → 361 formatted (+4 test files); 246 → 249 mypy sources |
| Default | **1547 passed, 161 skipped**, 0 failed (738 s) | 1536 + 11 / 157 + 4: new passing = C-F1 synthetic 2 + chain 1, C-F2 2, C-F3 4, C-F4 2; new skips = 4 C-F1 real registrations (fixture not configured) |
| Extended, previous fixture environment | **1600 passed, 108 skipped**, 0 failed (792 s) | 1589 + 11 / 104 + 4 (same reasons) |
| Extended + all authorized real fixtures | **1660 passed, 48 skipped**, 0 failed (868 s) | 1645 + 15 / 48: the 4 real registrations run and pass; the 48 skips are the same long-standing categories as Part B §19.1 (39 BLOCKED BY HARDWARE incl. V14/V15 Linux host, 1 BLOCKED BY PLATFORM, 6 UNI checkpoint not configured, 2 in-memory UNSUPPORTED) |
| Architecture tests, identity and storage goldens | inside every suite, passing | unchanged |
| C2 integrity (before and after) | `c2-binding.json` `14fd2818…3039`, **11/11** | unchanged |
| Smoke listing (before and after) | identical to `a680a938` (200 files); smoke pipeline not rerun | unchanged |

No existing test changed outcome. Existing test edited in Part C: `tests/integration/test_tiff_formats.py` (one new test added; no existing assertion changed). First-run failures: `evidence/010-004/consolidation-first-runs.txt`.

## 26. Publication

Diff against `2b592ef` reviewed: code (`plugins/imaging/openslide/{reader,tiff_structure,__init__}.py`, `application/{imaging_service,dataset_service}.py`, `ports/__init__.py`, `infrastructure/{format_support,research_project_service}.py`, `cli.py`), development dependency (`pyproject.toml`, `uv.lock`: `tifffile`), tests and generators, documents and sanitized evidence under `.claude/`, and the persisted TASK-010-004 authorization. No WSI, checkpoint, embedding, prediction, credential, machine-specific path or private data. No Unit 010-004 implementation code. Committed without trailer and published by a normal fast-forward push; the commit is recorded in report 010-004 §1.2 and SPEC-010 §22 as the Unit 010-004 baseline.
