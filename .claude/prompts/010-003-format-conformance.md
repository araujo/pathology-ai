# TASK-010-003 — WSI Format Conformance for Multi-Tissue Datasets (SPEC-010 Unit 003)

**Status:** **Complete, uncommitted** (implemented 2026-12-08; implementation APPROVED WITH CONDITIONS; real-fixture certification by TASK-010-003-B, 2026-12-08). G10-PROJECT: **APPROVED**. G10-FORMATS: **PENDING** final architecture review. Report: `.claude/reports/010-003-implementation-report.md`; references: `.claude/architecture/010-format-compatibility.md`, `.claude/architecture/003-reader-capability-matrix.md` §3–§3.2, `.claude/architecture/003-imaging-fixture-inventory.md`.
**Authorization:** TASK-010-003 (2026-12-08): consolidation and publication of Unit 010-002; Unit 010-003 authorized after it. No commit or push of Unit 010-003 before implementation review.
**Baseline:** the consolidated Unit 010-002 revision (`main` at `2b592ef2ad00ab5cd0df05736611b297e5b6e24b`, published by fast-forward `c053afe..2b592ef`).
**Decision used:** D-5 (synthetic pyramidal TIFF via a development-only `tifffile`; authorized real fixtures opt-in; a format is SUPPORTED only with a real fixture).

## 1. Objective

Extend and validate WSI format support for multi-tissue researcher datasets through the existing reader port, OpenSlide adapter, capability gates, preprocessing services and patch contracts, in priority order: (1) generic pyramidal TIFF, (2) multi-level Aperio SVS, (3) JPEG 2000 Aperio SVS. CZI and single-level SVS behaviour is preserved. No dataset-specific reader; no format knowledge in `domain` or `application`.

## 2. Hard constraints

No Unit 010-004, F-10-1, F-B7, SPEC-011 or Makefile work; no AGDX, NVIDIA workload or scientific CUDA; no download of datasets, WSIs or checkpoints; no real-cohort training or SurGen retraining; no C2-bound or SPEC-008 protocol change; default identity version 1; no runtime dependency (only `tifffile` in the development group, D-5); no real WSI or large binary committed; synthetic and real evidence reported separately; a fixture-blocked validation is never a PASS.

## 3. Capability assessment (before the change)

| Area | Finding |
|---|---|
| OpenSlide adapter | Vendor allow-list `{aperio}`; any encoding OpenSlide decodes was accepted, so multi-level and JPEG 2000 SVS were claimed without evidence |
| Format detection | `OpenSlide.detect_format` (content). OpenSlide reports `generic-tiff` for any tiled TIFF, including OME-TIFF and SubIFD pyramids |
| Pyramid representation | OpenSlide exposes stored levels; for generic TIFF only directories marked reduced-resolution (NewSubfileType bit 0). Probed: a SubIFD pyramid and an unmarked pyramid each **silently collapse to one level** |
| Spacing | `openslide.mpp-x/y`; for generic TIFF derived from XResolution/YResolution with ResolutionUnit centimetre or inch; absent or unit none → unknown. Domain refuses target-spacing planning without spacing (`MissingSpatialMetadataError`) |
| Coordinates and regions | Level-0 location, level size; bounds checked before decoding (unchanged) |
| Channels / pixel type | RGBA uint8 from openslide-python (unchanged) |
| Encodings | OpenSlide trusts the TIFF Photometric tag: probed, JPEG tiles declaring YCbCr (JFIF) under Photometric RGB decode with **wrong colours** (max error 168), silently. JPEG 2000 under a generic TIFF is refused by OpenSlide itself |
| Conformance tests | `tests/contract/test_reader_conformance.py` parametrized by subject (gen-czi, f-czi-01, f-svs-01, array-rgba) |
| Source integrity | `ImagingService.open` fingerprints every source; research projects bind sources by pinned SHA-256 (`bind_source`) |
| Fixtures | Real: F-CZI-01, F-SVS-01 only (single-level JPEG). No multi-level or JPEG 2000 SVS, no generic TIFF on this machine. `tifffile` encodes only none/deflate without `imagecodecs` (not authorized) |

Minimum change: allow-list `generic-tiff`; read the TIFF directory chain in the adapter (standard library) and refuse every layout, encoding and pixel type not tested, before OpenSlide decodes; name the refusal at detection, resolution and dataset validation.

## 4. Acceptance criteria (G10-FORMATS)

| ID | Criterion | Evidence required |
|---|---|---|
| A1 | Existing reader, CZI and SVS regression compatibility | full suites; reader conformance unchanged for gen-czi, f-czi-01, f-svs-01, array-rgba |
| A2 | Synthetic generic pyramidal TIFF conformance | conformance subjects and `test_tiff_formats.py` |
| A3 | Pyramid and coordinate semantics | level sizes, downsamples, level-0 mapping, block identity |
| A4 | Spatial metadata validation, missing-metadata refusal | centimetre, inch, anisotropic, absent, unit none; planning refusals |
| A5 | Patch planning and pixel extraction | pipeline on synthetic tissue: level, positions, pixels |
| A6 | Explicit unsupported-format and compression refusals | SubIFD, OME-TIFF, unmarked levels, 16-bit, RGBA, LZW, JPEG 2000 in generic TIFF, Aperio deflate, JPEG colour contradiction, strips |
| A7 | Multi-level SVS conformance — conditional on an authorized real fixture | opt-in real test; synthetic evidence reported separately |
| A8 | JPEG 2000 SVS conformance — conditional on an authorized real fixture | opt-in real test; synthetic evidence reported separately |
| A9 | Integration through dataset and research project contracts | two synthetic CPU projects in different formats, init … report |
| A10 | Capability matrices with accurate evidence classes | format status table; matrices |
| A11 | Historical artifact and identity preservation | goldens, C2 11/11, smoke listing, Aperio descriptions unchanged |

Statuses: PASS, FAIL, BLOCKED BY FIXTURE.

## 5. Deliverables

`plugins/imaging/openslide/{tiff_structure.py, reader.py}`; `infrastructure/format_support.py`; generic refusal reporting in `application/{imaging_service, dataset_service}.py` and the `SourceProbe` docstring; `tests/tiff_support.py` (synthetic generators); tests; `tifffile` in the development group; matrices and references; SPEC-010 ledger; `.claude/reports/010-003-implementation-report.md`; `.claude/reports/evidence/010-003/`.

## 6. Stop conditions

STOP after implementation, validation and reporting for implementation review at G10-FORMATS. No commit or push of Unit 010-003. G9-GPU-VALIDATION PENDING; G10-FORMATS PENDING; C2 paused; Phase D unstarted.

## 7. TASK-010-003-B — real-fixture certification (2026-12-08)

**Conditions.** F-1, F-2, F-3, F-5 approved; F-4, F-6, F-7 approved with conditions. Acquisition of exactly four OpenSlide test files authorized subject to source, terms, size, checksum and disk-space verification (`Aperio/CMU-1.svs`, `Aperio/CMU-1-JP2K-33005.svs`, `Aperio/JP2K-33003-1.svs`, `Generic-TIFF/CMU-1.tiff`). No commit or push before final review.

| Condition | Done |
|---|---|
| F-4 parser review | Whole tag arrays bounds-checked against the file; tile arrays bounded (`MAX_TILES`), other arrays 64 KiB, descriptions read ≤ 4 KiB; zero sizes and tile sizes refused; segment lengths checked; tests for both byte orders × classic/BigTIFF, huge counts without allocation, offsets past EOF, cyclic chains, excessive tags/directories, every truncation prefix, typed refusals. No decoder |
| F-6 colour consistency | Synthetic later-tile contradiction returned wrong pixels (max error 200) silently; now every tile a region read covers is checked (markers only) before decoding; refused; documented limit: tiles never read are not checked |
| F-7 format vs variant | Additive: probe detail, `FileCheck.variant`, `files.variants` / `file_variants` report each file's variant and evidence class |
| Real conformance | 13 checks per variant: `tests/integration/test_real_format_conformance.py` (independent references), conformance subjects `f-svs-multilevel`, `f-svs-jp2k`, `f-svs-jp2k-ycbcr`, `f-tiff-01`; research-project path `tests/integration/test_real_format_projects.py` |
| Real findings corrected | level downsample overshoot (adapter: smaller axis ratio), sub-pixel provenance, implausible generic-TIFF resolution → unknown |

Report: `.claude/reports/010-003-implementation-report.md` §12–§19.

