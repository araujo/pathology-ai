# 003 — Imaging Fixture Inventory

**Status:** SPEC-003, 2026-10-16. No image file is committed to Git, and none is copied into the repository.
**Related:** `003-reader-capability-matrix.md`, `../specs/003-medical-imaging-formats-and-readers.md` §7.3, `../reports/003-medical-imaging-formats-and-readers.md`

## 1. Real fixtures (opt-in)

Tests read real fixtures through environment variables. When a variable is unset, the dependent tests are **skipped** and the reason is printed under `-ra`. When a variable is set, the file's size **and** full SHA-256 must match the values below, or the test **fails**; it is never skipped.

### F-CZI-01

| Field | Value |
|---|---|
| Format | Zeiss CZI (ZISRAW). JPEG XR, `Bgr24`, 1 scene, C/Z/T = 1 |
| Local path (outside repo) | `~/Downloads/digital-pathology-test/SR1482_40X_HE_T198_01.czi` |
| Environment variable | `PATHOLOGY_AI_WSI_FIXTURE_CZI` |
| Size | 77,963,616 bytes |
| SHA-256 | `8634d0551cb7c137ef9dc87f50a69f71a261c3e7817fc6a56aa8e329a13e8be4` (computed locally) |
| Source | SurGen dataset, EMBL-EBI BioImage Archive **S-BIAD1285** (DOI 10.6019/S-BIAD1285), released 2024-07-24. The archive's `wsi_file_paths.json` lists `SR1482_WSIs/SR1482_40X_HE_T198_01.czi` with size **77,963,616**, the same as the local file. The archive publishes no checksum. |
| Licence | **CC BY 4.0**, from the study metadata (`License: CC BY 4.0`). Attribution: cite the SurGen GigaScience article, doi:10.1093/gigascience/giaf086, and the archive DOI. |
| De-identification | The publication states that the data was de-identified ("removal or redaction of potentially identifiable information, including dates of diagnosis, date of death, and treatment details"). It records ethics approval (St Andrews CS16553; Lothian NRS BioResource REC 20/ES/0061 and 13/ES/0126). The adapter also surfaces no user, date or name metadata from the file. |
| How identity was established | Exact size match against the archive listing, plus a local SHA-256 pinned in the tests. The legacy `digital-pathology` repository names the archive (S-BIAD1285) but contains no licence or de-identification evidence; the evidence above was taken from the archive and the publication. |
| Expected metadata (asserted) | Level 0: 40470×13109. Native origin (-262063, 144720). Stored levels 1, 2, 4, 8, 16, 32, 64. 0.11123987969912646 µm/px. 216 level-0 subblocks. Overview 64.7% acquired. |

### F-SVS-01

| Field | Value |
|---|---|
| Format | Aperio SVS. JPEG, single pyramid level, 2220×2967 |
| Local path (outside repo) | `~/pathology-ai-fixtures/openslide/CMU-1-Small-Region.svs` |
| Environment variable | `PATHOLOGY_AI_WSI_FIXTURE_SVS` |
| Size | 1,938,955 bytes |
| SHA-256 | `ed92d5a9f2e86df67640d6f92ce3e231419ce127131697fbbce42ad5e002c8a7`. This equals the value in OpenSlide's `index.json`, which was downloaded alongside it. |
| Source | `https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/CMU-1-Small-Region.svs`, downloaded 2026-10-16 with owner approval |
| Licence | **CC0-1.0** (OpenSlide test-data `index.json`) |
| Expected metadata (asserted) | 2220×2967. 1 level. 0.499 µm/px. Objective power 20. RGBA. |


### F-SVS-02 … F-SVS-04, F-TIFF-01 (SPEC-010 Unit 010-003-B)

Acquired 2026-12-08 under TASK-010-003-B §4 (owner authorization of four named OpenSlide test files) for engineering reader conformance only (no clinical or scientific use). Source: `https://openslide.cs.cmu.edu/download/openslide-testdata/` (official OpenSlide test data; HTTP 200 on 2026-12-08). Publisher metadata: `index.json` fetched 2026-12-08 (identical to the 2026-10-16 copy) and the directory listings' licence column. Stored outside the repository in the local fixture directory (`<fixture root>`, beside F-SVS-01); never committed. For each file the local SHA-256 (computed after download with `hashlib`) **equals** the publisher's `index.json` value, and the size is identical. Acquisition record: `.claude/reports/evidence/010-003/acquisition-record.txt`; structure: `evidence/010-003/real-structure.txt`.

| Field | F-SVS-02 | F-SVS-03 | F-SVS-04 | F-TIFF-01 |
|---|---|---|---|---|
| Original file | `Aperio/CMU-1.svs` | `Aperio/CMU-1-JP2K-33005.svs` | `Aperio/JP2K-33003-1.svs` | `Generic-TIFF/CMU-1.tiff` |
| Licence / terms | CC0-1.0 (listing links the CC0 1.0 deed) | CC0-1.0 | publisher statement: "Free to use and distribute, with or without modification" (`index.json`: `distributable`; no standard licence id; no credit stated) | CC0-1.0 |
| Size (bytes) | 177,552,579 | 132,565,343 | 63,847,265 | 204,117,846 |
| SHA-256 (publisher = local) | `00a3d54482cd707abf254fe69dccc8d06b8ff757a1663f1290c23418c480eb30` | `9a1923cd9bcb260ba4d99d64f8d6e32550648c332ba48817f920662f3a513420` | `6205ccf75a8fa6c32df7c5c04b7377398971a490fb6b320d50d91f7ba6a0e6fd` | `73a7e89bc15576587c3d68e55d9bf92f09690280166240b48ff4b48230b13bcd` |
| Environment variable | `PATHOLOGY_AI_WSI_FIXTURE_SVS_MULTILEVEL` | `PATHOLOGY_AI_WSI_FIXTURE_SVS_JP2K` | `PATHOLOGY_AI_WSI_FIXTURE_SVS_JP2K_YCBCR` | `PATHOLOGY_AI_WSI_FIXTURE_TIFF` |
| Detected vendor / format | `aperio` / `aperio-svs` | `aperio` / `aperio-svs` | `aperio` / `aperio-svs` | `generic-tiff` / `generic-tiff` |
| Layout / level encoding | 3 tiled levels, 256-px tiles, JPEG/RGB; untiled thumbnail, LZW label, JPEG macro | 3 tiled levels, 240-px tiles, JPEG 2000 33005 (RGB) | 3 tiled levels, 256-px tiles, JPEG 2000 33003 (YCbCr samples, chroma 2:1 horizontally) | 9 tiled top-level directories (reduced levels NewSubfileType=1), 256-px tiles, JPEG/YCbCr |
| Levels | 46000×32914, 11500×8228, 2875×2057 | 46000×32893, 11500×8223, 2875×2055 | 15374×17497, 3843×4374, 1921×2187 | 46000×32914 … 179×128 (÷2 each) |
| OpenSlide downsamples | 1, 4.0001, 16.0005 | 1, 4.0001, 16.0032 | 1, 4.0004, 8.0018 | 1, 2, 4.0001, 8.0002, … 257.06 |
| Spatial resolution | 0.499 µm/px (Aperio `MPP`), 20× | 0.499 µm/px, 20× | 0.2498 µm/px, 40× | **XResolution 10 px/cm** → OpenSlide 1000 µm/px: a converter placeholder (same scan as CMU-1, 0.499 µm/px); reported as unknown by the adapter |

## 2. Synthetic-format fixtures (always run)

The CZI adapter tests (`tests/integration/test_czi_reader.py`, `tests/contract/test_reader_contracts.py`) write tiny CZI files with pylibCZIrw into `tmp_path`. The pattern was adapted from `digital-pathology/tests/pipeline/czi_fixtures.py`. The files cover:

- negative native origins;
- tile gaps (unacquired areas);
- known BGR values;
- two scenes;
- Z=2;
- `Gray8`;
- missing spacing;
- truncated and garbage files.

These files contain no patient data and are not counted as real WSIs for AC-002.

**Gen-TIFF (SPEC-010 Unit 010-003).** `tests/tiff_support.py` writes synthetic tiled pyramids into `tmp_path`: 1536×1024 level 0 at 0.25 µm/px, 3 levels (downsample 1/2/4), 256-px tiles, 128-px blocks whose colour encodes the block's (column, row). Variants: generic TIFF none, Adobe deflate, JPEG/YCbCr, JPEG/RGB; Aperio layout JPEG/RGB, JPEG 2000 33005 and 33003; tifffile pyramids with resolution in centimetres or inches, anisotropic, absent or ResolutionUnit none; sparse tiles; refused layouts (SubIFD, OME-TIFF, unmarked levels, 16-bit, RGBA, LZW, JPEG 2000 in generic TIFF, Aperio deflate, JPEG colour contradiction, strips). Writers: `tifffile` (development dependency, D-5) and a minimal standard-library TIFF writer for tiles encoded by Pillow (installed with the `openslide` extra). Deterministic per write; parameters and checksums: `.claude/reports/evidence/010-003/synthetic-fixtures.txt`. Not real WSIs; never committed.

## 3. Reproducing

```bash
export PATHOLOGY_AI_WSI_FIXTURE_CZI=~/Downloads/digital-pathology-test/SR1482_40X_HE_T198_01.czi
export PATHOLOGY_AI_WSI_FIXTURE_SVS=~/pathology-ai-fixtures/openslide/CMU-1-Small-Region.svs
# Unit 010-003-B (paths relative to the local fixture directory):
# PATHOLOGY_AI_WSI_FIXTURE_SVS_MULTILEVEL=<fixture root>/CMU-1.svs
# PATHOLOGY_AI_WSI_FIXTURE_SVS_JP2K=<fixture root>/CMU-1-JP2K-33005.svs
# PATHOLOGY_AI_WSI_FIXTURE_SVS_JP2K_YCBCR=<fixture root>/JP2K-33003-1.svs
# PATHOLOGY_AI_WSI_FIXTURE_TIFF=<fixture root>/Generic-TIFF/CMU-1.tiff
uv run pytest -q -W error -rs
# Fetch F-SVS-01 (CC0) again if needed:
curl -sSLO https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/CMU-1-Small-Region.svs
# F-CZI-01: download SR1482_WSIs/SR1482_40X_HE_T198_01.czi from S-BIAD1285 (CC BY 4.0)
```

## 4. Missing fixtures

| Format | Status |
|---|---|
| Multi-level SVS | F-SVS-02 (2026-12-08) |
| JPEG 2000 SVS | F-SVS-03 (33005), F-SVS-04 (33003) (2026-12-08) |
| Generic pyramidal TIFF with **valid** spatial metadata | none: F-TIFF-01 has placeholder resolution tags. Needed to promote `generic-tiff` beyond `unverified` (e.g. an authorized CAMELYON or PANDA slide) |
| Generic TIFF none / deflate / JPEG-RGB (real) | none; synthetic only |
| OME-TIFF | none; refused by the adapter |
| Multi-scene real CZI | none. Generated 2-scene CZI only |
| CZI with non-integer pyramid ratios | none |
