# 003 — Reader Capability Matrix

**Status:** Implemented for SPEC-003 (Accepted 2026-10-16). Last verified 2026-10-16. Extended by SPEC-010 Unit 010-003 (2026-12-08; real fixtures F-SVS-02…04, F-TIFF-01 added by TASK-010-003-B; G10-FORMATS APPROVED WITH CONDITIONS; consolidated C-F1 … C-F5 by TASK-010-004, 2026-12-09): §3 updated, §3.1–§3.3 added; dataset-level view in `010-format-compatibility.md`.
**Related:** `../specs/003-medical-imaging-formats-and-readers.md`, `../adr/003-medical-imaging-reader-architecture.md`, `003-imaging-fixture-inventory.md`, `../reports/003-medical-imaging-formats-and-readers.md`

## Labels

Every cell uses one of five labels:

- **TESTED**: asserted by an automated test in this repository against the fixture named in the cell. Results are reproducible with the commands in the report.
- **PROBED**: observed by hand in a throwaway probe venv on this machine, without an automated test.
- **DOC**: documented by the library but not exercised here.
- **NO**: observed to fail, or not offered.
- **UNTESTED**: no fixture or probe.

## Fixtures

Two kinds of fixture are cited:

- **F-CZI-01** and **F-SVS-01** are real whole-slide images.
- **Gen-CZI** files are written by pylibCZIrw in `tmp_path` at test time. They contain synthetic content and are decoded by the real decoder, but they are not real WSIs.
- **Gen-TIFF** files (Unit 010-003) are written by `tests/tiff_support.py` at test time (tifffile for none/deflate; a minimal TIFF writer for tiles encoded by Pillow: JPEG, JPEG 2000; Aperio layout by ImageDescription). Synthetic content decoded by OpenSlide; not real scanner output. A **TESTED (Gen-TIFF)** cell is synthetic evidence only.

## 1. Adapters shipped

| Adapter | Package | Optional extra | Backend (tested version) | Format codes claimed | Licence |
|---|---|---|---|---|---|
| `czi-pylibczirw` | `plugins/imaging/czi/` | `pathology-ai[czi]` | pylibczirw 6.1.0 | `zeiss-czi` | LGPL-3.0. Approved for research and prototyping; commercial redistribution needs a separate compliance review. |
| `openslide` | `plugins/imaging/openslide/` | `pathology-ai[openslide]` | openslide-python 1.4.6, OpenSlide 4.0.1 (openslide-bin 4.0.1.2) | `aperio-svs`, `generic-tiff` (since Unit 010-003), tested layouts and level encodings only | LGPL-2.1 (openslide-bin bundles further permissive licences) |

The `czi` extra pulls in `cmake` as a declared runtime dependency of pylibczirw 6.1.0. It is not used at runtime by this adapter.

## 2. CZI: pylibczirw 6.1.0

| Capability | Status and evidence |
|---|---|
| Content detection | **TESTED** (Gen-CZI, F-CZI-01). Detection uses the `ZISRAWFILE` magic and works without pylibCZIrw installed. The extension is ignored. |
| Open / close / file handles | **TESTED** (Gen-CZI, F-CZI-01). The open file-descriptor count returns to its baseline after `close()`, after a context-manager error, and after 20 consecutive opens. Use after close raises `READER_CLOSED`. |
| Level-0 frame | **TESTED** (F-CZI-01). The frame is the scene's `scenes_bounding_rectangle_no_pyramid` = (-262063, 144720, 40470×13109), which equals `Information/Image SizeX/SizeY`. The padded `total_bounding_rectangle` (40512×13120) is **not** the image extent. |
| Native ↔ level-0 transform | **TESTED** (Gen-CZI with origin (-500, 300); F-CZI-01 with origin (-262063, 144720)). The relation is `native = level0 + origin` (`NativeFrameOffset`). Returned pixels are byte-identical to the raw `read(roi=native)`. |
| Pyramid levels | **TESTED**. On F-CZI-01 the stored subblock ratios are {1, 2, 4, 8, 16, 32, 64}, cross-checked by an independent enumeration in the test. On Gen-CZI, which has no stored pyramid, the adapter reports 1 level even though `zoom=0.5` decodes. |
| Level ≥1 spatial mapping | **TESTED** (F-CZI-01). Level-0 pixels averaged 2×2 match level 1 at the mapped area with MAE 1.58, against 7.15 when shifted by 8 px. |
| Non-integer downsample | **TESTED** in the domain (unit test, ds 1.5 and 4.0002). **UNTESTED** on a CZI fixture, because none has non-integer ratios. |
| Bounded region read | **TESTED**: two distinct 512×384 regions on F-CZI-01, plus several on Gen-CZI. |
| Channel order | **TESTED**. `Bgr24` decodes to uint8 `(h, w, 3)` in **BGR** order. Gen-CZI writes known (B, G, R) = (10, 120, 230) and reads back the same; on F-CZI-01 the output is identical to the raw backend. No conversion happens. |
| Other pixel types | **NO** (by design). `Gray8` is rejected with `UNSUPPORTED_READ_OPERATION` (Gen-CZI). Other types (Bgr48, Gray16, Bgra32, …) are **UNTESTED** and rejected. |
| Physical spacing | **TESTED**. F-CZI-01 gives 0.11123987969912646 µm (from `Scaling/Items/Distance`, metres). Gen-CZI without spacing gives `None`, listed in `missing_metadata`; pylibCZIrw writes 0 for unknown values, and the adapter treats 0 as unknown. |
| Scenes | **TESTED** (Gen-CZI, 2 scenes). The caller must choose a scene explicitly when there are several. An unknown scene is rejected; pylibCZIrw itself silently "reads" non-existent scene 5. Each scene has its own native origin. |
| C / Z / T > 1 | **NO** (by design). Gen-CZI with Z=2 is rejected; the adapter never picks a plane implicitly. |
| Channel subset selection | **NO**. Rejected with `UNSUPPORTED_READ_OPERATION`. |
| Out-of-bounds | **TESTED** (Gen-CZI, F-CZI-01). Rejected with `REGION_OUT_OF_BOUNDS` before the decoder is called, verified by a spy. pylibCZIrw itself pads with black. |
| Unacquired areas inside bounds | **TESTED**. Gen-CZI with a 32 px gap gives `NONE_ACQUIRED` or `PARTIALLY_ACQUIRED` with an exact mask. On F-CZI-01, the level-0 corner reads black and is `NONE_ACQUIRED`; the level-6 overview is 64.7% acquired, with near-white (>250) fill baked into the pyramid in unacquired areas. |
| Background versus tissue | **NO**. Imaged glass is acquired data; the reader does not segment tissue. This limitation is reported in every region. |
| Corrupt input | **TESTED**. A truncated Gen-CZI file and a file with a valid magic followed by garbage both raise `CORRUPT_IMAGE`. |
| Resource limits | **TESTED**. Requests over `ReadLimits` (default 4096×4096, matching the API v1 maximum) raise `REGION_LIMIT_EXCEEDED` before decoding. The payload size is exactly w·h·3 bytes. |
| Missing extra | **TESTED**. Without pylibCZIrw the file is still recognised and fails with `READER_BACKEND_UNAVAILABLE`, naming the `pathology-ai[czi]` extra; checked by a unit test and by a clean base-wheel install. |
| Peak memory | **PROBED** only: about 62 MB RSS to open F-CZI-01 and run 3 reads in a probe venv. No automated memory test exists; bounds are enforced by the request limits. |

## 3. Aperio SVS: OpenSlide 4.0.1

| Capability | Status and evidence (F-SVS-01 only) |
|---|---|
| Content detection | **TESTED**. `detect_format` = `aperio` is claimed. Other vendors are not claimed; for example, OpenSlide detects F-CZI-01 as `zeiss` but cannot decode it. |
| Metadata | **TESTED**: 2220×2967, 1 stored level, 0.499 µm/px from `openslide.mpp-x/y`, objective power 20. |
| Multi-level pyramid | **UNTESTED**. F-SVS-01 has a single level. |
| Bounded regions | **TESTED**. Two distinct regions, plus one edge region, are byte-identical to raw `read_region`. |
| Channel order | **TESTED**. Output is RGBA; alpha is kept. openslide-python's un-premultiplication is recorded as a decoder transformation. |
| No-data | **TESTED**: in-bounds regions are `ALL_ACQUIRED`, with an alpha-based mask. Alpha=0 holes in sparse slides are **UNTESTED**, because F-SVS-01 has none. |
| Out-of-bounds | **TESTED**: rejected before decoding. OpenSlide itself returns alpha=0 padding (**PROBED**). |
| Cleanup | **TESTED**: the file-descriptor count returns to baseline. |

**Not claimed:** general SVS compatibility. One small, single-level JPEG SVS has been tested on a real file. *(SPEC-003 statement, historical; Unit 010-003 adds the real-fixture variants of §3.1. General SVS compatibility is still not claimed.)*

### 3.1 Aperio variants (Unit 010-003)

| Capability | Status and evidence |
|---|---|
| Level-encoding gate | **TESTED**. Accepted tiled-level encodings: JPEG/RGB, JPEG 2000 33003 and 33005 (Photometric RGB); 8-bit, 3 contiguous unsigned samples. Others refused with `UNSUPPORTED_READ_OPERATION` before OpenSlide decodes. F-SVS-01 … F-SVS-04 all pass the gate |
| Multi-level JPEG | **TESTED** (F-SVS-02, real; Gen-TIFF). Detection, structure (= tifffile), 3 levels, spacing = Aperio `MPP`, coordinates, pixels equal to an independent Pillow decode (§3.3), boundaries, tissue / planning / extraction (conformance subject `f-svs-multilevel`), research-project extraction |
| JPEG 2000 33005 | **TESTED** (F-SVS-03, real; Gen-TIFF), as above |
| JPEG 2000 33003 | **TESTED** (F-SVS-04, real; Gen-TIFF), as above; Pillow vs OpenSlide ≤ 1 at level 0 (YCbCr→RGB rounding) |
| Pyramid completeness | **TESTED**: every tiled directory must be an OpenSlide level with the same size, else refused |
| Level downsample | **Changed (010-003-B)**: the domain receives the smaller axis ratio of each level (OpenSlide's mean ratio made the far edge of real levels overshoot level 0, refusing tissue detection); reads are located with OpenSlide's own downsample. Single-level F-SVS-01 unchanged |
| Description stability | Spacing source and acquisition of Aperio descriptions unchanged. Read provenance of non-integer levels gains the sub-pixel transformation (§3.3); F-SVS-01 (single level) is unaffected |
| JPEG colour consistency (C-F4, TASK-010-004) | **TESTED**: the generic-TIFF check (§3.2) now covers Aperio JPEG levels: tile 0 at open and every tile a read covers; a tile declaring YCbCr (JFIF, Adobe transform 1) under Photometric RGB is refused. Probed before the change: such a tile decoded silently with max error 139. Real Aperio tiles declare nothing (24,943 tiles of F-SVS-01/02 scanned); F-SVS-01 … F-SVS-04 unaffected. Not detectable, not claimed: YCbCr samples in a tile that declares nothing or declares RGB; colour markers in shared JPEGTables (real tables hold DQT/DHT only). Evidence: `.claude/reports/evidence/010-004/cf4-aperio-jpeg-colour.txt` |
| Spatial consistency (C-F1, TASK-010-004) | **TESTED**: level-0 mapping error of the single-downsample representation measured by registration against level 0 (≤ one level pixel at the far edge; no drift on integer-ratio levels); mask, plan, read, provenance and stored coordinates agree exactly. `010-format-compatibility.md` §1 |

### 3.2 Generic pyramidal TIFF: OpenSlide 4.0.1 vendor `generic-tiff` (Unit 010-003)

| Capability | Status and evidence (Gen-TIFF; real F-TIFF-01 for JPEG/YCbCr since 010-003-B) |
|---|---|
| Content detection | **TESTED**: `detect_format` = `generic-tiff`, extension ignored; probe detail names the level encodings |
| Layout | **TESTED**: tiled first directory; reduced levels in top-level directories marked NewSubfileType=1. SubIFD pyramids and unmarked reduced levels are **NO** (OpenSlide exposes one level; refused). OME-TIFF refused |
| Encodings | **TESTED**: none, Adobe deflate (exact), JPEG/YCbCr and JPEG/RGB (≤ 3 levels). LZW, JPEG 2000 in a generic TIFF, 16-bit, RGBA: refused (tested). Other compression codes, planar, signed/float: refused by the same gate (code) |
| JPEG colour consistency | **TESTED**: tile 0 of each JPEG level at open, and **every tile a region read covers** before OpenSlide decodes it (marker segments only, ≤ 64 KiB per tile, once per tile); a stream declaring YCbCr (JFIF) or RGB (Adobe transform 0, component ids `RGB`) against the opposite Photometric is refused. Probed before the per-tile check: a contradictory later tile was returned with max error 200, silently. Silent streams follow Photometric. Tiles never read are not checked (no full-slide scan) |
| Levels and downsamples | **TESTED**: 3 levels, 1/2/4 |
| Spacing | **TESTED**: XResolution/YResolution with ResolutionUnit cm or inch → `openslide.mpp-x/y`; anisotropic reported as written; absent or unit none → unknown, `missing_metadata`, never a default; spacing source recorded as `file:TIFF XResolution/YResolution/ResolutionUnit (…)` |
| Regions, coordinates, boundaries | **TESTED** at every level: pixels, level-0 mapping, block identity at a level-0 position, edge reads, out-of-bounds refused before decoding |
| No-data | **TESTED**: a sparse tile (byte count 0) reads alpha 0 and is reported in the valid-data mask; equal to the in-memory reference (lossless, exact) |
| Preprocessing | **TESTED**: tissue detection, target-spacing level selection (level 1 at 0.5 µm/px), patch positions and extracted pixels; research projects end to end |
| Real files | F-TIFF-01 (JPEG/YCbCr, 9 levels): detection, structure, levels, coordinates, pixels (§3.3), boundaries, pixel-unit planning and extraction **TESTED**. Its resolution tags are a placeholder (10 px/cm → 1000 µm/px): reported as **unknown** spacing (plausible range 0.05–20 µm/px), value recorded. Real reading of **valid** generic-TIFF resolution: not demonstrated (synthetic only) |

### 3.3 Independent pixel reference and sub-pixel semantics (010-003-B)

Raw tile bytes decoded by Pillow (libjpeg-turbo / OpenJPEG, shared JPEG tables merged) are compared with the adapter's regions on F-SVS-01 … F-SVS-04 and F-TIFF-01: at level 0 and at integer-downsample levels the pixels are **identical** (33003: ≤ 1, decoder YCbCr rounding). At levels whose OpenSlide downsample is not an integer, OpenSlide divides the integer level-0 location by that downsample and draws the tiles at the fractional position: a bilinear translation of at most 0.5 level-0 pixel. A bilinear model of the Pillow tiles reproduces OpenSlide's output within max 2.3 (unshifted: up to 22); such reads record the transformation in their provenance. Measurements: `.claude/reports/evidence/010-003/real-independent-reference.txt`.

## 4. Formats evaluated and not supported

| Format | Status |
|---|---|
| CZI with OpenSlide 4.0.1 or libvips 8.18.7 | **NO** (PROBED): `JPEG XR compression is not supported` |
| CZI with tifffile | **NO** (PROBED): not a TIFF file |
| Generic pyramidal TIFF | Claimed since Unit 010-003 (`unverified`): JPEG/YCbCr real (F-TIFF-01) except physical spacing, other encodings synthetic only (§3.2); not scientifically eligible (C-F3) |
| OME-TIFF, SubIFD pyramids | **NO**: refused (§3.2) |
| Other OpenSlide vendors (Hamamatsu, MIRAX, Philips, DICOM, …) | **UNTESTED**: not claimed by the adapter |
| CZI as OME-Zarr (S-BIAD1285 also publishes it) | **UNTESTED**: no reader |
| DICOM WSI, CT/MRI volumes | Out of scope (SPEC-003 §13) |

## 5. Phase A correction

The Phase A version of this matrix recorded `total_bounding_rectangle` (40512×13120 at x=-262080) as the level-0 box. That rectangle includes padded pyramid subblocks. The image's level-0 data rectangle is `total/scenes_bounding_rectangle_no_pyramid` (40470×13109 at x=-262063), which matches the file's own `SizeX/SizeY` metadata. The implementation and its tests use the latter.
