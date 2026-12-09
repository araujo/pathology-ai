"""SPEC-010 Unit 010-003: generic pyramidal TIFF and Aperio SVS variants through OpenSlide.

SYNTHETIC conformance (always run when the `openslide` extra is installed): every file is written
at test time by `tests/tiff_support.py` with known pixels, levels and spacing. Synthetic files
show that the adapter and OpenSlide handle these layouts and encodings; they are not real
scanner output. Real-format validation is separate: the opt-in fixtures at the end skip as
BLOCKED BY FIXTURE when unset, and a skip is never a pass.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("openslide", reason="optional extra pathology-ai[openslide]")

from application.dataset_service import EXTRACTABLE, DatasetService, FormatSupport  # noqa: E402
from bootstrap import Platform, build_image_backends, build_platform  # noqa: E402
from domain.errors import (  # noqa: E402
    DatasetFormatError,
    MissingSpatialMetadataError,
    PreprocessingCapabilityError,
    RegionOutOfBoundsError,
    UnsupportedImageFormatError,
    UnsupportedReadOperationError,
    UnsupportedResolutionError,
)
from domain.geometry import PixelSpacing  # noqa: E402
from domain.image import ChannelOrder  # noqa: E402
from domain.reading import RegionReadRequest  # noqa: E402
from infrastructure.dataset_sources import load_dataset  # noqa: E402
from infrastructure.format_support import FORMAT_SUPPORT, format_status  # noqa: E402
from infrastructure.runtime import FixedClock  # noqa: E402
from infrastructure.wsi_inventory import sha256_file  # noqa: E402
from plugins.imaging.openslide import OpenSlideBackend  # noqa: E402
from plugins.imaging.openslide.reader import GENERIC_SPACING_SOURCE, check_structure  # noqa: E402
from tests.conftest import REPO_ROOT  # noqa: E402
from tests.dataset_support import write_dataset  # noqa: E402
from tests.imaging_support import (  # noqa: E402
    SVS_JP2K_FIXTURE_ENV,
    SVS_JP2K_FIXTURE_SHA256,
    SVS_JP2K_FIXTURE_SIZE,
    SVS_MULTILEVEL_FIXTURE_ENV,
    SVS_MULTILEVEL_FIXTURE_SHA256,
    SVS_MULTILEVEL_FIXTURE_SIZE,
    fixture_path,
    source,
)
from tests.preprocessing_support import GLASS, PIPELINE, STAIN  # noqa: E402
from tests.tiff_support import (  # noqa: E402
    APERIO_J2K_RGB,
    DEFLATE,
    HEIGHT,
    JPEG,
    LEVELS,
    LOSSLESS,
    LZW,
    MPP,
    RGB,
    TOLERANCE,
    VARIANTS,
    WIDTH,
    Level,
    aperio_description,
    block_colour,
    encode_deflate,
    encode_jpeg,
    level,
    pattern,
    pyramid_levels,
    write_tifffile_pyramid,
    write_tiled,
    write_variant,
)

pytestmark = pytest.mark.filterwarnings("error")
FORMAT = {name: "aperio-svs" if name.startswith("aperio") else "generic-tiff" for name in VARIANTS}
SIZES = [(WIDTH >> k, HEIGHT >> k) for k in range(LEVELS)]
# F-7: evidence class of each synthetic file's VARIANT (a 3-level Aperio JPEG is the variant
# F-SVS-02 validated; generic none / deflate / JPEG-RGB have no real fixture).
EVIDENCE = {
    "generic-none": "synthetic only",
    "generic-deflate": "synthetic only",
    "generic-jpeg-rgb": "synthetic only",
    "generic-jpeg-ycbcr": "real-fixture validated (F-TIFF-01",
    "aperio-jpeg": "real-fixture validated (F-SVS-02)",
    "aperio-j2k-rgb": "real-fixture validated (F-SVS-03)",
    "aperio-j2k-ycbcr": "real-fixture validated (F-SVS-04)",
}


@pytest.fixture(scope="module")
def platform() -> Platform:
    return build_platform(REPO_ROOT, clock=FixedClock())


@pytest.fixture(scope="module")
def files(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Every synthetic variant, renamed to an extension that proves nothing."""
    root = tmp_path_factory.mktemp("tiff")
    return {name: write_variant(root / f"{name}.bin", name) for name in VARIANTS}


def tolerance(name: str) -> int:
    return 0 if name in LOSSLESS else TOLERANCE[name]


# --------------------------------------------------------------------------- A2 / A3


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_content_detection_and_pyramid_metadata(
    platform: Platform, files: dict[str, Path], name: str
) -> None:
    """A2/A3: detected from content (not the extension); level count, sizes, downsamples, spacing,
    pixel type and channel order are those written."""
    path = files[name]
    backend = platform.imaging.backends.resolve(source(path))
    assert backend.name == "openslide"
    probe = backend.probe(path)
    assert probe.recognised and probe.format_code == FORMAT[name], probe
    assert f"3-level: {EVIDENCE[name]}" in probe.detail, probe.detail
    with platform.imaging.open(source(path)) as image:
        d = image.describe()
    g = d.geometry
    assert d.asset.image_format.code == FORMAT[name]
    assert [(lv.width, lv.height) for lv in g.levels] == SIZES
    assert [lv.downsample for lv in g.levels] == [1.0, 2.0, 4.0]
    assert g.pixel_spacing == PixelSpacing(MPP, MPP) and not d.missing_metadata
    assert (d.channel_order, d.dtype, d.samples_per_pixel) == (ChannelOrder.RGBA, "uint8", 4)
    assert d.asset.source_checksum is not None  # source integrity fingerprint
    if FORMAT[name] == "generic-tiff":
        assert d.spacing_source == GENERIC_SPACING_SOURCE
        assert dict(d.acquisition)["tiff.level-encoding"]


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_region_reads_follow_level_and_coordinate_semantics(
    platform: Platform, files: dict[str, Path], name: str
) -> None:
    """A3/A5: at every level a region spanning block boundaries has the written pixels, opaque
    alpha, and level-0 coordinates = level coordinates x downsample; the colour at a level-0
    position identifies the block that contains it."""
    img = pattern()
    with platform.imaging.open(source(files[name])) as image:
        for k in range(LEVELS):
            ds = 2**k
            x, y, w, h = 200 // ds + 3, 100 // ds + 5, 160 // ds, 120 // ds
            region = image.read_region(RegionReadRequest(k, x, y, w, h))
            px = np.asarray(region.pixels)
            assert px.shape == (h, w, 4) and px.dtype == np.uint8
            assert (px[..., 3] == 255).all()
            expected = level(img, k)[y : y + h, x : x + w].astype(int)
            assert int(np.abs(px[..., :3].astype(int) - expected).max()) <= tolerance(name)
            r0 = region.provenance.level0
            assert (r0.x, r0.y, r0.width, r0.height) == (x * ds, y * ds, w * ds, h * ds)
            cx, cy = int(r0.x) + 64, int(r0.y) + 40  # a level-0 position inside the region
            got = px[(cy - int(r0.y)) // ds, (cx - int(r0.x)) // ds, :3].astype(int)
            want = np.array(block_colour(cx // 128, cy // 128))
            assert int(np.abs(got - want).max()) <= tolerance(name)


@pytest.mark.parametrize("name", ["generic-deflate", "aperio-jpeg"])
def test_boundaries_are_enforced_before_decoding(
    platform: Platform, files: dict[str, Path], name: str
) -> None:
    with platform.imaging.open(source(files[name])) as image:
        for k, (w, h) in enumerate(SIZES):
            edge = image.read_region(RegionReadRequest(k, w - 16, h - 16, 16, 16))
            assert np.asarray(edge.pixels).shape == (16, 16, 4)
            with pytest.raises(RegionOutOfBoundsError):
                image.read_region(RegionReadRequest(k, w - 15, h - 16, 16, 16))
            with pytest.raises(RegionOutOfBoundsError):
                image.read_region(RegionReadRequest(k, -1, 0, 4, 4))


def test_a_sparse_tile_is_reported_as_no_data(platform: Platform, tmp_path: Path) -> None:
    """A tile with byte count 0 is unacquired: alpha 0, reported in the valid-data mask."""
    path = write_tiled(
        tmp_path / "sparse.tif",
        pyramid_levels(
            pattern(),
            compression=DEFLATE,
            photometric=RGB,
            encode=encode_deflate,
            missing=frozenset({(5, 3)}),
        ),
    )
    with platform.imaging.open(source(path)) as image:
        region = image.read_region(RegionReadRequest(0, 1024, 512, 512, 512))
    mask = np.asarray(region.valid_data.mask)
    assert not mask[256:, 256:].any() and mask[:256, :].all()
    fraction = region.valid_data.acquired_fraction
    assert fraction is not None and 0.0 < fraction < 1.0


# --------------------------------------------------------------------------- A4 spacing


@pytest.mark.parametrize(
    ("kw", "expected"),
    [
        ({"unit": "CENTIMETER"}, (MPP, MPP)),
        ({"unit": "INCH"}, (MPP, MPP)),
        ({"mpp": (MPP, 2 * MPP)}, (MPP, 2 * MPP)),
        ({"mpp": None}, None),
        ({"unit": "NONE"}, None),
    ],
    ids=["centimetre", "inch", "anisotropic", "absent", "unit-none"],
)
def test_spatial_resolution_is_read_from_the_file_or_unknown(
    platform: Platform, tmp_path: Path, kw: dict[str, Any], expected: tuple[float, float] | None
) -> None:
    """A4: spacing comes from the TIFF resolution tags; without them (or with ResolutionUnit
    none) it is unknown and listed as missing, never a default."""
    path = write_tifffile_pyramid(tmp_path / "s.tif", **kw)
    with platform.imaging.open(source(path)) as image:
        d = image.describe()
    spacing = d.geometry.pixel_spacing
    if expected is None:
        assert spacing is None and d.spacing_source is None
        assert "physical_spacing" in d.missing_metadata
    else:
        assert spacing is not None
        assert (spacing.x_um, spacing.y_um) == pytest.approx(expected, rel=1e-6)


def _run(platform: Platform, path: Path, overrides: tuple[tuple[str, str, Any], ...] = ()) -> Any:
    return platform.preprocessing_runs.run(
        source(path), platform.pipelines.get(PIPELINE), overrides=overrides
    )


@pytest.mark.parametrize(
    ("kw", "error"),
    [
        ({"mpp": None}, (PreprocessingCapabilityError, MissingSpatialMetadataError)),
        ({"unit": "NONE"}, (PreprocessingCapabilityError, MissingSpatialMetadataError)),
        ({"mpp": (MPP, 4 * MPP)}, (UnsupportedResolutionError,)),
        ({"mpp": 0.05}, (UnsupportedResolutionError,)),  # no stored level near 0.5 µm/px
    ],
    ids=["absent", "unit-none", "anisotropic", "no-level-near-target"],
)
def test_target_spacing_planning_refuses_missing_or_unusable_spacing(
    platform: Platform, tmp_path: Path, kw: dict[str, Any], error: tuple[type, ...]
) -> None:
    path = write_tifffile_pyramid(tmp_path / "s.tif", img=tissue_content(), **kw)
    with pytest.raises(error):
        _run(platform, path)


def test_pixel_units_with_an_explicit_level_need_no_spacing(
    platform: Platform, tmp_path: Path
) -> None:
    """Without spacing, planning in pixels at an explicit level still works and records the
    spacing as unknown; no micrometre value is invented."""
    path = write_tifffile_pyramid(tmp_path / "s.tif", img=tissue_content(), mpp=None)
    out = _run(platform, path, (("plan", "level", 1), ("plan", "target_spacing_um", 0.0)))
    assert out.plan.resolved.effective_spacing_um is None
    assert out.payload.manifest.patches
    assert all(p.effective_spacing_um is None for p in out.payload.manifest.patches)


# --------------------------------------------------------------------------- A5 pipeline


STAIN_BLOCKS = {(1, 0), (2, 0), (1, 1)}  # (col, row) of 512-px level-0 blocks = 256-px at level 1


def tissue_content() -> Any:
    """Glass with three stained 512x512 level-0 blocks (one 256-px patch each at level 1), with
    a deterministic texture so pixel equality is meaningful."""
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    img[:] = GLASS
    for c, r in STAIN_BLOCKS:
        img[r * 512 : (r + 1) * 512, c * 512 : (c + 1) * 512] = STAIN
    texture = ((np.arange(WIDTH) // 2) % 5 - 2)[None, :, None]
    return np.clip(img.astype(int) + texture, 0, 255).astype(np.uint8)


@pytest.mark.parametrize(
    ("compression", "encode", "aperio", "tol"),
    [
        (DEFLATE, encode_deflate, False, 0),
        (JPEG, lambda t: encode_jpeg(t, colour="rgb"), True, TOLERANCE["aperio-jpeg"] + 2),
        (JPEG, encode_jpeg, False, TOLERANCE["generic-jpeg-ycbcr"] + 2),
    ],
    ids=["generic-deflate", "aperio-jpeg", "generic-jpeg-ycbcr"],
)
def test_tissue_detection_patch_planning_and_extraction(
    platform: Platform, tmp_path: Path, compression: int, encode: Any, aperio: bool, tol: int
) -> None:
    """A5: the preprocessing pipeline (target 0.5 µm/px) selects level 1 of a 0.25 µm/px
    pyramid, finds exactly the stained blocks, and extracts their pixels."""
    img = tissue_content()
    photometric = 6 if compression == JPEG and not aperio else RGB
    path = write_tiled(
        tmp_path / "t.tif",
        pyramid_levels(
            img, compression=compression, photometric=photometric, encode=encode, aperio=aperio
        ),
    )
    out = _run(platform, path)
    assert out.plan.resolved.level == 1 and out.plan.resolved.downsample == 2.0
    assert out.plan.resolved.effective_spacing_um == pytest.approx((0.5, 0.5))
    patches = out.payload.manifest.patches
    found = {(int(p.level0.x) // 512, int(p.level0.y) // 512) for p in patches}
    assert found == STAIN_BLOCKS and len(patches) == len(STAIN_BLOCKS)
    lv1 = level(img, 1)
    for record, (_, region) in zip(patches, out.payload.artifacts, strict=True):
        r = record.level_rect
        assert (r.width, r.height) == (256, 256)
        got = np.asarray(region.pixels)[..., :3].astype(int)
        want = lv1[r.y : r.y + r.height, r.x : r.x + r.width].astype(int)
        assert int(np.abs(got - want).max()) <= tol


# --------------------------------------------------------------------------- A6 refusals


def _subifds(p: Path) -> Path:
    return write_tifffile_pyramid(p, subifds=True)


def _ome(p: Path) -> Path:
    import tifffile

    tifffile.imwrite(p, pattern(512, 512), tile=(256, 256), photometric="rgb", ome=True)
    return p


def _strips(p: Path) -> Path:
    import tifffile

    tifffile.imwrite(p, pattern(512, 512), photometric="rgb", metadata=None)
    return p


def _single(compression: int, photometric: int, encode: Any, aperio: bool = False) -> Any:
    def write(p: Path) -> Path:
        img = pattern(512, 512)
        desc = aperio_description(512, 512) if aperio else None
        return write_tiled(p, [Level(img, compression, photometric, encode, description=desc)])

    return write


REFUSED: dict[str, tuple[Any, str | None, str]] = {
    # name: (writer, format code the content is refused as, or None if no reader claims it)
    "subifd-pyramid": (_subifds, "generic-tiff", "SubIFDs"),
    "ome-tiff": (_ome, "generic-tiff", "OME-TIFF"),
    "unmarked-levels": (
        lambda p: write_tifffile_pyramid(p, mark_reduced=False),
        "generic-tiff",
        "reduced-resolution",
    ),
    "uint16": (lambda p: write_tifffile_pyramid(p, dtype=np.uint16), "generic-tiff", "16"),
    "rgba": (lambda p: write_tifffile_pyramid(p, channels=4), "generic-tiff", "4 samples"),
    "lzw": (_single(LZW, RGB, lambda t: b"\0" * 64), "generic-tiff", "LZW/RGB is not tested"),
    "jpeg2000-in-generic-tiff": (
        _single(APERIO_J2K_RGB, RGB, lambda t: b"\0" * 64),
        "generic-tiff",
        "Aperio JPEG 2000 RGB/RGB is not tested",
    ),
    "aperio-deflate": (
        _single(DEFLATE, RGB, encode_deflate, aperio=True),
        "aperio-svs",
        "Adobe deflate/RGB is not tested (tested for aperio",
    ),
    "jpeg-colour-contradiction": (
        _single(JPEG, RGB, encode_jpeg),  # JFIF (YCbCr) tiles, Photometric RGB
        "generic-tiff",
        "declare YCbCr but Photometric is RGB",
    ),
    "strip-tiff": (_strips, None, "no reader recognises"),
    "not-an-image": (lambda p: p.write_bytes(b"II*\0garbage") and p, None, "no reader"),
}


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_untested_variants_are_refused_explicitly(
    platform: Platform, tmp_path: Path, name: str
) -> None:
    """A6: a refused variant is named at detection, at backend resolution and at open, before
    OpenSlide decodes a pixel; content no reader claims stays unrecognised."""
    writer, code, match = REFUSED[name]
    path = writer(tmp_path / f"{name}.tif")
    probe = OpenSlideBackend().probe(path)
    assert not probe.recognised and probe.format_code == code, probe
    expected = re.escape(match) if code is None else "refused variant"
    with pytest.raises(UnsupportedImageFormatError, match=expected):
        platform.imaging.backends.resolve(source(path))
    if code is not None:
        assert match in probe.detail
        with pytest.raises(UnsupportedReadOperationError, match=re.escape(match)):
            OpenSlideBackend().open(source(path))


def test_dataset_validation_detects_checks_and_names_refused_variants(tmp_path: Path) -> None:
    """`validate --check-files` path (DatasetService): a generic TIFF is detected from content
    and its pinned SHA-256 verified; changed bytes are a mismatch; a refused variant is named."""
    root = tmp_path / "wsi"
    root.mkdir()
    write_variant(root / "ok.tif", "generic-jpeg-ycbcr")
    _subifds(root / "bad.tif")

    def rows(ids: tuple[str, ...]) -> list[dict[str, str]]:
        return [
            {"slide_id": sid, "patient_id": f"P{i}", "root": "wsi", "path": f"{sid}.tif",
             "format": "generic-tiff", "sha256": sha256_file(root / f"{sid}.tif")[0],
             "label.outcome": "A"}
            for i, sid in enumerate(ids)
        ]  # fmt: skip

    service = DatasetService(FORMAT_SUPPORT, build_image_backends(), lambda p: sha256_file(p)[0])
    good = load_dataset(write_dataset(tmp_path / "good", rows(("ok",))))
    (check,) = service.check_files(good, {"wsi": root}, verify_checksums=True)
    assert (check.detected_format, check.checksum, check.problems) == (
        "generic-tiff",
        "verified",
        (),
    )
    assert check.variant is not None
    assert "JPEG/YCbCr, 3-level: real-fixture validated" in check.variant
    both = load_dataset(write_dataset(tmp_path / "both", rows(("ok", "bad"))))
    with (root / "ok.tif").open("ab") as f:
        f.write(b"\0")
    with pytest.raises(DatasetFormatError) as err:
        service.check_files(both, {"wsi": root}, verify_checksums=True)
    text = str(err.value)
    assert "ok: SHA-256 differs from the manifest" in text
    assert "bad: the content is in a refused variant" in text and "SubIFDs" in text


def _mixed_colour_tiles(path: Path, bad_level: int, bad_tile: int) -> Path:
    """Generic TIFF JPEG/YCbCr whose tile `bad_tile` of level `bad_level` declares RGB (Adobe
    transform 0); tile 0 of every level is consistent, so the open-time check passes."""
    calls: dict[int, int] = {}

    def encoder(k: int) -> Any:
        def encode(tile: Any) -> bytes:
            i = calls[k] = calls.get(k, -1) + 1
            return encode_jpeg(tile, colour="rgb" if (k, i) == (bad_level, bad_tile) else "ycbcr")

        return encode

    levels = pyramid_levels(pattern(), compression=JPEG, photometric=6, encode=encode_jpeg)
    levels = [Level(lv.pixels, lv.compression, lv.photometric, encoder(k), lv.reduced,
                    lv.description, lv.mpp) for k, lv in enumerate(levels)]  # fmt: skip
    return write_tiled(path, levels)


@pytest.mark.parametrize(("bad_level", "bad_tile"), [(0, 7), (1, 2)])
def test_a_later_tile_contradicting_photometric_is_refused_before_decoding(
    platform: Platform, tmp_path: Path, bad_level: int, bad_tile: int
) -> None:
    """F-6: detection and open accept the file (tile 0 is consistent); a region read never
    returns pixels from a tile whose JPEG stream contradicts Photometric (without the per-tile
    check OpenSlide returned them with max error 200): the read is refused, while regions of
    consistent tiles keep their correct pixels, and the preprocessing pipeline is refused."""
    path = _mixed_colour_tiles(tmp_path / "mixed.tif", bad_level, bad_tile)
    assert OpenSlideBackend().probe(path).recognised
    img = level(pattern(), bad_level)
    across = -(-img.shape[1] // 256)
    bx, by = (bad_tile % across) * 256, (bad_tile // across) * 256
    with platform.imaging.open(source(path)) as image:
        ok = image.read_region(RegionReadRequest(bad_level, 0, 0, 200, 200))
        want = img[:200, :200].astype(int)
        assert int(np.abs(np.asarray(ok.pixels)[..., :3].astype(int) - want).max()) <= 3
        for x, y, w, h in ((bx, by, 64, 64), (max(bx - 32, 0), by + 10, 64, 64)):
            with pytest.raises(UnsupportedReadOperationError, match=f"tile {bad_tile}"):
                image.read_region(RegionReadRequest(bad_level, x, y, w, h))
    with pytest.raises(UnsupportedReadOperationError, match="declares RGB"):
        _run(platform, path, (("plan", "target_spacing_um", 0.25 * 2**bad_level),))


@pytest.mark.parametrize(("bad_level", "bad_tile"), [(0, 7), (1, 2)])
def test_an_aperio_tile_contradicting_photometric_is_refused_before_decoding(
    platform: Platform, tmp_path: Path, bad_level: int, bad_tile: int
) -> None:
    """C-F4 (TASK-010-004): Aperio JPEG levels (Photometric RGB) get the F-6 per-tile check.
    Measured before the change: a tile declaring YCbCr (JFIF) decoded silently with max error
    139 (evidence/010-004/cf4-aperio-jpeg-colour.txt). Real Aperio tiles declare nothing (all
    24,943 tiles of F-SVS-01/02) and stay accepted; consistent tiles keep their pixels."""
    calls: dict[int, int] = {}

    def encoder(k: int) -> Any:
        def encode(tile: Any) -> bytes:
            i = calls[k] = calls.get(k, -1) + 1
            bad = (k, i) == (bad_level, bad_tile)
            return encode_jpeg(tile, colour="ycbcr" if bad else "rgb")

        return encode

    levels = pyramid_levels(pattern(), compression=JPEG, photometric=RGB, encode=encode_jpeg,
                            aperio=True)  # fmt: skip
    levels = [Level(lv.pixels, lv.compression, lv.photometric, encoder(k), lv.reduced,
                    lv.description, lv.mpp) for k, lv in enumerate(levels)]  # fmt: skip
    path = write_tiled(tmp_path / "mixed.svs", levels)
    probe = OpenSlideBackend().probe(path)
    assert probe.recognised and probe.format_code == "aperio-svs"
    img = level(pattern(), bad_level)
    across = -(-img.shape[1] // 256)
    bx, by = (bad_tile % across) * 256, (bad_tile // across) * 256
    with platform.imaging.open(source(path)) as image:
        ok = image.read_region(RegionReadRequest(bad_level, 0, 0, 200, 200))
        want = img[:200, :200].astype(int)
        assert int(np.abs(np.asarray(ok.pixels)[..., :3].astype(int) - want).max()) <= 3
        with pytest.raises(UnsupportedReadOperationError, match=f"aperio .* tile {bad_tile}"):
            image.read_region(RegionReadRequest(bad_level, bx, by, 64, 64))
    with pytest.raises(UnsupportedReadOperationError, match="declares YCbCr"):
        _run(platform, path, (("plan", "target_spacing_um", 0.25 * 2**bad_level),))


# --------------------------------------------------------------------------- A10 status


def test_format_statuses_match_the_evidence() -> None:
    """A10 / F-2 / F-7: generic TIFF stays UNVERIFIED (extractable) until a real fixture with
    valid spatial metadata passes; Aperio SVS is SUPPORTED with its real-fixture variants named;
    TIFF-based formats this unit did not test stay UNSUPPORTED."""
    generic = format_status("generic-tiff")
    assert generic.support is FormatSupport.UNVERIFIED and generic.support in EXTRACTABLE
    assert "except physical spacing" in generic.note and "synthetic only" in generic.note
    svs = format_status("aperio-svs")
    assert svs.support is FormatSupport.SUPPORTED
    assert all(f"F-SVS-0{i}" in svs.note for i in range(1, 5)) and "refused" in svs.note
    for code in ("ome-tiff", "philips-tiff", "ventana-bif", "hamamatsu-ndpi", "leica-scn"):
        assert format_status(code).support is FormatSupport.UNSUPPORTED
    assert OpenSlideBackend().capabilities.formats == frozenset({"aperio-svs", "generic-tiff"})


# --------------------------------------------------------------------------- A7 / A8 real


REAL = {
    "multi-level-svs": (
        SVS_MULTILEVEL_FIXTURE_ENV,
        SVS_MULTILEVEL_FIXTURE_SIZE,
        SVS_MULTILEVEL_FIXTURE_SHA256,
        {"JPEG/RGB"},
    ),
    "jpeg2000-svs": (
        SVS_JP2K_FIXTURE_ENV,
        SVS_JP2K_FIXTURE_SIZE,
        SVS_JP2K_FIXTURE_SHA256,
        {"Aperio JPEG 2000 RGB/RGB"},
    ),
}


@pytest.fixture(params=sorted(REAL))
def real(request: pytest.FixtureRequest) -> Iterator[tuple[str, Path, set[str]]]:
    env, size, sha, encodings = REAL[request.param]
    if not os.environ.get(env):
        pytest.skip(f"BLOCKED BY FIXTURE: {request.param}: set {env} (no authorized local file)")
    yield request.param, fixture_path(env, size, sha), encodings


def test_real_svs_fixture_conformance(platform: Platform, real: tuple[str, Path, set[str]]) -> None:
    """A7/A8 (opt-in, real): the structure is accepted with the expected encoding, the
    pyramid has several levels whose geometry equals OpenSlide's, spacing is reported, and
    regions at every level are byte-identical to OpenSlide's own read."""
    import openslide

    _, path, encodings = real
    levels = check_structure(path, "aperio")
    assert {d.encoding for d in levels} == encodings and len(levels) > 1
    raw = openslide.OpenSlide(str(path))
    try:
        with platform.imaging.open(source(path)) as image:
            d = image.describe()
            assert d.asset.image_format.code == "aperio-svs"
            g = d.geometry
            assert [(lv.width, lv.height) for lv in g.levels] == list(raw.level_dimensions)
            assert g.pixel_spacing is not None
            for lv in g.levels:
                w, h = min(256, lv.width), min(256, lv.height)
                x, y = (lv.width - w) // 2, (lv.height - h) // 2
                region = image.read_region(RegionReadRequest(lv.index, x, y, w, h))
                native = raw.level_downsamples[lv.index]  # OpenSlide's own mapping
                location = (round(x * native), round(y * native))
                expected = np.asarray(raw.read_region(location, lv.index, (w, h)))
                assert np.array_equal(np.asarray(region.pixels), expected)
    finally:
        raw.close()
