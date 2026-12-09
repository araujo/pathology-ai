"""SPEC-010 Unit 010-003 (TASK-010-003-B): REAL-fixture conformance of each OpenSlide variant.

Opt-in authorized fixtures (OpenSlide test data, size and SHA-256 pinned to the publisher's
`index.json`; `003-imaging-fixture-inventory.md`): F-SVS-01 single-level JPEG, F-SVS-02 multi-level
JPEG (CMU-1.svs), F-SVS-03 JPEG 2000 33005, F-SVS-04 JPEG 2000 33003, F-TIFF-01 generic pyramidal
TIFF JPEG/YCbCr. A missing variable skips as BLOCKED BY FIXTURE (never a pass).

Independent evidence, not OpenSlide's word for its own output:
- structure from the adapter's TIFF reader cross-checked with tifffile;
- spacing against the Aperio ImageDescription `MPP` (parsed here) or the TIFF resolution tags;
- pixels against tiles decoded by Pillow straight from the file bytes (`reference_tile`): equal at
  level 0 and at integer-downsample levels; at non-integer levels equal to the documented
  sub-pixel bilinear translation of those tiles.
The preprocessing chain (tissue, planning, extraction) on each fixture is in the reader
conformance suite (`tests/contract/test_reader_conformance.py`, subjects f-svs-*, f-tiff-01).
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("openslide", reason="optional extra pathology-ai[openslide]")
pytest.importorskip("tifffile", reason="development dependency (D-5)")

from bootstrap import Platform, build_platform  # noqa: E402
from domain.errors import RegionOutOfBoundsError  # noqa: E402
from domain.image import ChannelOrder  # noqa: E402
from domain.reading import RegionReadRequest  # noqa: E402
from infrastructure.runtime import FixedClock  # noqa: E402
from plugins.imaging.openslide import OpenSlideBackend  # noqa: E402
from plugins.imaging.openslide.reader import DECODE_SUBPIXEL, check_structure  # noqa: E402
from plugins.imaging.openslide.tiff_structure import read_directories  # noqa: E402
from tests.conftest import REPO_ROOT  # noqa: E402
from tests.imaging_support import (  # noqa: E402
    SVS_FIXTURE_ENV,
    SVS_FIXTURE_SHA256,
    SVS_FIXTURE_SIZE,
    SVS_JP2K_FIXTURE_ENV,
    SVS_JP2K_FIXTURE_SHA256,
    SVS_JP2K_FIXTURE_SIZE,
    SVS_JP2K_YCBCR_FIXTURE_ENV,
    SVS_JP2K_YCBCR_FIXTURE_SHA256,
    SVS_JP2K_YCBCR_FIXTURE_SIZE,
    SVS_MULTILEVEL_FIXTURE_ENV,
    SVS_MULTILEVEL_FIXTURE_SHA256,
    SVS_MULTILEVEL_FIXTURE_SIZE,
    TIFF_FIXTURE_ENV,
    TIFF_FIXTURE_SHA256,
    TIFF_FIXTURE_SIZE,
    fixture_path,
    source,
)
from tests.tiff_support import bilinear_shift, reference_tile  # noqa: E402

pytestmark = pytest.mark.filterwarnings("error")


@dataclass(frozen=True)
class Real:
    env: str
    size: int
    sha256: str
    vendor: str
    code: str
    encoding: str
    levels: int
    exact_tolerance: int  # level 0 / integer levels vs Pillow (33003: YCbCr->RGB rounding)


REAL = {
    "f-svs-01": Real(SVS_FIXTURE_ENV, SVS_FIXTURE_SIZE, SVS_FIXTURE_SHA256, "aperio",
                     "aperio-svs", "JPEG/RGB", 1, 0),
    "f-svs-02": Real(SVS_MULTILEVEL_FIXTURE_ENV, SVS_MULTILEVEL_FIXTURE_SIZE,
                     SVS_MULTILEVEL_FIXTURE_SHA256, "aperio", "aperio-svs", "JPEG/RGB", 3, 0),
    "f-svs-03": Real(SVS_JP2K_FIXTURE_ENV, SVS_JP2K_FIXTURE_SIZE, SVS_JP2K_FIXTURE_SHA256,
                     "aperio", "aperio-svs", "Aperio JPEG 2000 RGB/RGB", 3, 0),
    "f-svs-04": Real(SVS_JP2K_YCBCR_FIXTURE_ENV, SVS_JP2K_YCBCR_FIXTURE_SIZE,
                     SVS_JP2K_YCBCR_FIXTURE_SHA256, "aperio", "aperio-svs",
                     "Aperio JPEG 2000 YCbCr/RGB", 3, 1),
    "f-tiff-01": Real(TIFF_FIXTURE_ENV, TIFF_FIXTURE_SIZE, TIFF_FIXTURE_SHA256, "generic-tiff",
                      "generic-tiff", "JPEG/YCbCr", 9, 0),
}  # fmt: skip
SUBPIXEL_MAX, SUBPIXEL_MEAN = 3.0, 0.6  # measured: max 2.3, mean 0.53 (evidence/010-003)


@pytest.fixture(scope="module")
def platform() -> Platform:
    return build_platform(REPO_ROOT, clock=FixedClock())


@pytest.fixture(params=sorted(REAL))
def real(request: pytest.FixtureRequest) -> Iterator[tuple[str, Path, Real]]:
    spec = REAL[request.param]
    if not os.environ.get(spec.env):
        pytest.skip(f"BLOCKED BY FIXTURE: {request.param}: set {spec.env}")
    yield request.param, fixture_path(spec.env, spec.size, spec.sha256), spec


def test_detection_structure_and_pyramid(
    platform: Platform, real: tuple[str, Path, Real], tmp_path: Path
) -> None:
    """1-4: content detection (renamed file), structure accepted with the expected encoding,
    level count and sizes equal tifffile's tiled pages, downsamples = smaller axis ratio
    (never beyond level 0, never more than OpenSlide's mean ratio)."""
    import openslide
    import tifffile

    name, path, spec = real
    renamed = tmp_path / "slide.bin"
    renamed.symlink_to(path)
    probe = OpenSlideBackend().probe(renamed)
    assert probe.recognised and probe.format_code == spec.code, probe
    levels = check_structure(path, spec.vendor)
    assert {d.encoding for d in levels} == {spec.encoding} and len(levels) == spec.levels
    with tifffile.TiffFile(path) as tif:
        tiled = [p for p in tif.pages if isinstance(p, tifffile.TiffPage) and p.is_tiled]
        pages = [(p.imagewidth, p.imagelength) for p in tiled]
    assert [(d.width, d.height) for d in levels] == pages
    raw = openslide.OpenSlide(str(path))
    try:
        with platform.imaging.open(source(renamed)) as image:
            g = image.describe().geometry
        assert [(lv.width, lv.height) for lv in g.levels] == pages == list(raw.level_dimensions)
        for lv, native in zip(g.levels, raw.level_downsamples, strict=True):
            if lv.index:
                assert lv.downsample == min(g.width / lv.width, g.height / lv.height)
                assert lv.downsample <= native
            assert lv.width * lv.downsample <= g.width and lv.height * lv.downsample <= g.height
    finally:
        raw.close()


def test_spatial_metadata_matches_the_file(
    platform: Platform, real: tuple[str, Path, Real]
) -> None:
    """5: Aperio spacing equals the MPP of the Aperio ImageDescription (parsed here); the generic
    TIFF's resolution tags (10 px/cm = 1000 µm/px for a 0.499 µm/px scan) are recognised as a
    placeholder: spacing unknown, value recorded, no default."""
    name, path, spec = real
    first = read_directories(path)[0]
    with platform.imaging.open(source(path)) as image:
        d = image.describe()
    spacing = d.geometry.pixel_spacing
    if spec.vendor == "aperio":
        match = re.search(r"\|MPP = ([0-9.]+)", first.description)
        assert match is not None and spacing is not None
        assert spacing.x_um == spacing.y_um == pytest.approx(float(match.group(1)), abs=1e-9)
    else:
        import tifffile

        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            assert isinstance(page, tifffile.TiffPage)
            tags = page.tags
            resolution = (tags["XResolution"].value, tags["ResolutionUnit"].value)
        assert resolution == ((10, 1), 3)
        assert spacing is None and "physical_spacing" in d.missing_metadata
        assert "1000 x 1000" in dict(d.acquisition)["tiff.resolution-ignored"]


def _mosaic(path: Path, d: object, r: int, c: int) -> np.ndarray:
    ta = d.tiles_across  # type: ignore[attr-defined]
    rows = [
        np.concatenate([reference_tile(path, d, (r + a) * ta + (c + b)) for b in (-1, 0, 1)], 1)
        for a in (-1, 0, 1)
    ]
    return np.concatenate(rows, 0)


def test_pixels_equal_an_independent_decoder(
    platform: Platform, real: tuple[str, Path, Real]
) -> None:
    """6-8: on the first three levels, tissue and background tiles (and a region straddling four
    tiles) read through the adapter equal Pillow's decode of the raw tiles: exactly (within the
    stated tolerance) where OpenSlide's downsample is an integer, and equal to the bilinear
    sub-pixel translation where it is not (recorded in the read provenance). Level-0 coordinates
    are the level coordinates times the reported downsample."""
    import openslide

    name, path, spec = real
    dirs = [d for d in read_directories(path) if d.tiled][:3]
    raw = openslide.OpenSlide(str(path))
    natives = raw.level_downsamples
    raw.close()
    with platform.imaging.open(source(path)) as image:
        g = image.describe().geometry
        for li, d in enumerate(dirs):
            tw, native = d.tile_width, natives[li]
            ta, td = d.tiles_across, d.tiles_down
            spots = [(td // 2, ta // 2), (td // 3, (2 * ta) // 3), (1, 1)] if td > 2 else [(0, 0)]
            textured = 0.0
            for r, c in spots:
                x, y = c * tw, r * tw
                if td <= 2:  # single small level: compare tile 0 directly
                    w, h = min(tw, d.width), min(tw, d.height)
                    got = image.read_region(RegionReadRequest(li, 0, 0, w, h))
                    ref = reference_tile(path, d, 0)[:h, :w].astype(float)
                else:
                    got = image.read_region(RegionReadRequest(li, x, y, tw, tw))
                    mos = _mosaic(path, d, r, c)
                    if native.is_integer():
                        ref = mos[tw : 2 * tw, tw : 2 * tw].astype(float)
                    else:
                        loc = (round(x * native), round(y * native))
                        ref = bilinear_shift(mos, tw, loc[0] / native - x, loc[1] / native - y)
                px = np.asarray(got.pixels)
                assert got.provenance.channel_order is ChannelOrder.RGBA and px.dtype == np.uint8
                e = np.abs(px[..., :3].astype(float) - ref)
                textured = max(textured, float(px[..., :3].std()))
                if native.is_integer():
                    assert e.max() <= spec.exact_tolerance, (name, li, r, c, e.max())
                else:
                    assert e.max() <= SUBPIXEL_MAX and e.mean() <= SUBPIXEL_MEAN, (name, li)
                    assert DECODE_SUBPIXEL in got.provenance.decoder_transformations
                r0 = got.provenance.level0
                ds = g.levels[li].downsample
                assert (r0.x, r0.y) == (
                    got.provenance.returned.x * ds,
                    got.provenance.returned.y * ds,
                )
            assert textured > 10, f"{name} level {li}: no textured (tissue) tile compared"
            if td > 2:  # a region straddling four tiles equals the 2x2 reference mosaic
                r, c = td // 2, ta // 2
                x, y = c * tw - tw // 2, r * tw - tw // 2
                straddle = image.read_region(RegionReadRequest(li, x, y, tw, tw))
                mos = _mosaic(path, d, r, c)
                if native.is_integer():
                    ref = mos[tw // 2 : tw // 2 + tw, tw // 2 : tw // 2 + tw].astype(float)
                    sp = np.asarray(straddle.pixels)[..., :3].astype(float)
                    assert np.abs(sp - ref).max() <= spec.exact_tolerance


def test_boundaries_and_source_integrity(platform: Platform, real: tuple[str, Path, Real]) -> None:
    """9, 13: every level's far corner is readable and one pixel beyond is refused before
    decoding; the opened asset carries the source fingerprint."""
    _, path, _ = real
    with platform.imaging.open(source(path)) as image:
        d = image.describe()
        assert d.asset.source_checksum is not None
        for lv in d.geometry.levels:
            w, h = min(32, lv.width), min(32, lv.height)
            edge = image.read_region(RegionReadRequest(lv.index, lv.width - w, lv.height - h, w, h))
            assert np.asarray(edge.pixels).shape == (h, w, 4)
            with pytest.raises(RegionOutOfBoundsError):
                image.read_region(RegionReadRequest(lv.index, lv.width - w + 1, 0, w, h))
