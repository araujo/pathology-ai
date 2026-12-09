"""C-F1 (TASK-010-004 §2): spatial consistency of OpenSlide pyramid levels.

The domain has one downsample per level and maps level coordinates to level 0 as `x * ds`. The
adapter reports the smaller axis ratio (Unit 010-003-B, R-1) and locates OpenSlide reads with
OpenSlide's own downsample, so returned pixels are those at the requested level coordinates.
Two effects separate:

* Coordinate mapping: when a level's true scale differs from `ds` (pyramids whose levels were
  floored or ceiled), the level-0 position of level pixel `x` is off by `x * (true - ds)`. It
  grows with the position and is largest at the far edge, where it stays below one level pixel
  (the level's size cannot fix its scale more precisely).
* Decoder: at a non-integer OpenSlide downsample, pixels are translated by a bilinear sub-pixel
  offset of at most 0.5 level-0 pixel (R-2, recorded as `DECODE_SUBPIXEL`), independent of the
  position.

Synthetic pyramids (always run) encode each level-0 pixel's position in its colour, so the true
level-0 origin of every returned pixel is decoded exactly and compared with the provenance and
with the analytic mapping error. Real fixtures (opt-in) are registered against level 0.
Evidence: `.claude/reports/evidence/010-004/cf1-spatial-consistency.txt`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("openslide", reason="optional extra pathology-ai[openslide]")

from bootstrap import Platform, build_platform  # noqa: E402
from domain.reading import RegionReadRequest  # noqa: E402
from infrastructure.runtime import FixedClock  # noqa: E402
from plugins.imaging.openslide.reader import DECODE_SUBPIXEL  # noqa: E402
from tests.conftest import REPO_ROOT  # noqa: E402
from tests.imaging_support import (  # noqa: E402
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
from tests.preprocessing_support import GLASS, PIPELINE, STAIN  # noqa: E402
from tests.tiff_support import DEFLATE, RGB, Level, encode_deflate, write_tiled  # noqa: E402

pytestmark = pytest.mark.filterwarnings("error")

W0, H0 = 3001, 2051  # odd level-0 sizes: every reduced level has a non-integer size ratio
LEVELS = 4
MPP = 0.25
# Measurement resolution of a decoded position (level-0 px): the documented sub-pixel decoder
# translation (<= 0.5, R-2) plus the 8-bit fixed-point bilinear blend, which mostly truncates
# (measured against the exact bilinear position: -0.92 ... +0.5 colour units = level-0 px;
# evidence cf1). Not a fitted tolerance: one colour unit of quantization plus R-2.
DECODE_RESOLUTION = 1.5


@pytest.fixture(scope="module")
def platform() -> Platform:
    return build_platform(REPO_ROOT, clock=FixedClock())


def positional(width: int, height: int) -> Any:
    """R = x mod 256, G = y mod 256, B = (x // 256) << 4 | y // 256: each pixel's position."""
    x = np.arange(width)[None, :]
    y = np.arange(height)[:, None]
    img = np.zeros((height, width, 3), np.uint8)
    img[..., 0] = x & 255
    img[..., 1] = y & 255
    img[..., 2] = ((x >> 8) << 4) | (y >> 8)
    return img


def decode(pixels: Any) -> tuple[Any, Any]:
    a = np.asarray(pixels)[..., :3].astype(int)
    return (a[..., 2] >> 4) * 256 + a[..., 0], (a[..., 2] & 15) * 256 + a[..., 1]


def decimated_pyramid(path: Path, img: Any, convention: str) -> Path:
    """Level k is level 0 decimated by 2**k, so level pixel i lies exactly at level-0 i * 2**k.
    `ceil`: every 2**k-th pixel (sizes ceil(n / 2**k)); `floor`: the partial last pixel dropped."""
    levels = []
    for k in range(LEVELS):
        a = img[:: 2**k, :: 2**k]
        if convention == "floor":
            a = a[: img.shape[0] // 2**k, : img.shape[1] // 2**k]
        levels.append(
            Level(np.ascontiguousarray(a), DEFLATE, RGB, encode_deflate, k > 0, None, MPP * 2**k)
        )
    return write_tiled(path, levels)


@pytest.mark.parametrize("convention", ["ceil", "floor"])
def test_level_pixels_lie_where_the_domain_maps_them(
    platform: Platform, tmp_path: Path, convention: str
) -> None:
    path = decimated_pyramid(tmp_path / f"{convention}.tif", positional(W0, H0), convention)
    side = 32
    with platform.imaging.open(source(path)) as image:
        g = image.describe().geometry
        for lv in g.levels[1:]:
            true = 2.0**lv.index
            ds = lv.downsample
            assert not ds.is_integer()  # the case R-1 corrected
            assert ds == min(g.width / lv.width, g.height / lv.height)
            # every in-level coordinate maps inside level 0; the far-edge mapping error
            # (true - ds) * size is below one level pixel on both axes
            for size, extent in ((lv.width, g.width), (lv.height, g.height)):
                assert 0 <= extent - size * ds < ds
                assert abs(size * (true - ds)) < ds
            positions = {
                "origin": (0, 0),
                "centre": (lv.width // 2, lv.height // 2),
                "far edge": (lv.width - side, lv.height - side),
            }
            for where, (x, y) in positions.items():
                r = image.read_region(RegionReadRequest(lv.index, x, y, side, side))
                assert (r.provenance.level0.x, r.provenance.level0.y) == (x * ds, y * ds)
                assert DECODE_SUBPIXEL in r.provenance.decoder_transformations
                tx, ty = decode(r.pixels)
                u = np.arange(side)
                # true level-0 origin of each returned pixel minus the domain's claim
                mx = float(np.median(tx - (x + u[None, :]) * ds))
                my = float(np.median(ty - (y + u[:, None]) * ds))
                analytic = (x * (true - ds), y * (true - ds))
                assert abs(mx - analytic[0]) <= DECODE_RESOLUTION, (lv.index, where, mx)
                assert abs(my - analytic[1]) <= DECODE_RESOLUTION, (lv.index, where, my)
                assert abs(analytic[0]) < ds and abs(analytic[1]) < ds


def test_mask_plan_extraction_and_stored_coordinates_agree(
    platform: Platform, tmp_path: Path
) -> None:
    """Tissue mask, plan, read requests, provenance and the manifest records that embedding
    stores copy (`domain/embedding.py` PatchRecord.level0) use one mapping, at a non-integer
    level whose last cell is stretched; patch pixels are those of the planned level rectangle."""
    img = np.empty((H0, W0, 3), np.uint8)
    img[:] = GLASS
    stained = ((512, 0), (1024, 512), (2048, 1536))  # level-0 corners of 512-px stained blocks
    for bx, by in stained:
        img[by : by + 512, bx : bx + 512] = STAIN
    path = decimated_pyramid(tmp_path / "t.tif", img, "floor")
    out = platform.preprocessing_runs.run(source(path), platform.pipelines.get(PIPELINE))
    with platform.imaging.open(source(path)) as image:
        g = image.describe().geometry
        plan = out.plan
        ds = g.levels[plan.resolved.level].downsample
        assert plan.resolved.level == 1 and plan.resolved.downsample == ds and ds != 2.0
        grid = out.mask.grid
        assert grid.cell_x == g.levels[grid.source_level].downsample * grid.block_factor
        adj = grid.edge_adjustment
        assert 0 <= adj[0] < grid.cell_x and 0 <= adj[1] < grid.cell_y
        patches = out.payload.manifest.patches
        assert len(patches) == len(stained)
        artifacts: Any = out.payload.artifacts
        for record, (_, region) in zip(patches, artifacts, strict=True):
            lr, l0 = record.level_rect, record.level0
            assert (l0.x, l0.y, l0.width, l0.height) == (
                lr.x * ds,
                lr.y * ds,
                lr.width * ds,
                lr.height * ds,
            )
            assert region.provenance.level0 == l0
            assert l0.x + l0.width <= g.width and l0.y + l0.height <= g.height
            # the true level-0 footprint (2 * level coords) is one stained block
            assert (lr.x * 2, lr.y * 2) in stained
            rect = (int(lr.x), int(lr.y), int(lr.width), int(lr.height))
            again = image.read_region(RegionReadRequest(1, *rect))
            assert np.array_equal(np.asarray(region.pixels), np.asarray(again.pixels))


# --------------------------------------------------------------------------- real fixtures

REAL = {
    "f-svs-02": (SVS_MULTILEVEL_FIXTURE_ENV, SVS_MULTILEVEL_FIXTURE_SIZE,
                 SVS_MULTILEVEL_FIXTURE_SHA256),
    "f-svs-03": (SVS_JP2K_FIXTURE_ENV, SVS_JP2K_FIXTURE_SIZE, SVS_JP2K_FIXTURE_SHA256),
    "f-svs-04": (SVS_JP2K_YCBCR_FIXTURE_ENV, SVS_JP2K_YCBCR_FIXTURE_SIZE,
                 SVS_JP2K_YCBCR_FIXTURE_SHA256),
    "f-tiff-01": (TIFF_FIXTURE_ENV, TIFF_FIXTURE_SIZE, TIFF_FIXTURE_SHA256),
}  # fmt: skip


def _rgb(region: Any) -> Any:
    return np.asarray(region.pixels)[..., :3].astype(np.float64)


def _register(image: Any, g: Any, level: int, x: int, y: int, side: int) -> tuple[int, int]:
    """Level-0 offset (dx, dy) from the domain claim `x * ds` at which a box average of level-0
    pixels best explains the level patch (mean absolute error), searched within one level
    pixel plus two."""
    ds = g.levels[level].downsample
    win = round(ds)
    margin = int(np.ceil(ds)) + 2
    patch = _rgb(image.read_region(RegionReadRequest(level, x, y, side, side)))
    x0, y0 = x * ds, y * ds
    cx, cy = max(int(x0) - margin, 0), max(int(y0) - margin, 0)
    span = int(np.ceil(side * ds)) + win + 2 * margin
    cw, ch = min(span, g.width - cx), min(span, g.height - cy)
    big = _rgb(image.read_region(RegionReadRequest(0, cx, cy, cw, ch)))
    ii = np.zeros((ch + 1, cw + 1, 3))
    ii[1:, 1:] = big.cumsum(0).cumsum(1)
    box = (ii[win:, win:] - ii[:-win, win:] - ii[win:, :-win] + ii[:-win, :-win]) / win**2
    u = np.arange(side)
    best = (np.inf, 0, 0)
    for dy in range(-margin, margin + 1):
        rows = np.round(y0 + dy + u * ds).astype(int) - cy
        if rows.min() < 0 or rows.max() >= box.shape[0]:
            continue
        for dx in range(-margin, margin + 1):
            cols = np.round(x0 + dx + u * ds).astype(int) - cx
            if cols.min() < 0 or cols.max() >= box.shape[1]:
                continue
            err = float(np.abs(box[rows][:, cols] - patch).mean())
            if err < best[0]:
                best = (err, dx, dy)
    return best[1], best[2]


@pytest.mark.parametrize("name", sorted(REAL))
def test_real_level_pixels_register_within_one_level_pixel(platform: Platform, name: str) -> None:
    """At tissue nearest the origin, the centre and the far corner of every reduced level, the
    level patch registers against level 0 within one level pixel of the domain mapping (the
    bound of the single-downsample representation); measured values: evidence cf1."""
    env, size, sha = REAL[name]
    if not os.environ.get(env):
        pytest.skip(f"BLOCKED BY FIXTURE: {name}: set {env}")
    path = fixture_path(env, size, sha)
    with platform.imaging.open(source(path)) as image:
        g = image.describe().geometry
        coarse = g.levels[-1]
        a = _rgb(image.read_region(RegionReadRequest(coarse.index, 0, 0, coarse.width,
                                                     coarse.height)))  # fmt: skip
        ys, xs = np.nonzero(a.max(-1) - a.min(-1) > 25)  # saturated = tissue
        assert len(xs)
        targets = ((0, 0), (coarse.width / 2, coarse.height / 2), (coarse.width, coarse.height))
        picks = []
        for tx, ty in targets:
            i = int(np.argmin((xs - tx) ** 2 + (ys - ty) ** 2))
            picks.append((xs[i] / coarse.width, ys[i] / coarse.height))
        for lv in g.levels[1:]:
            ds = lv.downsample
            side = max(8, min(48, int((4096 - 3 * np.ceil(ds) - 8) // ds)))
            for fx, fy in picks:
                x = int(min(max(fx * lv.width - side / 2, 0), lv.width - side))
                y = int(min(max(fy * lv.height - side / 2, 0), lv.height - side))
                dx, dy = _register(image, g, lv.index, x, y, side)
                assert abs(dx) < ds and abs(dy) < ds, (name, lv.index, x, y, dx, dy)
