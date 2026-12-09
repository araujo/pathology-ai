"""SYNTHETIC pyramidal TIFF fixtures (SPEC-010 Unit 010-003); no patient data, nothing downloaded.

Two writers, both deterministic for given parameters:

* `write_tifffile_pyramid`: `tifffile` (development-only dependency, D-5) writes uncompressed or
  Adobe-deflate tiled pyramids, the variants it can encode without `imagecodecs`. Used for the
  generic pyramidal TIFF fixtures and their missing/invalid spatial metadata variants.
* `write_tiled`: a minimal classic-TIFF writer (standard library) for tiles that are encoded
  elsewhere: JPEG and JPEG 2000 tiles encoded by Pillow (installed with the `openslide` extra), the
  Aperio layout (ImageDescription `Aperio Image Library ...`), sparse tiles (byte count 0) and
  deliberately unsupported layouts for refusal tests. It writes only the tags OpenSlide and the
  adapter read.

Content (`pattern`): 128-px blocks whose colour encodes the block's (column, row), so any region's
expected pixels and position are known; JPEG fixtures are compared with a tolerance, lossless ones
exactly. Level k is level 0 decimated by 2**k (every 2**k-th pixel), so block colours are exact at
every level. Spacing is written as TIFF resolution (pixels per centimetre unless stated).
"""

from __future__ import annotations

import hashlib
import io
import struct
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

GENERATOR = "pathology-ai synthetic pyramidal TIFF v1"
BLOCK = 128
TILE = 256
WIDTH, HEIGHT = 1536, 1024  # level 0; 3 levels: 1536x1024, 768x512, 384x256
LEVELS = 3
MPP = 0.25  # µm per level-0 pixel; level 1 is 0.5 µm
APERIO_MAGIC = "Aperio Image Library v12.0.15"

# TIFF codes.
NONE, JPEG, DEFLATE, LZW = 1, 7, 8, 5
APERIO_J2K_YCBCR, APERIO_J2K_RGB = 33003, 33005
RGB, YCBCR = 2, 6


def block_colour(col: int, row: int) -> tuple[int, int, int]:
    """A distinct, JPEG-friendly colour per block (channels at least 16 apart)."""
    return (40 + 16 * (col % 12), 40 + 16 * (row % 12), 200 - 40 * ((col + row) % 4))


def pattern(width: int = WIDTH, height: int = HEIGHT) -> Any:
    """Level-0 RGB uint8 content: one colour per 128-px block, (col, row) -> `block_colour`."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    for r in range(0, height, BLOCK):
        for c in range(0, width, BLOCK):
            img[r : r + BLOCK, c : c + BLOCK] = block_colour(c // BLOCK, r // BLOCK)
    return img


def level(img: Any, k: int) -> Any:
    return img[:: 2**k, :: 2**k]


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- tifffile


def write_tifffile_pyramid(
    path: Path,
    img: Any | None = None,
    *,
    levels: int = LEVELS,
    compression: str | None = "zlib",
    mpp: float | tuple[float, float] | None = MPP,
    unit: str = "CENTIMETER",
    mark_reduced: bool = True,
    subifds: bool = False,
    description: str | None = None,
    dtype: Any = np.uint8,
    channels: int = 3,
) -> Path:
    """A tiled pyramid, one top-level directory per level (reduced levels marked
    NewSubfileType=1), or with `subifds` the levels in SubIFDs of the first directory."""
    import tifffile

    img = pattern() if img is None else img
    if channels == 4:
        img = np.concatenate([img, np.full(img.shape[:2] + (1,), 255, np.uint8)], -1)
    img = img.astype(dtype) * (257 if dtype == np.uint16 else 1)
    pyramid = [level(img, k) for k in range(levels)]
    mx, my = (mpp, mpp) if isinstance(mpp, float) else (mpp or (None, None))
    per_unit = 1e4 if unit == "CENTIMETER" else 25400.0 if unit == "INCH" else 1.0

    def res(k: int) -> dict[str, Any]:
        if mx is None or my is None:
            return {}
        return {
            "resolution": (per_unit / (mx * 2**k), per_unit / (my * 2**k)),
            "resolutionunit": unit,
        }

    with tifffile.TiffWriter(path) as tif:
        photometric = "rgb"
        tif.write(
            pyramid[0],
            tile=(TILE, TILE),
            compression=compression,
            photometric=photometric,
            description=description,
            subifds=levels - 1 if subifds else None,
            metadata=None,
            **res(0),
        )
        for k, a in enumerate(pyramid[1:], start=1):
            tif.write(
                a,
                tile=(TILE, TILE),
                compression=compression,
                photometric=photometric,
                subfiletype=1 if mark_reduced else 0,
                metadata=None,
                **res(k),
            )
    return path


# --------------------------------------------------------------------------- pre-encoded tiles


def encode_none(tile: Any) -> bytes:
    return bytes(np.ascontiguousarray(tile).tobytes())


def encode_deflate(tile: Any) -> bytes:
    return zlib.compress(np.ascontiguousarray(tile).tobytes(), 6)


def encode_jpeg(tile: Any, *, colour: str = "ycbcr") -> bytes:
    """`ycbcr`: JFIF (YCbCr); `rgb`: Adobe APP14 transform 0 (RGB, as Aperio writes it)."""
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(tile).save(
        out, "JPEG", quality=95, subsampling=0, keep_rgb=colour == "rgb", optimize=False
    )
    return out.getvalue()


def encode_j2k(tile: Any, *, ycbcr: bool = False) -> bytes:
    """A raw JPEG 2000 codestream (reversible 5/3, no MCT); `ycbcr` stores YCbCr samples
    (Aperio compression 33003), otherwise RGB samples (33005)."""
    from PIL import Image

    image = Image.fromarray(tile)
    if ycbcr:
        image = image.convert("YCbCr")
    out = io.BytesIO()
    image.save(out, "JPEG2000", no_jp2=True, irreversible=False, mct=0)
    return out.getvalue()


@dataclass(frozen=True)
class Level:
    pixels: Any  # (h, w, 3) uint8
    compression: int
    photometric: int
    encode: Callable[[Any], bytes]
    reduced: bool = False
    description: str | None = None
    mpp: float | None = None  # µm per pixel of this level (written per centimetre)
    missing: frozenset[tuple[int, int]] = frozenset()  # (col, row) tiles with byte count 0
    extra: Sequence[tuple[int, int, Sequence[Any]]] = field(default_factory=tuple)


_SHORT, _LONG, _RATIONAL, _ASCII = 3, 4, 5, 2


def _tiles(lv: Level) -> list[bytes]:
    h, w = lv.pixels.shape[:2]
    out = []
    for ty in range(0, h, TILE):
        for tx in range(0, w, TILE):
            if (tx // TILE, ty // TILE) in lv.missing:
                out.append(b"")
                continue
            tile = np.zeros((TILE, TILE, 3), np.uint8)
            block = lv.pixels[ty : ty + TILE, tx : tx + TILE]
            tile[: block.shape[0], : block.shape[1]] = block
            out.append(lv.encode(tile))
    return out


def write_tiled(path: Path, levels: Sequence[Level]) -> Path:
    """Classic little-endian TIFF, one directory per level, tiles stored before each directory."""
    out = bytearray(b"II*\x00\x00\x00\x00\x00")
    link = 4  # where the next directory offset is written
    for lv in levels:
        offsets, counts = [], []
        for t in _tiles(lv):
            out += b"\0" * (len(out) % 2)
            offsets.append(len(out) if t else 0)
            counts.append(len(t))
            out += t
        h, w = lv.pixels.shape[:2]
        tags: list[tuple[int, int, Sequence[Any]]] = [
            (254, _LONG, [1 if lv.reduced else 0]),
            (256, _LONG, [w]),
            (257, _LONG, [h]),
            (258, _SHORT, [8, 8, 8]),
            (259, _SHORT, [lv.compression]),
            (262, _SHORT, [lv.photometric]),
            (277, _SHORT, [3]),
            (284, _SHORT, [1]),
            (322, _SHORT, [TILE]),
            (323, _SHORT, [TILE]),
            (324, _LONG, offsets),
            (325, _LONG, counts),
        ]
        if lv.description:
            tags.append((270, _ASCII, list(lv.description.encode("ascii") + b"\0")))
        if lv.mpp:
            per_cm = round(1e4 / lv.mpp * 1000)
            tags += [(282, _RATIONAL, [(per_cm, 1000)]), (283, _RATIONAL, [(per_cm, 1000)])]
            tags.append((296, _SHORT, [3]))
        if lv.photometric == YCBCR and lv.compression == JPEG:
            tags.append((530, _SHORT, [1, 1]))  # YCbCrSubsampling: none (Pillow subsampling=0)
        tags += list(lv.extra)
        tags.sort(key=lambda t: t[0])
        out += b"\0" * (len(out) % 2)
        struct.pack_into("<I", out, link, len(out))
        start = len(out) + 2
        out += struct.pack("<H", len(tags)) + b"\0" * (12 * len(tags) + 4)
        link = start + 12 * len(tags)
        for i, (tag, typ, values) in enumerate(tags):
            if typ == _ASCII:
                data = bytes(values)
            elif typ == _SHORT:
                data = struct.pack(f"<{len(values)}H", *values)
            elif typ == _LONG:
                data = struct.pack(f"<{len(values)}I", *values)
            else:
                data = b"".join(struct.pack("<II", *v) for v in values)
            if len(data) <= 4:
                value = data.ljust(4, b"\0")
            else:
                out += b"\0" * (len(out) % 2)
                value = struct.pack("<I", len(out))
                out += data
            struct.pack_into("<HHI4s", out, start + 12 * i, tag, typ, len(values), value)
    Path(path).write_bytes(bytes(out))
    return Path(path)


def aperio_description(width: int, height: int, mpp: float = MPP) -> str:
    return (
        f"{APERIO_MAGIC} \n{width}x{height} [0,0 {width}x{height}] ({TILE}x{TILE}) "
        f"SYNTHETIC|AppMag = 40|MPP = {mpp}"
    )


def pyramid_levels(
    img: Any,
    *,
    compression: int,
    photometric: int,
    encode: Callable[[Any], bytes],
    levels: int = LEVELS,
    mpp: float | None = MPP,
    aperio: bool = False,
    missing: frozenset[tuple[int, int]] = frozenset(),
) -> list[Level]:
    out = []
    for k in range(levels):
        a = level(img, k)
        out.append(
            Level(
                pixels=a,
                compression=compression,
                photometric=photometric,
                encode=encode,
                reduced=k > 0,
                description=(
                    aperio_description(img.shape[1], img.shape[0], mpp or MPP)
                    if aperio and k == 0
                    else None
                ),
                mpp=None if mpp is None else mpp * 2**k,
                missing=missing if k == 0 else frozenset(),
            )
        )
    return out


VARIANTS: dict[str, dict[str, Any]] = {
    # name: (compression, photometric, encoder, aperio, lossless)
    "generic-none": {"compression": NONE, "photometric": RGB, "encode": encode_none},
    "generic-deflate": {"compression": DEFLATE, "photometric": RGB, "encode": encode_deflate},
    "generic-jpeg-ycbcr": {"compression": JPEG, "photometric": YCBCR, "encode": encode_jpeg},
    "generic-jpeg-rgb": {
        "compression": JPEG,
        "photometric": RGB,
        "encode": lambda t: encode_jpeg(t, colour="rgb"),
    },
    "aperio-jpeg": {
        "compression": JPEG,
        "photometric": RGB,
        "encode": lambda t: encode_jpeg(t, colour="rgb"),
        "aperio": True,
    },
    "aperio-j2k-rgb": {
        "compression": APERIO_J2K_RGB,
        "photometric": RGB,
        "encode": encode_j2k,
        "aperio": True,
    },
    "aperio-j2k-ycbcr": {
        "compression": APERIO_J2K_YCBCR,
        "photometric": RGB,
        "encode": lambda t: encode_j2k(t, ycbcr=True),
        "aperio": True,
    },
}
LOSSLESS = {"generic-none", "generic-deflate", "aperio-j2k-rgb"}
TOLERANCE = {
    "generic-jpeg-ycbcr": 3,
    "generic-jpeg-rgb": 3,
    "aperio-jpeg": 3,
    "aperio-j2k-ycbcr": 4,
}


def write_variant(path: Path, name: str, img: Any | None = None, **kw: Any) -> Path:
    """One of `VARIANTS`, 3 levels, MPP 0.25 µm (level 0)."""
    v = dict(VARIANTS[name])
    img = pattern() if img is None else img
    return write_tiled(
        path,
        pyramid_levels(
            img,
            compression=v["compression"],
            photometric=v["photometric"],
            encode=v["encode"],
            aperio=v.get("aperio", False),
            **kw,
        ),
    )


def parameters() -> dict[str, Any]:
    """Fixture-generation parameters (recorded in the evidence)."""
    return {
        "generator": GENERATOR,
        "level0": [WIDTH, HEIGHT],
        "levels": LEVELS,
        "downsamples": [2**k for k in range(LEVELS)],
        "tile": TILE,
        "block": BLOCK,
        "mpp_level0_um": MPP,
        "resolution_unit": "centimetre (inch for the INCH variant)",
        "variants": sorted(VARIANTS),
        "lossless": sorted(LOSSLESS),
        "tolerance": TOLERANCE,
    }


# --------------------------------------------------------------------------- independent reference

ADOBE_RGB = b"\xff\xee\x00\x0eAdobe\x00\x64\x00\x00\x00\x00\x00"  # APP14, transform 0 (no YCbCr)


def reference_tile(path: Path, directory: Any, index: int) -> Any:
    """Tile `index` of a tiled directory decoded WITHOUT OpenSlide: raw tile bytes from the file
    (offsets via the adapter's structure reader), shared JPEG tables merged, decoded by Pillow
    (libjpeg-turbo / OpenJPEG). Photometric RGB JPEG gets an Adobe transform-0 marker so the
    decoder applies no YCbCr conversion, as TIFF Technical Note 2 specifies. Returns RGB uint8
    (tile size; edge tiles are padded by the file)."""
    import tifffile
    from PIL import Image

    from plugins.imaging.openslide.tiff_structure import tile_table

    offsets, counts = tile_table(path, directory)
    with open(path, "rb") as f:
        f.seek(offsets[index])
        raw = f.read(counts[index])
    if directory.compression == JPEG:
        with tifffile.TiffFile(path) as tif:
            tables = tif.pages[directory.index].jpegtables
        if tables:
            raw = raw[:2] + tables[2:-2] + raw[2:]
        if directory.photometric == RGB:
            raw = raw[:2] + ADOBE_RGB + raw[2:]
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))


def bilinear_shift(mosaic: Any, size: int, dx: float, dy: float) -> Any:
    """The centre `size` x `size` block of a 3x3-tile mosaic sampled at (+dx, +dy) bilinearly."""
    yy, xx = np.mgrid[0:size, 0:size]
    x, y = xx + size + dx, yy + size + dy
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    ax, ay = (x - x0)[..., None], (y - y0)[..., None]
    m = mosaic.astype(float)
    return (
        m[y0, x0] * (1 - ax) * (1 - ay)
        + m[y0, x0 + 1] * ax * (1 - ay)
        + m[y0 + 1, x0] * (1 - ax) * ay
        + m[y0 + 1, x0 + 1] * ax * ay
    )
