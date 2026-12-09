"""TIFF directory structure, read with the standard library (SPEC-010 Unit 010-003).

OpenSlide recognises a vendor from the file's content but does not report how the pyramid levels
are encoded, and for some layouts it silently exposes fewer levels than the file stores (a pyramid
held in SubIFDs, or reduced-resolution directories not marked as such, collapse to one level).
The adapter therefore reads the directory chain itself, only the tags it needs, and decides from
them whether the layout is one it has tested. No pixel data is read here.

Classic TIFF and BigTIFF, either byte order. Malformed structures raise `TiffStructureError`.
"""

from __future__ import annotations

import math
import struct
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

MAX_DIRECTORIES = 64
MAX_TAGS = 512
MAX_TILES = 1 << 20  # per level: 16 MiB of offsets and byte counts at most
MAX_ARRAY_BYTES = 1 << 16  # any other tag
MAX_DESCRIPTION_BYTES = 4096  # read; the rest of a long description is ignored
JPEG_HEADER_BYTES = 1 << 16  # bytes of a tile scanned for colour declarations

# Tags read (TIFF 6.0, TIFF Technical Note 1).
NEW_SUBFILE_TYPE = 254
IMAGE_WIDTH = 256
IMAGE_LENGTH = 257
BITS_PER_SAMPLE = 258
COMPRESSION = 259
PHOTOMETRIC = 262
IMAGE_DESCRIPTION = 270
SAMPLES_PER_PIXEL = 277
PLANAR_CONFIGURATION = 284
TILE_WIDTH = 322
TILE_LENGTH = 323
TILE_OFFSETS = 324
TILE_BYTE_COUNTS = 325
SUB_IFDS = 330
SAMPLE_FORMAT = 339
JPEG_TABLES = 347

REDUCED_RESOLUTION = 1  # NewSubfileType bit 0

COMPRESSION_NAMES = {
    1: "none",
    5: "LZW",
    7: "JPEG",
    8: "Adobe deflate",
    32946: "deflate (obsolete code)",
    33003: "Aperio JPEG 2000 YCbCr",
    33005: "Aperio JPEG 2000 RGB",
    34712: "JPEG 2000",
    22610: "JPEG XR",
    50000: "Zstandard",
    50001: "WebP",
}
PHOTOMETRIC_NAMES = {0: "MinIsWhite", 1: "MinIsBlack", 2: "RGB", 3: "Palette", 6: "YCbCr"}

# type code -> (struct format, size)
_TYPES = {1: ("B", 1), 2: ("s", 1), 3: ("H", 2), 4: ("I", 4), 7: ("B", 1), 13: ("I", 4),
          16: ("Q", 8), 18: ("Q", 8)}  # fmt: skip
_READ = {NEW_SUBFILE_TYPE, IMAGE_WIDTH, IMAGE_LENGTH, BITS_PER_SAMPLE, COMPRESSION, PHOTOMETRIC,
         IMAGE_DESCRIPTION, SAMPLES_PER_PIXEL, PLANAR_CONFIGURATION, TILE_WIDTH, TILE_LENGTH,
         SUB_IFDS, SAMPLE_FORMAT, TILE_OFFSETS, TILE_BYTE_COUNTS}  # fmt: skip
# One value per tile: only the first is read with the directory; `tile_table` reads the rest.
_FIRST_ONLY = {TILE_OFFSETS, TILE_BYTE_COUNTS}


@dataclass(frozen=True, slots=True)
class _ArrayRef:
    """Where a per-tile array lives (validated to lie inside the file)."""

    order: str
    fmt: str
    width: int
    count: int
    at: int | None  # file offset, or None when the values are inline
    inline: bytes


class TiffStructureError(ValueError):
    """The file is not a readable TIFF directory chain."""


@dataclass(frozen=True, slots=True)
class TiffDirectory:
    index: int
    width: int
    height: int
    tiled: bool
    compression: int
    photometric: int | None
    bits_per_sample: tuple[int, ...]
    samples_per_pixel: int
    planar_configuration: int
    sample_format: int
    subfile_type: int
    has_sub_ifds: bool
    description: str
    first_tile: tuple[int, int] | None  # (offset, byte count) of tile 0
    tile_width: int = 0
    tile_length: int = 0
    tile_arrays: tuple[_ArrayRef, _ArrayRef] | None = None

    @property
    def tiles_across(self) -> int:
        return math.ceil(self.width / self.tile_width) if self.tile_width else 0

    @property
    def tiles_down(self) -> int:
        return math.ceil(self.height / self.tile_length) if self.tile_length else 0

    @property
    def reduced(self) -> bool:
        return bool(self.subfile_type & REDUCED_RESOLUTION)

    @property
    def encoding(self) -> str:
        """`<compression>/<photometric>`, e.g. `JPEG/YCbCr`."""
        c = COMPRESSION_NAMES.get(self.compression, f"compression {self.compression}")
        p = PHOTOMETRIC_NAMES.get(self.photometric or -1, f"photometric {self.photometric}")
        return f"{c}/{p}"


def read_directories(path: Path, *, limit: int = MAX_DIRECTORIES) -> tuple[TiffDirectory, ...]:
    """Every directory of the main chain (SubIFDs are flagged, not followed)."""
    try:
        with open(path, "rb") as f:
            return _read(f, limit)
    except OSError as exc:
        raise TiffStructureError(f"cannot read TIFF structure: {exc}") from exc
    except struct.error as exc:
        raise TiffStructureError(f"truncated TIFF structure: {exc}") from exc


def _read(f: BinaryIO, limit: int) -> tuple[TiffDirectory, ...]:
    head = f.read(16)
    order = {b"II": "<", b"MM": ">"}.get(head[:2])
    if order is None or len(head) < 8:
        raise TiffStructureError("not a TIFF file")
    (magic,) = struct.unpack(order + "H", head[2:4])
    if magic == 42:
        big, offset = False, struct.unpack(order + "I", head[4:8])[0]
    elif magic == 43:
        if len(head) < 16 or struct.unpack(order + "HH", head[4:8]) != (8, 0):
            raise TiffStructureError("malformed BigTIFF header")
        big, offset = True, struct.unpack(order + "Q", head[8:16])[0]
    else:
        raise TiffStructureError("not a TIFF file")
    size = f.seek(0, 2)
    seen: set[int] = set()
    out: list[TiffDirectory] = []
    while offset:
        if offset in seen or offset >= size:
            raise TiffStructureError("invalid or cyclic directory offset")
        if len(out) >= limit:
            raise TiffStructureError(f"more than {limit} directories")
        seen.add(offset)
        tags, refs, offset = _directory(f, order, big, offset, size)
        out.append(_build(len(out), tags, refs))
    if not out:
        raise TiffStructureError("no image directory")
    return tuple(out)


def _directory(
    f: BinaryIO, order: str, big: bool, offset: int, size: int
) -> tuple[dict[int, tuple[int | str, ...]], dict[int, _ArrayRef], int]:
    f.seek(offset)
    count_fmt, entry_size, off_fmt = ("Q", 20, "Q") if big else ("H", 12, "I")
    (count,) = struct.unpack(order + count_fmt, f.read(struct.calcsize(count_fmt)))
    if count > MAX_TAGS:
        raise TiffStructureError(f"directory with {count} tags")
    raw = f.read(count * entry_size)
    (next_offset,) = struct.unpack(order + off_fmt, f.read(struct.calcsize(off_fmt)))
    tags: dict[int, tuple[int | str, ...]] = {}
    refs: dict[int, _ArrayRef] = {}
    inline = 8 if big else 4
    for i in range(count):
        e = raw[i * entry_size : (i + 1) * entry_size]
        tag, typ = struct.unpack(order + "HH", e[:4])
        if tag not in _READ or typ not in _TYPES:
            continue
        (n,) = struct.unpack(order + ("Q" if big else "I"), e[4 : 4 + (8 if big else 4)])
        fmt, width = _TYPES[typ]
        stored = n * width  # where the values live depends on the full array
        if tag in _FIRST_ONLY:
            n = min(n, 1)
        nbytes = n * width
        if tag in _FIRST_ONLY and stored > MAX_TILES * width:
            raise TiffStructureError(f"tag {tag} has more than {MAX_TILES} values")
        if nbytes > MAX_ARRAY_BYTES and tag != IMAGE_DESCRIPTION:
            raise TiffStructureError(f"tag {tag} has {n} values")
        field = e[(12 if big else 8) :]
        if stored <= inline:
            data = field[:nbytes]
            at = None
        else:
            (at,) = struct.unpack(order + off_fmt, field[:inline])
            if at + stored > size:  # the whole array, not only the part read
                raise TiffStructureError(f"tag {tag} points outside the file")
            here = f.tell()
            f.seek(at)
            data = f.read(min(nbytes, MAX_DESCRIPTION_BYTES) if typ == 2 else nbytes)
            f.seek(here)
        if tag in _FIRST_ONLY:
            count_ = stored // width
            refs[tag] = _ArrayRef(order, fmt, width, count_, at, bytes(field[:stored]))
        if typ == 2:
            tags[tag] = (data.split(b"\0", 1)[0].decode("latin-1"),)
        else:
            k = len(data) // width
            tags[tag] = struct.unpack(f"{order}{k}{fmt}", data[: k * width])
    return tags, refs, next_offset


def _int(tags: dict[int, tuple[int | str, ...]], tag: int, default: int | None) -> int:
    v = tags.get(tag)
    if not v:
        if default is None:
            raise TiffStructureError(f"required tag {tag} is missing")
        return default
    value = v[0]
    if not isinstance(value, int):
        raise TiffStructureError(f"tag {tag} is not an integer")
    return value


def _build(
    index: int, tags: dict[int, tuple[int | str, ...]], refs: dict[int, _ArrayRef]
) -> TiffDirectory:
    spp = _int(tags, SAMPLES_PER_PIXEL, 1)
    width, height = _int(tags, IMAGE_WIDTH, None), _int(tags, IMAGE_LENGTH, None)
    if width < 1 or height < 1:
        raise TiffStructureError(f"directory {index} has size {width}x{height}")
    tiled = TILE_WIDTH in tags
    tile_width = _int(tags, TILE_WIDTH, 0) if tiled else 0
    tile_length = _int(tags, TILE_LENGTH, 0) if tiled else 0
    if tiled and (tile_width < 1 or tile_length < 1):
        raise TiffStructureError(f"directory {index} has tile size {tile_width}x{tile_length}")
    arrays = (refs[TILE_OFFSETS], refs[TILE_BYTE_COUNTS]) if refs.keys() == _FIRST_ONLY else None
    bits = tuple(int(b) for b in tags.get(BITS_PER_SAMPLE, (1,)))
    description = tags.get(IMAGE_DESCRIPTION, ("",))[0]
    return TiffDirectory(
        index=index,
        width=width,
        height=height,
        tiled=tiled,
        compression=_int(tags, COMPRESSION, 1),
        photometric=_int(tags, PHOTOMETRIC, -1) if PHOTOMETRIC in tags else None,
        bits_per_sample=bits if len(bits) == spp else bits[:1] * spp,
        samples_per_pixel=spp,
        planar_configuration=_int(tags, PLANAR_CONFIGURATION, 1),
        sample_format=_int(tags, SAMPLE_FORMAT, 1),
        subfile_type=_int(tags, NEW_SUBFILE_TYPE, 0),
        has_sub_ifds=SUB_IFDS in tags,
        description=str(description),
        first_tile=(
            (_int(tags, TILE_OFFSETS, None), _int(tags, TILE_BYTE_COUNTS, None))
            if TILE_OFFSETS in tags and TILE_BYTE_COUNTS in tags
            else None
        ),
        tile_width=tile_width,
        tile_length=tile_length,
        tile_arrays=arrays,
    )


def tile_table(path: Path, directory: TiffDirectory) -> tuple[array[int], array[int]]:
    """Every tile's (offset, byte count) of a tiled, contiguous-sample directory: one value per
    tile of the grid (at most `MAX_TILES`), each tile inside the file or empty (count 0)."""
    if directory.tile_arrays is None or not directory.tile_width:
        raise TiffStructureError(f"directory {directory.index} has no tile offsets")
    grid = directory.tiles_across * directory.tiles_down
    out = []
    try:
        with open(path, "rb") as f:
            size = f.seek(0, 2)
            for ref in directory.tile_arrays:
                if ref.count != grid:
                    raise TiffStructureError(
                        f"directory {directory.index}: {ref.count} tile entries for a "
                        f"{directory.tiles_across}x{directory.tiles_down} tile grid"
                    )
                if ref.at is None:
                    data = ref.inline
                else:
                    f.seek(ref.at)
                    data = f.read(ref.count * ref.width)
                if len(data) != ref.count * ref.width:
                    raise TiffStructureError(f"directory {directory.index}: truncated tile table")
                values = array("Q", struct.unpack(f"{ref.order}{ref.count}{ref.fmt}", data))
                out.append(values)
    except OSError as exc:
        raise TiffStructureError(f"cannot read the tile table: {exc}") from exc
    offsets, counts = out
    for i, (o, c) in enumerate(zip(offsets, counts, strict=True)):
        if c and o + c > size:
            raise TiffStructureError(f"directory {directory.index}: tile {i} lies outside the file")
    return offsets, counts


def jpeg_colour(path: Path, directory: TiffDirectory) -> str | None:
    """The colour space tile 0 of a JPEG directory declares explicitly (see `tile_colour`)."""
    if directory.first_tile is None:
        raise TiffStructureError(f"directory {directory.index} has no tile offsets")
    offset, count = directory.first_tile
    return tile_colour(path, offset, count, f"directory {directory.index} tile 0")


def tile_colour(path: Path, offset: int, count: int, where: str) -> str | None:
    """The colour space a JPEG tile stream declares explicitly: `YCbCr` (JFIF APP0, or Adobe APP14
    transform 1), `RGB` (Adobe APP14 transform 0, or component ids 'R','G','B'), or None when it
    declares nothing (then the TIFF Photometric tag governs, as TIFF Technical Note 2 specifies and
    as OpenSlide decodes). Only the markers before the scan are read (at most
    `JPEG_HEADER_BYTES`); no pixel is decoded."""
    try:
        with open(path, "rb") as f:
            size = f.seek(0, 2)
            if offset + count > size:
                raise TiffStructureError(f"{where} lies outside the file")
            f.seek(offset)
            data = f.read(min(count, JPEG_HEADER_BYTES))
    except OSError as exc:
        raise TiffStructureError(f"cannot read {where}: {exc}") from exc
    return stream_colour(data, where)


def stream_colour(data: bytes, where: str = "tile") -> str | None:
    if data[:2] != b"\xff\xd8":
        raise TiffStructureError(f"{where} is not a JPEG stream")
    jfif = False
    adobe: int | None = None
    ids: tuple[int, ...] = ()
    i = 2
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            raise TiffStructureError(f"{where}: malformed JPEG marker")
        marker = data[i + 1]
        if marker == 0xFF:
            i += 1
            continue
        (length,) = struct.unpack(">H", data[i + 2 : i + 4])
        if length < 2:
            raise TiffStructureError(f"{where}: malformed JPEG segment length")
        body = data[i + 4 : i + 2 + length]
        if marker == 0xE0 and body[:5] == b"JFIF\0":
            jfif = True
        elif marker == 0xEE and body[:5] == b"Adobe" and len(body) >= 12:
            adobe = body[11]
        elif marker in (0xC0, 0xC1, 0xC2) and len(body) >= 6:
            ncomp = body[5]
            ids = tuple(body[6 + 3 * k] for k in range(min(ncomp, (len(body) - 6) // 3)))
        elif marker == 0xDA:
            break
        i += 2 + length
    if jfif:
        return "YCbCr"
    if adobe is not None:
        return "RGB" if adobe == 0 else "YCbCr"
    return "RGB" if ids == (82, 71, 66) else None
