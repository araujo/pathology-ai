"""The OpenSlide adapter's TIFF directory reader (SPEC-010 Unit 010-003), standard library only."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from plugins.imaging.openslide.tiff_structure import (
    TiffStructureError,
    jpeg_colour,
    read_directories,
)
from tests.tiff_support import (
    DEFLATE,
    JPEG,
    RGB,
    YCBCR,
    Level,
    encode_deflate,
    pattern,
    write_tiled,
)


def two_levels(path: Path, **kw: object) -> Path:
    img = pattern(512, 512)
    return write_tiled(
        path,
        [
            Level(img, DEFLATE, RGB, encode_deflate, mpp=0.25, **kw),  # type: ignore[arg-type]
            Level(img[::2, ::2], DEFLATE, RGB, encode_deflate, reduced=True),
        ],
    )


def test_directories_are_read_from_the_chain(tmp_path: Path) -> None:
    d = read_directories(two_levels(tmp_path / "a.tif", description="hello"))
    assert [(x.index, x.width, x.height, x.tiled, x.reduced) for x in d] == [
        (0, 512, 512, True, False),
        (1, 256, 256, True, True),
    ]
    assert d[0].encoding == "Adobe deflate/RGB" and d[0].description == "hello"
    assert d[0].bits_per_sample == (8, 8, 8) and d[0].samples_per_pixel == 3
    assert not d[0].has_sub_ifds
    # tile 0 of a 2x2-tile level: the offset array is stored out of line, only its first value
    # is read
    assert d[0].first_tile is not None and d[0].first_tile[1] > 0


def test_bigtiff_and_big_endian_are_read(tmp_path: Path) -> None:
    tifffile = pytest.importorskip("tifffile", reason="development dependency (D-5)")
    path = tmp_path / "big.tif"
    tifffile.imwrite(
        path, np.zeros((512, 256, 3), np.uint8), bigtiff=True, byteorder=">", tile=(256, 256)
    )
    (d,) = read_directories(path)
    assert (d.width, d.height, d.tiled, d.encoding) == (256, 512, True, "none/RGB")


@pytest.mark.parametrize(
    ("data", "match"),
    [
        (b"", "not a TIFF"),
        (b"GIF89a\0\0", "not a TIFF"),
        (b"II*\x00\xff\xff\xff\x00", "invalid or cyclic"),
        (b"II*\x00\x08\x00\x00\x00\x01", "truncated"),
        (b"II+\x00\x08\x00\x01\x00" + b"\0" * 8, "malformed BigTIFF"),
    ],
)
def test_malformed_structures_are_refused(tmp_path: Path, data: bytes, match: str) -> None:
    path = tmp_path / "x.tif"
    path.write_bytes(data)
    with pytest.raises(TiffStructureError, match=match):
        read_directories(path)


def test_a_cyclic_chain_is_refused(tmp_path: Path) -> None:
    path = two_levels(tmp_path / "c.tif")
    data = bytearray(path.read_bytes())
    first = struct.unpack_from("<I", data, 4)[0]
    (count,) = struct.unpack_from("<H", data, first)
    second = struct.unpack_from("<I", data, first + 2 + 12 * count)[0]
    (count2,) = struct.unpack_from("<H", data, second)
    struct.pack_into("<I", data, second + 2 + 12 * count2, first)  # level 1 -> level 0
    path.write_bytes(bytes(data))
    with pytest.raises(TiffStructureError, match="cyclic"):
        read_directories(path)


def _jpeg(*segments: bytes) -> bytes:
    return b"\xff\xd8" + b"".join(segments) + b"\xff\xda\x00\x02"


def _seg(marker: int, body: bytes) -> bytes:
    return bytes([0xFF, marker]) + struct.pack(">H", len(body) + 2) + body


def _sof(ids: tuple[int, int, int]) -> bytes:
    return _seg(0xC0, b"\x08\x00\x10\x00\x10\x03" + b"".join(bytes([i, 0x11, 0]) for i in ids))


@pytest.mark.parametrize(
    ("stream", "expected"),
    [
        (_jpeg(_seg(0xE0, b"JFIF\0\1\1\0\0\1\0\1\0\0"), _sof((1, 2, 3))), "YCbCr"),
        (_jpeg(_seg(0xEE, b"Adobe\0\x64\0\0\0\0\0"), _sof((1, 2, 3))), "RGB"),
        (_jpeg(_seg(0xEE, b"Adobe\0\x64\0\0\0\0\1"), _sof((1, 2, 3))), "YCbCr"),
        (_jpeg(_sof((82, 71, 66))), "RGB"),
        (_jpeg(_sof((0, 1, 2))), None),  # silent stream: the Photometric tag governs
    ],
)
def test_jpeg_colour_reports_only_explicit_declarations(
    tmp_path: Path, stream: bytes, expected: str | None
) -> None:
    tile = np.zeros((256, 256, 3), np.uint8)

    def encode(_tile: object) -> bytes:
        return stream

    path = write_tiled(tmp_path / "j.tif", [Level(tile, JPEG, YCBCR, encode)])
    (d,) = read_directories(path)
    assert jpeg_colour(path, d) == expected


def test_a_non_jpeg_tile_is_refused(tmp_path: Path) -> None:
    path = two_levels(tmp_path / "n.tif")
    with pytest.raises(TiffStructureError, match="not a JPEG stream"):
        jpeg_colour(path, read_directories(path)[0])


# --------------------------------------------------------------------------- F-4 hardening


def _bigtiff(entries: list[tuple[int, int, int, int]], order: str = "<") -> bytes:
    """A one-directory BigTIFF: header, then (tag, type, count, value-or-offset) entries."""
    mark = b"II" if order == "<" else b"MM"
    head = mark + struct.pack(order + "HHHQ", 43, 8, 0, 16)
    ifd = struct.pack(order + "Q", len(entries))
    widths = {2: ("B", 1), 3: ("H", 2), 4: ("I", 4), 16: ("Q", 8)}
    for tag, typ, count, value in entries:
        fmt, width = widths[typ]
        if count * width <= 8 and typ != 2:  # inline values are left-justified
            field = struct.pack(order + fmt, value).ljust(8, b"\0")
        else:
            field = struct.pack(order + "Q", value)
        ifd += struct.pack(order + "HHQ", tag, typ, count) + field
    return head + ifd + struct.pack(order + "Q", 0)


def _classic(entries: list[tuple[int, int, int, int]], order: str = "<") -> bytes:
    mark = b"II" if order == "<" else b"MM"
    head = mark + struct.pack(order + "HI", 42, 8)
    ifd = struct.pack(order + "H", len(entries))
    for tag, typ, count, value in entries:
        ifd += struct.pack(order + "HHII", tag, typ, count, value)
    return head + ifd + struct.pack(order + "I", 0)


SIZE = [(256, 4, 1, 64), (257, 4, 1, 32)]


@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize("big", [False, True], ids=["classic", "bigtiff"])
def test_both_byte_orders_and_both_variants_are_read(tmp_path: Path, order: str, big: bool) -> None:
    path = tmp_path / "x.tif"
    path.write_bytes((_bigtiff if big else _classic)(SIZE, order))
    (d,) = read_directories(path)
    assert (d.width, d.height, d.tiled) == (64, 32, False)


@pytest.mark.parametrize(
    ("entries", "match"),
    [
        ([*SIZE, (258, 16, 1 << 40, 0)], "has 1099511627776 values"),  # huge count, no allocation
        ([*SIZE, (324, 16, 1 << 40, 0)], "more than"),  # per-tile array beyond MAX_TILES
        ([*SIZE, (270, 2, 1 << 20, 4096)], "outside the file"),  # long description past EOF
        ([*SIZE, (258, 3, 5, 1 << 50)], "outside the file"),  # out-of-line array offset past EOF
        ([(256, 4, 1, 0), (257, 4, 1, 32)], "size 0x32"),
        ([(256, 2, 4, 0), (257, 4, 1, 32)], "not an integer"),
        ([(257, 4, 1, 32)], "required tag 256"),
        ([*SIZE, (322, 4, 1, 0), (323, 4, 1, 16)], "tile size 0x16"),
    ],
    ids=["count", "tiles", "description", "offset", "zero-size", "type", "missing", "tile-size"],
)
def test_lengths_offsets_and_counts_are_bounded(
    tmp_path: Path, entries: list[tuple[int, int, int, int]], match: str
) -> None:
    path = tmp_path / "x.tif"
    path.write_bytes(_bigtiff(entries))
    with pytest.raises(TiffStructureError, match=match):
        read_directories(path)


def test_excessive_tag_and_directory_counts_are_refused(tmp_path: Path) -> None:
    many_tags = tmp_path / "tags.tif"
    many_tags.write_bytes(b"II*\x00\x08\x00\x00\x00" + struct.pack("<H", 513))
    with pytest.raises(TiffStructureError, match="513 tags"):
        read_directories(many_tags)
    path = two_levels(tmp_path / "dirs.tif")
    with pytest.raises(TiffStructureError, match="more than 1 directories"):
        read_directories(path, limit=1)


def test_truncation_anywhere_in_the_structure_is_refused(tmp_path: Path) -> None:
    """Every prefix of a valid file that cuts its directory chain is refused, never misread."""
    data = two_levels(tmp_path / "full.tif").read_bytes()
    last_ifd = max(struct.unpack_from("<I", data, 4)[0], 8)
    cut = tmp_path / "cut.tif"
    for n in sorted({0, 3, 7, 9, last_ifd + 1, len(data) - 1}):
        cut.write_bytes(data[:n])
        with pytest.raises(TiffStructureError):
            read_directories(cut)


def test_the_full_tile_table_is_bounded_and_inside_the_file(tmp_path: Path) -> None:
    from plugins.imaging.openslide.tiff_structure import tile_table

    path = two_levels(tmp_path / "t.tif")
    d0, d1 = read_directories(path)
    offsets, counts = tile_table(path, d0)
    assert len(offsets) == len(counts) == d0.tiles_across * d0.tiles_down == 4
    assert offsets[0] == d0.first_tile[0] if d0.first_tile else False
    assert len(tile_table(path, d1)[0]) == 1
    data = bytearray(path.read_bytes())
    data[offsets[3] - 1 :] = b""  # the last tile now lies outside the file
    path.write_bytes(bytes(data))
    with pytest.raises(TiffStructureError):
        tile_table(path, read_directories(path)[0])


def test_tile_colour_reads_only_the_marker_segments(tmp_path: Path) -> None:
    from plugins.imaging.openslide.tiff_structure import stream_colour

    jfif = _jpeg(_seg(0xE0, b"JFIF\0\1\1\0\0\1\0\1\0\0"))  # no frame header before the scan
    assert stream_colour(jfif) == "YCbCr"
    with pytest.raises(TiffStructureError, match="segment length"):
        stream_colour(b"\xff\xd8\xff\xe0\x00\x01" + b"\0" * 8)
    with pytest.raises(TiffStructureError, match="malformed JPEG marker"):
        stream_colour(b"\xff\xd8\x00\x00\x00\x00")
