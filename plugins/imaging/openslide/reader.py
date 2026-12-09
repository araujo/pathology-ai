"""OpenSlide adapter, limited to tested vendor formats and pyramid-level encodings.

Claimed: Aperio SVS (real fixtures F-SVS-01 … F-SVS-04: JPEG single- and multi-level, JPEG 2000
33003/33005 multi-level) and generic pyramidal TIFF (format `unverified`: F-TIFF-01 except
physical spacing; other encodings synthetic only); per-variant evidence: `_EVIDENCE`. A vendor is
not enough: OpenSlide recognises layouts it decodes incorrectly or only partly (a pyramid in
SubIFDs or unmarked reduced levels collapses to one level; a JPEG tile whose stream explicitly
declares a colour space contradicting the Photometric tag decodes with wrong colours, for generic
TIFF and Aperio alike). The adapter reads the TIFF directory chain itself (`tiff_structure`) and
refuses every layout, encoding and pixel type it has not tested (`_check_structure`), and every
JPEG tile a read touches that contradicts Photometric (`_check_tile_colours`), before OpenSlide
decodes anything. A tile that declares nothing, or declares what Photometric says while holding
other samples, cannot be told apart from its markers and is decoded as Photometric specifies.

Behaviour established on `CMU-1-Small-Region.svs` (see the SPEC-003 report):

* OpenSlide reports only stored pyramid levels. Each level's downsample reported to the domain is
  its smaller axis size ratio (Unit 010-003-B, R-1; OpenSlide's `level_downsamples` is the mean
  of the two); reads are located with OpenSlide's own downsample (C-F1 evidence: report 010-004).
* `read_region` takes a level-zero location and a size in the target level's pixels, and returns
  RGBA. openslide-python converts OpenSlide's premultiplied ARGB to straight (un-premultiplied)
  RGBA; that conversion is recorded. The adapter returns RGBA unchanged and never drops alpha.
* Alpha 0 marks locations where the slide has no data (outside the slide, or holes in sparse
  slides); it is reported as the valid-data mask. Out-of-bounds requests are rejected before
  OpenSlide is called, so transparency only ever describes in-bounds locations.
* Physical spacing comes from `openslide.mpp-x` / `openslide.mpp-y` (µm); absent means unknown and
  is never replaced by a default. For generic TIFF OpenSlide derives them from XResolution,
  YResolution and ResolutionUnit (centimetre or inch); without them, or with ResolutionUnit none,
  the spacing is unknown.
* OpenSlide's vendor detection also claims formats this adapter has not been tested with (e.g. it
  detects Zeiss CZI as `zeiss` but cannot decode JPEG XR). Only allow-listed vendors are claimed.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
from pathlib import Path
from typing import Any

import numpy as np

from domain.errors import (
    CorruptImageError,
    DomainError,
    ReaderBackendUnavailableError,
    UnsupportedReadOperationError,
)
from domain.geometry import LevelRect, PixelSpacing, PyramidalGeometry, PyramidLevel
from domain.image import ChannelOrder, ImageAsset
from domain.modality import ImageFormat, SpatialKind
from domain.provenance import ComponentVersion
from domain.reading import (
    ImageDescription,
    NoDataSemantics,
    PixelRegion,
    ReadLimits,
    RegionReadProvenance,
    RegionReadRequest,
    SourceIntegrity,
    ValidDataReport,
    validate_region,
)
from plugins.imaging.common import ADAPTER_VERSION, ClosableHandle, distribution_component
from plugins.imaging.openslide.tiff_structure import (
    COMPRESSION_NAMES,
    PHOTOMETRIC_NAMES,
    TiffDirectory,
    TiffStructureError,
    jpeg_colour,
    read_directories,
    tile_colour,
    tile_table,
)
from ports import (
    REAL_FIXTURE_EVIDENCE,
    SYNTHETIC_EVIDENCE,
    VARIANT_MARKER,
    ImageSource,
    ReaderCapabilities,
    SourceProbe,
)

APERIO_SVS_FORMAT = ImageFormat("aperio-svs")
GENERIC_TIFF_FORMAT = ImageFormat("generic-tiff")
BACKEND_NAME = "openslide"
_DISTRIBUTION = "openslide-python"
# OpenSlide vendor -> format code. Extend only with a tested fixture.
_TESTED_VENDORS = {"aperio": APERIO_SVS_FORMAT, "generic-tiff": GENERIC_TIFF_FORMAT}
# Pyramid-level encodings (TIFF Compression, Photometric) tested per vendor; every other encoding
# is refused. Aperio: JPEG/RGB (F-SVS-01; synthetic multi-level), JPEG 2000 33003/33005 (synthetic
# only). Generic TIFF: none, Adobe deflate, JPEG/RGB and JPEG/YCbCr (synthetic only).
_TESTED_ENCODINGS = {
    "aperio": frozenset({(7, 2), (33003, 2), (33005, 2)}),
    "generic-tiff": frozenset({(1, 2), (8, 2), (7, 2), (7, 6)}),
}
_JPEG = 7
# Evidence behind each accepted variant (vendor, compression, photometric, multi-level). Only
# variants listed here are accepted by `check_structure`; the label reaches researchers through
# the probe detail (dataset and project validation). F-* ids: 003-imaging-fixture-inventory.md.
REAL_FIXTURE = REAL_FIXTURE_EVIDENCE
SYNTHETIC_ONLY = SYNTHETIC_EVIDENCE
_EVIDENCE: dict[tuple[str, int, int, bool], str] = {
    ("aperio", 7, 2, False): f"{REAL_FIXTURE} (F-SVS-01)",
    ("aperio", 7, 2, True): f"{REAL_FIXTURE} (F-SVS-02)",
    ("aperio", 33005, 2, True): f"{REAL_FIXTURE} (F-SVS-03)",
    ("aperio", 33005, 2, False): SYNTHETIC_ONLY,
    ("aperio", 33003, 2, True): f"{REAL_FIXTURE} (F-SVS-04)",
    ("aperio", 33003, 2, False): SYNTHETIC_ONLY,
    ("generic-tiff", 7, 6, True): f"{REAL_FIXTURE} (F-TIFF-01; physical spacing: {SYNTHETIC_ONLY})",
    ("generic-tiff", 7, 6, False): SYNTHETIC_ONLY,
    ("generic-tiff", 7, 2, True): SYNTHETIC_ONLY,
    ("generic-tiff", 7, 2, False): SYNTHETIC_ONLY,
    ("generic-tiff", 1, 2, True): SYNTHETIC_ONLY,
    ("generic-tiff", 1, 2, False): SYNTHETIC_ONLY,
    ("generic-tiff", 8, 2, True): SYNTHETIC_ONLY,
    ("generic-tiff", 8, 2, False): SYNTHETIC_ONLY,
}


def variant_evidence(vendor: str, levels: tuple[TiffDirectory, ...]) -> str:
    """`<encodings>, <n>-level: <evidence>` for an accepted file; the weakest evidence of its
    level encodings."""
    multi = len(levels) > 1
    keys = sorted({(vendor, d.compression, d.photometric or 0, multi) for d in levels})
    evidence = [_EVIDENCE.get(k, "unverified") for k in keys]
    worst = next((e for e in evidence if not e.startswith(REAL_FIXTURE)), evidence[0])
    encodings = ", ".join(sorted({d.encoding for d in levels}))
    return f"{encodings}, {len(levels)}-level: {worst}"


_OME_MARKERS = ("<OME", "openmicroscopy.org/Schemas/OME")
GENERIC_SPACING_SOURCE = (
    "file:TIFF XResolution/YResolution/ResolutionUnit (openslide.mpp-x/openslide.mpp-y, µm)"
)

DECODE = (
    "openslide-python: premultiplied ARGB converted to straight RGBA (alpha kept); "
    "otherwise as decoded by OpenSlide"
)
DECODE_LEVEL = "OpenSlide: region read from the stored pyramid level (no resampling requested)"
# Measured on CMU-1.svs and Generic-TIFF/CMU-1.tiff (Unit 010-003-B): OpenSlide maps the integer
# level-0 location back to the level by dividing by the (non-integer) downsample and draws the
# tiles at that fractional position, i.e. a bilinear sub-pixel translation.
DECODE_SUBPIXEL = (
    "OpenSlide: non-integer level downsample; pixels are translated by a sub-pixel offset "
    "(at most 0.5 level-0 pixel) with bilinear interpolation"
)
# Plausible level-0 spacing of a whole-slide image (µm/px). Generic TIFF resolution tags are often
# converter placeholders (Generic-TIFF/CMU-1.tiff: 10 px/cm, i.e. 1000 µm/px, for a 0.499 µm/px
# scan); a value outside this range is reported as unknown, never replaced by a default.
PLAUSIBLE_MPP = (0.05, 20.0)
ALPHA_LIMITATION = (
    "alpha 0 marks locations OpenSlide has no data for; acquired pixels include imaged "
    "background (e.g. glass), which is not distinguished from tissue"
)


def _backend_module() -> Any:
    try:
        return importlib.import_module("openslide")
    except ImportError as exc:
        raise ReaderBackendUnavailableError(
            "the OpenSlide reader needs openslide-python and the OpenSlide library; install "
            "the optional extra `pathology-ai[openslide]`"
        ) from exc


def _encodings(vendor: str) -> str:
    return ", ".join(
        f"{COMPRESSION_NAMES.get(c, c)}/{PHOTOMETRIC_NAMES.get(p, p)}"
        for c, p in sorted(_TESTED_ENCODINGS[vendor])
    )


def check_structure(
    path: Path, vendor: str, level_dimensions: tuple[tuple[int, int], ...] | None = None
) -> tuple[TiffDirectory, ...]:
    """The pyramid-level directories of an allow-listed vendor's file, or
    `UnsupportedReadOperationError` naming the untested layout, encoding or pixel type.
    With `level_dimensions` (what OpenSlide exposes), every stored level must be exposed."""
    try:
        directories = read_directories(path)
    except TiffStructureError as exc:
        raise UnsupportedReadOperationError(f"{vendor}: {exc}") from None
    first = directories[0]
    if not first.tiled:
        raise UnsupportedReadOperationError(f"{vendor}: the first directory is not tiled")
    if first.has_sub_ifds:
        raise UnsupportedReadOperationError(
            f"{vendor}: pyramid levels stored in SubIFDs are not exposed by OpenSlide (untested "
            "layout, e.g. OME-TIFF)"
        )
    if vendor == "generic-tiff" and any(m in first.description for m in _OME_MARKERS):
        raise UnsupportedReadOperationError("OME-TIFF (format ome-tiff) is not supported")
    levels = tuple(d for d in directories if d.tiled)
    for d in levels:
        where = f"{vendor} directory {d.index}"
        if (d.samples_per_pixel, d.bits_per_sample, d.planar_configuration, d.sample_format) != (
            3,
            (8, 8, 8),
            1,
            1,
        ):
            raise UnsupportedReadOperationError(
                f"{where}: {d.samples_per_pixel} samples of {d.bits_per_sample} bits (planar "
                f"{d.planar_configuration}, sample format {d.sample_format}); only 8-bit RGB "
                "with 3 contiguous unsigned samples is tested"
            )
        if (d.compression, d.photometric) not in _TESTED_ENCODINGS[vendor]:
            raise UnsupportedReadOperationError(
                f"{where}: level encoding {d.encoding} is not tested (tested for {vendor}: "
                f"{_encodings(vendor)})"
            )
        if d.compression == _JPEG:  # every vendor (C-F4): Aperio tiles too can contradict
            try:
                declared = jpeg_colour(path, d)
            except TiffStructureError as exc:
                raise UnsupportedReadOperationError(f"{where}: {exc}") from None
            expected = PHOTOMETRIC_NAMES[d.photometric or 0]
            if declared is not None and declared != expected:
                raise UnsupportedReadOperationError(
                    f"{where}: JPEG tiles declare {declared} but Photometric is {expected}; "
                    "OpenSlide would decode wrong colours"
                )
        if vendor == "generic-tiff" and d.index > 0 and not d.reduced:
            raise UnsupportedReadOperationError(
                f"{where}: a tiled directory not marked as a reduced-resolution image "
                "(NewSubfileType) is not exposed by OpenSlide as a pyramid level"
            )
    if level_dimensions is not None:
        stored = tuple((d.width, d.height) for d in levels)
        if stored != tuple(level_dimensions):
            raise UnsupportedReadOperationError(
                f"{vendor}: OpenSlide exposes levels {list(level_dimensions)} but the file "
                f"stores tiled directories {list(stored)}"
            )
    return levels


class OpenSlideBackend:
    @property
    def name(self) -> str:
        return BACKEND_NAME

    @property
    def component(self) -> ComponentVersion:
        return ComponentVersion("reader", BACKEND_NAME, ADAPTER_VERSION)

    @property
    def backend_component(self) -> ComponentVersion:
        component = distribution_component(_DISTRIBUTION)
        if self.available():
            try:
                library = str(_backend_module().__library_version__)
            except Exception:  # pragma: no cover - native library failed to load
                library = "unknown"
            return ComponentVersion("backend", _DISTRIBUTION, f"{component.version}+lib{library}")
        return component

    @property
    def capabilities(self) -> ReaderCapabilities:
        return ReaderCapabilities(
            formats=frozenset(f.code for f in _TESTED_VENDORS.values()),
            spatial_kinds=frozenset({SpatialKind.PYRAMIDAL_2D}),
            channel_order=ChannelOrder.RGBA,
            provides_physical_spacing=True,
            supports_regions=True,
            reports_no_data_regions=True,
            detects_content=True,
        )

    def available(self) -> bool:
        if importlib.util.find_spec("openslide") is None:
            return False
        try:
            _backend_module()
        except Exception:
            return False
        return True

    def probe(self, path: Path) -> SourceProbe:
        if not self.available():
            return SourceProbe(False, None, "OpenSlide is not installed; content not probed")
        try:
            vendor = _backend_module().OpenSlide.detect_format(str(path))
        except Exception as exc:
            return SourceProbe(False, None, f"detection failed: {exc}")
        fmt = _TESTED_VENDORS.get(vendor) if vendor else None
        if fmt is None:
            return SourceProbe(False, None, f"vendor {vendor!r} is not a tested OpenSlide format")
        try:
            levels = check_structure(path, vendor)
        except UnsupportedReadOperationError as exc:
            # The content is this format, but in a variant the adapter refuses (named).
            return SourceProbe(False, fmt.code, f"refused: {exc}")
        return SourceProbe(
            True,
            fmt.code,
            f"OpenSlide vendor {vendor!r}; {VARIANT_MARKER}{variant_evidence(vendor, levels)}",
        )

    def open(
        self,
        source: ImageSource,
        *,
        scene: int | None = None,
        limits: ReadLimits | None = None,
        integrity: SourceIntegrity | None = None,
    ) -> OpenSlideImage:
        return OpenSlideImage(
            source,
            scene=scene,
            limits=limits or ReadLimits(),
            integrity=integrity,
            reader=self.component,
            backend=self.backend_component,
        )


def _float_property(props: Any, key: str) -> float | None:
    try:
        value = float(props[key])
    except (KeyError, TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


class OpenSlideImage(ClosableHandle):
    """One open slide (OpenSlide exposes a single image; scene 0)."""

    def __init__(
        self,
        source: ImageSource,
        *,
        scene: int | None,
        limits: ReadLimits,
        integrity: SourceIntegrity | None,
        reader: ComponentVersion,
        backend: ComponentVersion,
    ) -> None:
        if scene not in (None, 0):
            raise UnsupportedReadOperationError(f"scene {scene} does not exist (single image)")
        module = _backend_module()
        vendor = module.OpenSlide.detect_format(str(source.path))
        fmt = _TESTED_VENDORS.get(vendor) if vendor else None
        if fmt is None:
            raise UnsupportedReadOperationError(
                f"OpenSlide vendor {vendor!r} is not a tested format for this adapter"
            )
        self._limits = limits
        self._vendor = vendor
        check_structure(source.path, vendor)  # refuse before OpenSlide decodes anything
        try:
            self._slide = module.OpenSlide(str(source.path))
        except Exception as exc:
            raise CorruptImageError(f"cannot open {source.image_id} with OpenSlide: {exc}") from exc
        try:
            levels = check_structure(source.path, vendor, tuple(self._slide.level_dimensions))
            self._encodings = tuple(sorted({d.encoding for d in levels}))
            self._path = source.path
            # JPEG levels (generic TIFF, F-6; Aperio, C-F4): tile 0 was checked at open; every
            # other tile a region read decodes is checked before OpenSlide decodes it
            # (`_check_tile_colours`).
            self._colour_levels = {i: d for i, d in enumerate(levels) if d.compression == _JPEG}
            self._tile_tables: dict[int, tuple[Any, Any]] = {}
            self._checked_tiles: dict[int, set[int]] = {}
            self._description = self._describe(source, fmt, integrity, reader, backend)
        except DomainError:
            self.close()
            raise
        except Exception as exc:
            self.close()
            raise CorruptImageError(
                f"cannot read slide structure of {source.image_id}: {exc}"
            ) from exc

    def _release(self) -> None:
        self._slide.close()

    def _describe(
        self,
        source: ImageSource,
        fmt: ImageFormat,
        integrity: SourceIntegrity | None,
        reader: ComponentVersion,
        backend: ComponentVersion,
    ) -> ImageDescription:
        slide = self._slide
        width, height = (int(v) for v in slide.dimensions)
        levels = []
        # OpenSlide reports one downsample per level, the mean of the two axis ratios; on real
        # pyramids (CMU-1: 46000/2875 = 16.0 and 32914/2057 = 16.00097) the level's far edge then
        # maps beyond level 0 and in-level regions are refused. The domain model has one
        # downsample per level: the smaller axis ratio keeps every in-level region inside level
        # 0 (footprint error below one level pixel on the other axis). Reads still locate pixels
        # with OpenSlide's own downsample (`_native_downsamples`), so returned pixels are those
        # of the requested level coordinates.
        self._native_downsamples = tuple(float(ds) for ds in slide.level_downsamples)
        for i, (w, h) in enumerate(slide.level_dimensions):
            ds = 1.0 if i == 0 else min(width / int(w), height / int(h))
            levels.append(PyramidLevel(i, int(w), int(h), ds))
        props = slide.properties
        mpp_x, mpp_y = (
            _float_property(props, "openslide.mpp-x"),
            _float_property(props, "openslide.mpp-y"),
        )
        spacing = PixelSpacing(mpp_x, mpp_y) if mpp_x and mpp_y else None
        acquisition = tuple(
            (key, str(props[key]))
            for key in ("openslide.vendor", "openslide.objective-power")
            if key in props
        )
        generic = self._vendor == "generic-tiff"
        lo, hi = PLAUSIBLE_MPP
        if generic and spacing and not all(lo <= v <= hi for v in (spacing.x_um, spacing.y_um)):
            acquisition += (
                (
                    "tiff.resolution-ignored",
                    f"{spacing.x_um:g} x {spacing.y_um:g} µm/px outside the plausible "
                    f"whole-slide range {lo:g}-{hi:g} µm/px",
                ),
            )
            spacing = None
        if generic:  # Aperio descriptions are unchanged (they enter historical manifests)
            acquisition += (("tiff.level-encoding", ", ".join(self._encodings)),)
        asset = ImageAsset(
            image_id=source.image_id,
            modality=source.modality,
            image_format=fmt,
            spatial_reference=PyramidalGeometry(width, height, tuple(levels), spacing),
            channel_order=ChannelOrder.RGBA,
            source_checksum=integrity.token if integrity else None,
        )
        return ImageDescription(
            asset=asset,
            reader=reader,
            backend=backend,
            scene=0,
            scene_count=1,
            native_offset=None,
            pixel_type="RGBA8 (openslide-python)",
            dtype="uint8",
            samples_per_pixel=4,
            channel_count=4,
            z_planes=1,
            time_points=1,
            spacing_source=(
                None
                if spacing is None
                else GENERIC_SPACING_SOURCE
                if generic
                else "file:openslide.mpp-x/openslide.mpp-y (µm)"
            ),
            level_source="OpenSlide stored levels (level_dimensions, level_downsamples)",
            no_data=NoDataSemantics.BACKEND_TRANSPARENCY,
            decoder_transformations=(DECODE,),
            acquisition=acquisition,
            missing_metadata=() if spacing else ("physical_spacing",),
            integrity=integrity,
        )

    def describe(self) -> ImageDescription:
        self._require_open()
        return self._description

    def _check_tile_colours(self, request: RegionReadRequest) -> None:
        """Refuse a read whose tiles declare a colour space contradicting Photometric (OpenSlide
        would decode them with wrong colours, silently). Only the tiles this region covers are
        checked, once each; only their marker segments are read, never their pixels."""
        d = self._colour_levels.get(request.level)
        if d is None:
            return
        try:
            if request.level not in self._tile_tables:
                self._tile_tables[request.level] = tile_table(self._path, d)
            offsets, counts = self._tile_tables[request.level]
            checked = self._checked_tiles.setdefault(request.level, set())
            expected = PHOTOMETRIC_NAMES[d.photometric or 0]
            cols = range(
                request.x // d.tile_width, (request.x + request.width - 1) // d.tile_width + 1
            )
            rows = range(
                request.y // d.tile_length, (request.y + request.height - 1) // d.tile_length + 1
            )
            for r in rows:
                for c in cols:
                    i = r * d.tiles_across + c
                    if i in checked or not counts[i]:
                        continue  # empty tiles are sparse: no data, nothing decoded
                    where = f"{self._vendor} directory {d.index} tile {i}"
                    declared = tile_colour(self._path, offsets[i], counts[i], where)
                    if declared is not None and declared != expected:
                        raise UnsupportedReadOperationError(
                            f"{where}: JPEG tile declares {declared} but Photometric is "
                            f"{expected}; OpenSlide would decode wrong colours"
                        )
                    checked.add(i)
        except TiffStructureError as exc:
            raise CorruptImageError(f"{self._description.image_id}: {exc}") from None

    def read_region(self, request: RegionReadRequest) -> PixelRegion:
        self._require_open()
        d = self._description
        if request.scene not in (None, 0):
            raise UnsupportedReadOperationError(f"scene {request.scene} does not exist")
        for dim, value in (("z", request.z), ("t", request.t)):
            if value not in (None, 0):
                raise UnsupportedReadOperationError(f"{dim}={value} does not exist (single plane)")
        if request.channels is not None:
            raise UnsupportedReadOperationError(
                "channel subsets are not supported; regions return native RGBA"
            )
        geometry = d.geometry
        level0 = validate_region(geometry, request)
        self._limits.check(request.width, request.height)
        self._check_tile_colours(request)
        downsample = geometry.levels[request.level].downsample
        native = self._native_downsamples[request.level]
        location = (round(request.x * native), round(request.y * native))
        try:
            image = self._slide.read_region(
                location, request.level, (request.width, request.height)
            )
            pixels = np.asarray(image)
        except Exception as exc:
            raise CorruptImageError(f"OpenSlide decode failed for {d.image_id}: {exc}") from exc
        expected = (request.height, request.width, 4)
        if pixels.shape != expected or pixels.dtype != np.uint8:
            raise CorruptImageError(f"decoder returned {pixels.shape}, expected {expected}")
        mask = pixels[..., 3] > 0
        valid = ValidDataReport.from_fraction(
            NoDataSemantics.BACKEND_TRANSPARENCY, float(mask.mean()), mask, (ALPHA_LIMITATION,)
        )
        transformations: tuple[str, ...] = (
            (DECODE,) if request.level == 0 else (DECODE, DECODE_LEVEL)
        )
        if not native.is_integer():
            transformations += (DECODE_SUBPIXEL,)
        provenance = RegionReadProvenance(
            image_id=d.image_id,
            reader=d.reader,
            backend=d.backend,
            source_integrity=d.asset.source_checksum,
            scene=0,
            requested=request.level_rect(),
            returned=LevelRect(request.level, request.x, request.y, request.width, request.height),
            level0=level0,
            downsample=downsample,
            native_region=(location[0], location[1], request.width, request.height),
            shape=tuple(int(s) for s in pixels.shape),
            dtype="uint8",
            channel_order=ChannelOrder.RGBA,
            decoder_transformations=transformations,
            metadata_limitations=d.missing_metadata + valid.limitations,
            validity=valid.validity,
            acquired_fraction=valid.acquired_fraction,
        )
        return PixelRegion(pixels, provenance, valid)
