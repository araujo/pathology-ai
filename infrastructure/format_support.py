"""Image format codes a dataset may declare, and their reader support status (SPEC-010 Unit 001).

The statuses mirror the reader capability matrix (`.claude/architecture/003-reader-capability-
matrix.md`) and report 010 §7. A format is `supported` only when a real fixture has been tested in
this repository; extending the list is a reader change (Unit 010-003), never a dataset option.
The core (`domain`, `application`) knows no format by name: this table is injected.
"""

from __future__ import annotations

from types import MappingProxyType

from application.dataset_service import FormatStatus, FormatSupport
from domain.errors import DatasetFormatError

_UNSUPPORTED = "no reader supports it; extending the reader allow-list needs a tested fixture"

FORMAT_SUPPORT = MappingProxyType(
    {
        "aperio-svs": FormatStatus(
            FormatSupport.SUPPORTED,
            "openslide (vendor aperio): single-level JPEG tested (F-SVS-01); multi-level and "
            "JPEG 2000 SVS are UNVERIFIED",
        ),
        "dicom-wsi": FormatStatus(
            FormatSupport.OUT_OF_SCOPE, "DICOM WSI is out of scope (SPEC-003)"
        ),
        "generic-tiff": FormatStatus(
            FormatSupport.UNSUPPORTED,
            "OpenSlide vendor generic-tiff is not allow-listed (SPEC-010 Unit 010-003)",
        ),
        "hamamatsu-ndpi": FormatStatus(FormatSupport.UNSUPPORTED, _UNSUPPORTED),
        "leica-scn": FormatStatus(FormatSupport.UNSUPPORTED, _UNSUPPORTED),
        "mirax": FormatStatus(FormatSupport.UNSUPPORTED, _UNSUPPORTED),
        "ome-tiff": FormatStatus(FormatSupport.UNSUPPORTED, _UNSUPPORTED),
        "philips-tiff": FormatStatus(FormatSupport.UNSUPPORTED, _UNSUPPORTED),
        "ventana-bif": FormatStatus(FormatSupport.UNSUPPORTED, _UNSUPPORTED),
        "zeiss-czi": FormatStatus(
            FormatSupport.SUPPORTED,
            "czi-pylibczirw: single plane, Bgr24 (F-CZI-01, generated CZI)",
        ),
    }
)


def format_status(code: str) -> FormatStatus:
    try:
        return FORMAT_SUPPORT[code]
    except KeyError:
        raise DatasetFormatError(
            f"unknown image format {code!r} (known: {', '.join(sorted(FORMAT_SUPPORT))})"
        ) from None


def require_known(code: str) -> str:
    format_status(code)
    return code
