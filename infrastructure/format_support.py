"""Image format codes a dataset may declare, and their reader support status (SPEC-010 Unit 001).

The statuses mirror the reader capability matrix (`.claude/architecture/003-reader-capability-
matrix.md`) and `.claude/architecture/010-format-compatibility.md`. A format is `supported` only
when a real fixture has been tested in this repository (D-5); `unverified` means an adapter claims
it with synthetic conformance only. Within a format the adapter refuses every untested variant
(layout, encoding, pixel type). Extending the list is a reader change, never a dataset option.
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
            "openslide (vendor aperio): real-fixture validated variants: JPEG/RGB single-level "
            "(F-SVS-01) and multi-level (F-SVS-02), JPEG 2000 33005 (F-SVS-03) and 33003 "
            "(F-SVS-04) multi-level; other level encodings are refused; validation reports each "
            "file's variant and its evidence",
        ),
        "dicom-wsi": FormatStatus(
            FormatSupport.OUT_OF_SCOPE, "DICOM WSI is out of scope (SPEC-003)"
        ),
        "generic-tiff": FormatStatus(
            FormatSupport.UNVERIFIED,
            "openslide (vendor generic-tiff): JPEG/YCbCr multi-level real-fixture validated "
            "except physical spacing (F-TIFF-01 carries placeholder resolution tags); none, "
            "Adobe deflate and JPEG/RGB synthetic only; implausible resolution is reported as "
            "unknown spacing; OME-TIFF, SubIFD pyramids and other encodings are refused",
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
