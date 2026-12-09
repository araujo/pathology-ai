"""OpenSlide reader adapter (optional extra `pathology-ai[openslide]`).

OpenSlide and openslide-python are LGPL-2.1. Only tested vendor formats are claimed, and within
them only tested pyramid layouts and level encodings (see
`.claude/architecture/003-reader-capability-matrix.md` and `010-format-compatibility.md`).
"""

from plugins.imaging.openslide.reader import (
    APERIO_SVS_FORMAT,
    GENERIC_TIFF_FORMAT,
    OpenSlideBackend,
    OpenSlideImage,
)

__all__ = ["APERIO_SVS_FORMAT", "GENERIC_TIFF_FORMAT", "OpenSlideBackend", "OpenSlideImage"]
