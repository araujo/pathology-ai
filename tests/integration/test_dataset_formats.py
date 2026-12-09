"""SPEC-010 Unit 001: `validate --check-files` against real readers. Generated CZI files always (no
patient data); the opt-in real fixtures F-CZI-01 and F-SVS-01 when configured."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from application.dataset_service import DatasetService, FormatSupport
from bootstrap import build_image_backends
from domain.dataset_contract import DatasetManifest
from domain.errors import DatasetContractError, DatasetFormatError
from infrastructure.dataset_sources import load_dataset
from infrastructure.format_support import FORMAT_SUPPORT, format_status
from infrastructure.wsi_inventory import sha256_file
from tests.dataset_support import write_dataset
from tests.imaging_support import (
    CZI_FIXTURE_ENV,
    CZI_FIXTURE_SHA256,
    CZI_FIXTURE_SIZE,
    SVS_FIXTURE_ENV,
    SVS_FIXTURE_SHA256,
    SVS_FIXTURE_SIZE,
    czi_module,
    fixture_path,
    solid,
    write_czi,
)


def service() -> DatasetService:
    return DatasetService(FORMAT_SUPPORT, build_image_backends(), lambda p: sha256_file(p)[0])


def dataset(tmp_path: Path, entries: list[tuple[str, str, str | None]]) -> DatasetManifest:
    rows = [
        {
            "slide_id": f"S{i}",
            "patient_id": f"P{i}",
            "root": "wsi",
            "path": path,
            "format": fmt,
            "sha256": sha or "",
            "label.outcome": "A",
        }
        for i, (path, fmt, sha) in enumerate(entries)
    ]
    return load_dataset(write_dataset(tmp_path / "ds", rows))


def generated_czi(root: Path, name: str = "a.czi") -> Path:
    czi_module()
    root.mkdir(parents=True, exist_ok=True)
    return write_czi(root / name, [(0, 0, solid(32, 32, (10, 120, 230)))])


def test_generated_czi_passes_content_and_checksum_checks(tmp_path: Path) -> None:
    path = generated_czi(tmp_path / "wsi")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    d = dataset(tmp_path, [("a.czi", "zeiss-czi", sha)])
    (check,) = service().check_files(d, {"wsi": tmp_path / "wsi"}, verify_checksums=True)
    assert check.detected_format == "zeiss-czi" and check.reader_available
    assert check.checksum == "verified" and check.problems == ()


def test_declared_format_must_match_the_content(tmp_path: Path) -> None:
    generated_czi(tmp_path / "wsi")
    d = dataset(tmp_path, [("a.czi", "aperio-svs", None)])
    with pytest.raises(DatasetFormatError, match="content detected as zeiss-czi"):
        service().check_files(d, {"wsi": tmp_path / "wsi"})


def test_unrecognised_content_reports_the_declared_format_status(tmp_path: Path) -> None:
    (tmp_path / "wsi").mkdir()
    (tmp_path / "wsi" / "slide.ndpi").write_bytes(b"II*\x00not really a pyramid")
    # generic-tiff was the example until SPEC-010 Unit 010-003 made it UNVERIFIED (extractable).
    d = dataset(tmp_path, [("slide.ndpi", "hamamatsu-ndpi", None)])
    with pytest.raises(DatasetFormatError, match="hamamatsu-ndpi is unsupported"):
        service().check_files(d, {"wsi": tmp_path / "wsi"})
    assert format_status("hamamatsu-ndpi").support is FormatSupport.UNSUPPORTED
    assert format_status("dicom-wsi").support is FormatSupport.OUT_OF_SCOPE


def test_missing_files_checksum_mismatch_and_root_escape(tmp_path: Path) -> None:
    generated_czi(tmp_path / "wsi")
    d = dataset(tmp_path, [("a.czi", "zeiss-czi", "0" * 64), ("missing.czi", "zeiss-czi", None)])
    with pytest.raises(DatasetFormatError) as exc:
        service().check_files(d, {"wsi": tmp_path / "wsi"}, verify_checksums=True)
    assert "SHA-256 differs" in str(exc.value) and "file not found" in str(exc.value)
    outside = generated_czi(tmp_path / "outside", "b.czi")
    (tmp_path / "wsi" / "link.czi").symlink_to(outside)
    d = dataset(tmp_path / "x", [("link.czi", "zeiss-czi", None)])
    with pytest.raises(DatasetContractError, match="outside root"):
        service().check_files(d, {"wsi": tmp_path / "wsi"})
    with pytest.raises(DatasetContractError, match="not bound"):
        service().check_files(d, {})


def test_real_czi_fixture(tmp_path: Path) -> None:
    path = fixture_path(CZI_FIXTURE_ENV, CZI_FIXTURE_SIZE, CZI_FIXTURE_SHA256)
    czi_module()
    d = dataset(tmp_path, [(path.name, "zeiss-czi", CZI_FIXTURE_SHA256)])
    (check,) = service().check_files(d, {"wsi": path.parent}, verify_checksums=True)
    assert check.detected_format == "zeiss-czi" and check.checksum == "verified"


def test_real_svs_fixture(tmp_path: Path) -> None:
    path = fixture_path(SVS_FIXTURE_ENV, SVS_FIXTURE_SIZE, SVS_FIXTURE_SHA256)
    pytest.importorskip("openslide", reason="optional extra pathology-ai[openslide]")
    d = dataset(tmp_path, [(path.name, "aperio-svs", SVS_FIXTURE_SHA256)])
    (check,) = service().check_files(d, {"wsi": path.parent}, verify_checksums=True)
    assert check.detected_format == "aperio-svs" and check.checksum == "verified"
