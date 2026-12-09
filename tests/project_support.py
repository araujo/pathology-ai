"""SYNTHETIC research projects for SPEC-010 Unit 002 tests and examples.

Everything here is invented: generated CZI slides (a coloured, noisy "tissue" square on a light
background; the colour carries the class signal), invented patients and labels, and a seeded
random-weight `torch-fixture` checkpoint. Nothing describes a real cohort, tissue or disease, and
nothing is downloaded. Results are engineering evidence only.

`materialize(example, target)` copies a checked-in example project
(`projects/research-examples/<name>/research-project.yaml`) and generates its dataset, slides and
checkpoint beside it; the generated checkpoint digest replaces `@FIXTURE_SHA256@`.

    uv run python -m tests.project_support projects/research-examples/synthetic-binary /tmp/x

`image_format` (SPEC-010 Unit 010-003) writes the same slides as SYNTHETIC 3-level pyramids at
0.25 µm/px instead: `generic-tiff` (JPEG/YCbCr levels) or `aperio-svs` (Aperio layout, JPEG/RGB
levels). Level 1 (0.5 µm/px) holds exactly the CZI slide's pixels, so the examples' pipeline
(target 0.5 µm/px) sees the same content; JPEG adds small coding differences.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from tests.dataset_support import PROVENANCE
from tests.imaging_support import write_czi

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = REPO_ROOT / "projects" / "research-examples"
SHA_TOKEN = "@FIXTURE_SHA256@"
SLIDE_PX = 384
TISSUE_PX = 256
OFFSET = 64
# BGR colour of each raw label value (the class signal the encoder sees).
COLOURS = {
    "neg": (200, 150, 230),
    "pos": (150, 60, 120),
    "equivocal": (170, 110, 180),
    "adeno": (210, 120, 200),
    "squamous": (140, 80, 150),
    "normal": (190, 190, 120),
}


def slide_pixels(colour: tuple[int, int, int], seed: int) -> Any:
    rng = np.random.default_rng(seed)
    img = np.full((SLIDE_PX, SLIDE_PX, 3), 242, dtype=np.int16)
    jitter = rng.integers(-12, 13, size=3)
    tissue = np.array(colour, dtype=np.int16) + jitter
    noise = rng.integers(-25, 26, size=(TISSUE_PX, TISSUE_PX, 3))
    img[OFFSET : OFFSET + TISSUE_PX, OFFSET : OFFSET + TISSUE_PX] = tissue + noise
    return np.clip(img, 0, 255).astype(np.uint8)


# Format code -> (file extension, tests.tiff_support variant); zeiss-czi is written by write_czi.
TIFF_FORMATS = {"generic-tiff": ("tif", "generic-jpeg-ycbcr"), "aperio-svs": ("svs", "aperio-jpeg")}


def write_slide(path: Path, bgr: Any, image_format: str) -> None:
    """One generated slide in `image_format`; `bgr` is the CZI (Bgr24) pixel array."""
    if image_format == "zeiss-czi":
        write_czi(path, [(0, 0, bgr)], spacing_um=0.5)
        return
    from tests.tiff_support import write_variant

    rgb = np.ascontiguousarray(bgr[..., ::-1])
    level0 = rgb.repeat(2, axis=0).repeat(2, axis=1)  # 0.25 µm/px; level 1 == rgb
    write_variant(path, TIFF_FORMATS[image_format][1], level0, mpp=0.25)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class SlideSpec:
    slide_id: str
    patient_id: str
    raw: str  # raw label value ("" = missing)
    tissue: str
    official: str | None = None


def write_dataset(
    directory: Path,
    slides: Sequence[SlideSpec],
    *,
    dataset_id: str,
    field: str,
    patient_identity: str = "declared",
    official: Mapping[str, str] | None = None,
    seed: int = 0,
    images: Path | None = None,
    image_format: str = "zeiss-czi",
) -> Path:
    """`dataset.yaml` + `slides.csv` (pinned) and one generated slide per slide under `images`
    (CZI by default; see `TIFF_FORMATS`)."""
    directory.mkdir(parents=True, exist_ok=True)
    images = images or directory / "images"
    images.mkdir(parents=True, exist_ok=True)
    header = ["slide_id", "root", "path", "format", "sha256", "tissue", f"label.{field}"]
    if patient_identity == "declared":
        header.insert(1, "patient_id")
    if official is not None:
        header.append("official_partition")
    lines = [",".join(header)]
    for i, s in enumerate(slides):
        ext = TIFF_FORMATS[image_format][0] if image_format != "zeiss-czi" else "czi"
        path = images / f"{s.slide_id}.{ext}"
        if not path.exists():
            colour = COLOURS[s.raw] if s.raw else (180, 140, 200)
            write_slide(path, slide_pixels(colour, seed * 1000 + i), image_format)
        row = {
            "slide_id": s.slide_id,
            "patient_id": s.patient_id,
            "root": "wsi",
            "path": path.name,
            "format": image_format,
            "sha256": sha256(path),
            "tissue": s.tissue,
            f"label.{field}": s.raw,
            "official_partition": s.official or "",
        }
        lines.append(",".join(row[h] for h in header))
    table = directory / "slides.csv"
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    doc: dict[str, Any] = {
        "schema": "pathology-ai.dataset/1",
        "dataset_id": dataset_id,
        "version": "1",
        "display_name": f"SYNTHETIC {dataset_id} (generated slides, invented labels)",
        "provenance": dict(PROVENANCE),
        "roots": ["wsi"],
        "slides": "slides.csv",
        "slides_sha256": sha256(table),
        "label_fields": {field: {"kind": "categorical", "level": "slide"}},
        "patient_identity": patient_identity,
        "image_id_rule": "namespaced@1",
        "limitations": ["synthetic dataset: generated images and invented labels"],
    }
    if official is not None:
        doc["official_split"] = {"partitions": dict(official)}
    (directory / "dataset.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), "utf-8")
    return directory


def binary_slides() -> list[SlideSpec]:
    """12 patients x 2 slides; patients 9-11 form the official test partition. One official test
    slide has a missing label and one an excluded value (R-2 accounting is exercised)."""
    out = []
    for p in range(12):
        raw = "pos" if p % 2 else "neg"
        for k in range(2):
            out.append(
                SlideSpec(f"BR-{p:02d}-{k}", f"P{p:02d}", raw, "breast", "te" if p >= 9 else "tr")
            )
    out[19] = SlideSpec("BR-09-1", "P09", "", "breast", "te")
    out[21] = SlideSpec("BR-10-1", "P10", "equivocal", "breast", "te")
    out.append(SlideSpec("LU-99-0", "P99", "neg", "lung", "tr"))  # outside the breast filter
    return out


def multiclass_slides() -> list[SlideSpec]:
    """24 slides, no patient ids (slide_is_patient), three classes, no official split."""
    raws = ("adeno", "squamous", "normal")
    return [SlideSpec(f"LU-{i:02d}", f"LU-{i:02d}", raws[i % 3], "lung") for i in range(24)]


def write_checkpoint(path: Path) -> str:
    from plugins.models.fixture import write_fixture_checkpoint

    path.parent.mkdir(parents=True, exist_ok=True)
    return write_fixture_checkpoint(path)


def materialize(example: Path, target: Path, *, image_format: str = "zeiss-czi") -> Path:
    """Copy an example project to `target` and generate its synthetic inputs."""
    target.mkdir(parents=True, exist_ok=True)
    doc = yaml.safe_load((example / "research-project.yaml").read_text(encoding="utf-8"))
    name = doc["project"]["id"]
    sha = write_checkpoint(target / "fixture" / "torch-fixture.pt")
    if name == "synthetic-binary":
        write_dataset(
            target / "dataset",
            binary_slides(),
            dataset_id="synthetic-breast",
            field="her2",
            official={"tr": "train", "te": "test"},
            seed=1,
            images=target / "wsi",
            image_format=image_format,
        )
    else:
        write_dataset(
            target / "dataset",
            multiclass_slides(),
            dataset_id="synthetic-lung",
            field="subtype",
            patient_identity="slide_is_patient",
            seed=2,
            images=target / "wsi",
            image_format=image_format,
        )
    text = (example / "research-project.yaml").read_text(encoding="utf-8")
    (target / "research-project.yaml").write_text(text.replace(SHA_TOKEN, sha), "utf-8")
    return target


def edit(project: Path, change: Any) -> Path:
    """Apply `change(doc)` to the project's YAML document and write it back."""
    path = project / "research-project.yaml"
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    change(doc)
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return project


def variant(shared: Path, where: Path, change: Any = None) -> Path:
    """A project file whose dataset, WSI root and checkpoint are those of the materialized
    project `shared`, reached through relative paths (nothing is copied)."""
    import os

    where.mkdir(parents=True, exist_ok=True)
    (where / "research-project.yaml").write_bytes((shared / "research-project.yaml").read_bytes())

    def rel(name: str) -> str:
        return os.path.relpath(shared / name, where)

    def relocate(doc: Any) -> None:
        doc["dataset"]["path"] = rel("dataset")
        doc["dataset"]["roots"] = {"wsi": rel("wsi")}
        doc["extraction"]["encoder"]["checkpoint"]["path"] = rel("fixture/torch-fixture.pt")
        if change is not None:
            change(doc)

    return edit(where, relocate)


def run(*argv: str) -> tuple[int, dict[str, Any] | str]:
    """`pathology-ai-project ARGV` in this process: (exit code, JSON output or stderr)."""
    import contextlib
    import io
    import json

    from cli import project_main

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = project_main(list(argv))
        except SystemExit as exc:
            code = int(exc.code or 0)
    return (code, json.loads(out.getvalue())) if code == 0 else (code, err.getvalue())


def tree(root: Path) -> dict[str, tuple[str, int]]:
    """Every file below `root` (symlinks not followed): SHA-256 and mtime, to prove a tree was
    not written."""
    out = {}
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and not path.is_symlink():
            out[path.relative_to(root).as_posix()] = (sha256(path), path.stat().st_mtime_ns)
    return out


def copy_tree(source: Path, target: Path) -> Path:
    shutil.copytree(source, target, symlinks=True)
    return target


if __name__ == "__main__":
    print(materialize(Path(sys.argv[1]), Path(sys.argv[2])))
