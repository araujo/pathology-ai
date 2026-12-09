"""SPEC-010 Unit 010-003 (TASK-010-003-B §7): the REAL format fixtures through the canonical dataset
contract and a research project: `pathology-ai-dataset validate --check-files --verify-checksums`,
`pathology-ai-project init / validate --verify-checksums / plan / extract`.

ENGINEERING ONLY: OpenSlide test slides with invented labels and the random-weight `torch-fixture`
encoder; no training, no metric. Extraction is bounded: patches are planned in pixels at stored
level 2 of each slide (CMU-1: 1/16, JP2K-33003-1: 1/8, the generic TIFF: 1/4), because the generic
TIFF has no usable spacing. Opt-in: needs F-SVS-02, F-SVS-03, F-SVS-04 and F-TIFF-01 in one
directory tree (the dataset root); otherwise BLOCKED BY FIXTURE.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
import yaml

pytest.importorskip("openslide", reason="optional extra pathology-ai[openslide]")
pytest.importorskip("torch", reason="optional extra pathology-ai[embedding]")

from cli import dataset_main  # noqa: E402
from tests.dataset_support import write_dataset  # noqa: E402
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
)
from tests.project_support import EXAMPLES, run, write_checkpoint  # noqa: E402

pytestmark = pytest.mark.filterwarnings("error")
ROOT_VAR = "PATHOLOGY_AI_TEST_REAL_FIXTURE_ROOT"
FIXTURES = {  # slide id -> (env, size, publisher sha256, format code)
    "cmu1": (SVS_MULTILEVEL_FIXTURE_ENV, SVS_MULTILEVEL_FIXTURE_SIZE,
             SVS_MULTILEVEL_FIXTURE_SHA256, "aperio-svs"),
    "cmu1-jp2k": (SVS_JP2K_FIXTURE_ENV, SVS_JP2K_FIXTURE_SIZE, SVS_JP2K_FIXTURE_SHA256,
                  "aperio-svs"),
    "aorta-jp2k": (SVS_JP2K_YCBCR_FIXTURE_ENV, SVS_JP2K_YCBCR_FIXTURE_SIZE,
                   SVS_JP2K_YCBCR_FIXTURE_SHA256, "aperio-svs"),
    "cmu1-tiff": (TIFF_FIXTURE_ENV, TIFF_FIXTURE_SIZE, TIFF_FIXTURE_SHA256, "generic-tiff"),
}  # fmt: skip


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Any:
    missing = [env for env, *_ in FIXTURES.values() if not os.environ.get(env)]
    if missing:
        pytest.skip(f"BLOCKED BY FIXTURE: set {', '.join(missing)}")
    paths = {sid: fixture_path(env, size, sha) for sid, (env, size, sha, _) in FIXTURES.items()}
    root = Path(os.path.commonpath([p.parent for p in paths.values()]))
    proj = tmp_path_factory.mktemp("real-formats")
    rows = [
        {"slide_id": sid, "patient_id": f"P{i}", "root": "wsi",
         "path": paths[sid].relative_to(root).as_posix(), "format": FIXTURES[sid][3],
         "sha256": FIXTURES[sid][2], "tissue": "mixed", "label.demo": "AB"[i % 2],
         "official_partition": "te" if i == 3 else "tr"}
        for i, sid in enumerate(FIXTURES)
    ]  # fmt: skip
    write_dataset(
        proj / "dataset",
        rows,
        label_fields={"demo": {"kind": "categorical", "level": "slide"}},
        official={"tr": "train", "te": "test"},
        dataset_id="openslide-real-fixtures",
        image_id_rule="namespaced@1",
        limitations=["engineering fixtures: OpenSlide test slides, invented labels"],
    )
    doc = yaml.safe_load((EXAMPLES / "synthetic-binary" / "research-project.yaml").read_text())
    doc["project"].update(id="real-format-fixtures", display_name="Real formats (engineering)")
    doc["dataset"]["roots"] = {"wsi": f"${{{ROOT_VAR}}}"}
    doc["task"]["id"] = "demo-label"
    doc["labels"] = {"field": "demo", "mapping": {"A": "negative", "B": "positive"},
                     "exclude_values": [], "missing_label": "exclude",
                     "patient_label_inheritance": "forbid"}  # fmt: skip
    doc.pop("filters")
    doc["split"]["validation_fraction"] = 0.34
    doc["extraction"]["encoder"]["checkpoint"]["sha256"] = write_checkpoint(
        proj / "fixture" / "torch-fixture.pt"
    )
    doc["extraction"]["overrides"] = [
        {"stage": "plan", "key": "level", "value": 2},
        {"stage": "plan", "key": "target_spacing_um", "value": 0.0},
    ]
    doc["provenance"]["description"] = "Engineering: real OpenSlide test slides, bounded."
    (proj / "research-project.yaml").write_text(yaml.safe_dump(doc, sort_keys=False), "utf-8")
    os.environ[ROOT_VAR] = str(root)
    out: dict[str, Any] = {"project": proj, "root": root}
    try:
        for cmd in (["init"], ["validate", "--verify-checksums"], ["plan"], ["extract"]):
            code, body = run(cmd[0], "--project", str(proj), *cmd[1:])
            assert code == 0, (cmd, body)
            out[cmd[0]] = body
        yield out
    finally:
        os.environ.pop(ROOT_VAR, None)


def test_the_dataset_cli_verifies_and_classifies_the_real_files(
    project: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    args = ["validate", "--dataset", str(project["project"] / "dataset"),
            "--root", f"wsi={project['root']}", "--check-files", "--verify-checksums"]  # fmt: skip
    assert dataset_main(args) == 0
    files = json.loads(capsys.readouterr().out)["files"]
    assert files["checksums"] == {"verified": 4}
    assert files["detected_formats"] == {"aperio-svs": 3, "generic-tiff": 1}
    assert all("real-fixture validated" in v for v in files["variants"])
    assert any("F-TIFF-01; physical spacing: synthetic only" in v for v in files["variants"])


def test_project_validation_plan_and_bounded_extraction(project: Any) -> None:
    v = project["validate"]
    assert v["file_checks"] == {"verified": 4} and not v["extraction_blockers"]
    assert sum(v["file_variants"].values()) == 4
    assert v["execution_status"] == "engineering"
    ex = project["extract"]
    assert ex["slides"] == 4 and ex["stores"] == {"created": 4}
    index = json.loads((project["project"] / ex["index"]).read_text("utf-8"))["body"]
    assert index["encoder"] == "torch-fixture" and index["encoder_synthetic"]
    rows = {s["slide_id"]: s["rows"] for s in index["slides"]}
    assert all(n > 0 for n in rows.values())
    # The same scan as JPEG and as its JPEG 2000 export plans the same patches at level 2.
    assert rows["cmu1"] == rows["cmu1-jp2k"]
