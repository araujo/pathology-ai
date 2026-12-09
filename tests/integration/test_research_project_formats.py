"""SPEC-010 Unit 010-003 (A9): the new reader capabilities through the existing contracts.

Two independent SYNTHETIC CPU projects, unchanged example project files, different image
formats: the binary example over generic pyramidal TIFF (JPEG/YCbCr levels) and the multiclass
example over Aperio-layout SVS (JPEG/RGB levels), each a 3-level pyramid at 0.25 µm/px whose
level 1 (0.5 µm/px) carries the same pixels as the CZI examples. Through `pathology-ai-dataset
validate --check-files --verify-checksums` and `pathology-ai-project init … report`: dataset
contract, project validation and planning, preprocessing and patch extraction, the
`torch-fixture` encoder, the embedding store, MIL training and evaluation. Engineering evidence
only: generated slides, invented labels, random-weight encoder.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

pytest.importorskip("openslide", reason="optional extra pathology-ai[openslide]")
pytest.importorskip("torch", reason="optional extra pathology-ai[embedding]")
pytest.importorskip("PIL", reason="installed with the openslide extra")

from cli import dataset_main  # noqa: E402
from domain.errors import ProjectProvenanceError  # noqa: E402
from domain.research_project import ExtractionIndex  # noqa: E402
from infrastructure.mil_artifacts import read_document  # noqa: E402
from tests.project_support import EXAMPLES, SHA_TOKEN, materialize, run, tree  # noqa: E402

pytestmark = pytest.mark.filterwarnings("error")
FORMATS = {"binary": "generic-tiff", "multiclass": "aperio-svs"}
COMMANDS = ("init", "validate", "plan", "extract", "train", "evaluate", "report")


@pytest.fixture(scope="module")
def ran(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("formats")
    out: dict[str, Any] = {}
    for name, fmt in FORMATS.items():
        project = materialize(EXAMPLES / f"synthetic-{name}", root / name, image_format=fmt)
        steps = {}
        for command in COMMANDS:
            code, body = run(command, "--project", str(project))
            assert code == 0, f"{name} {command}: {body}"
            steps[command] = body
        out[name] = (project, steps)
    return out


@pytest.mark.parametrize("name", sorted(FORMATS))
def test_dataset_cli_detects_and_verifies_the_new_formats(
    ran: dict[str, Any], name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    project, _ = ran[name]
    capsys.readouterr()
    args = ["validate", "--dataset", str(project / "dataset"), "--root", f"wsi={project / 'wsi'}"]
    assert dataset_main([*args, "--check-files", "--verify-checksums"]) == 0
    assert FORMATS[name] in capsys.readouterr().out
    code, body = run("validate", "--project", str(project), "--verify-checksums")
    assert code == 0 and isinstance(body, dict)
    assert set(body["file_checks"]) == {"verified"} and not body["extraction_blockers"]


@pytest.mark.parametrize("name", sorted(FORMATS))
def test_projects_over_the_new_formats_run_end_to_end(ran: dict[str, Any], name: str) -> None:
    project, r = ran[name]
    slides = (project / "dataset" / "slides.csv").read_text("utf-8")
    assert slides.count(f",{FORMATS[name]},") == r["validate"]["bound"]["status"]["eligible"] + (
        3 if name == "binary" else 0
    )
    index = read_document(ExtractionIndex, project / r["extract"]["index"], ProjectProvenanceError)
    assert index.encoder_synthetic and len(index.slides) == r["extract"]["slides"]
    assert r["extract"]["stores"] == {"created": len(index.slides)}
    assert r["train"]["epochs_run"] > 0 and r["evaluate"]["partitions"]["test"]["slides"] > 0
    assert r["report"]["execution_status"] == "engineering"
    assert r["plan"]["next"] == "extract"


def test_the_two_projects_are_independent(ran: dict[str, Any]) -> None:
    """Different formats, datasets, tasks and artifact roots; rerunning one changes nothing in
    the other; the extraction identity differs (different dataset and pipeline inputs)."""
    (a, ra), (b, rb) = ran["binary"], ran["multiclass"]
    assert ra["validate"]["extraction_id"] != rb["validate"]["extraction_id"]
    before = tree(b / "artifacts")
    for command in ("extract", "train", "evaluate", "report"):
        assert run(command, "--project", str(a))[0] == 0
    assert tree(b / "artifacts") == before


def test_format_is_not_part_of_the_scientific_configuration(ran: dict[str, Any]) -> None:
    """The project files are the unchanged examples: only the dataset (its slide table and
    image bytes) differs from the CZI materialization, so the configuration semantics hold."""
    for name in FORMATS:
        project, r = ran[name]
        text = (project / "research-project.yaml").read_text("utf-8")
        example = (EXAMPLES / f"synthetic-{name}" / "research-project.yaml").read_text("utf-8")
        assert re.sub("[0-9a-f]{64}", SHA_TOKEN, text) == example  # only the digest differs
        summary = json.dumps(r["validate"]["extraction"])
        assert "wsi-patch-embedding-fixture@1.0.0" in summary
