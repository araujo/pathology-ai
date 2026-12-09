"""C-F3 (TASK-010-004 §2) and A17: format detection, engineering extraction and scientific
eligibility are distinct.

* `generic-tiff` is extractable (`unverified`) for an engineering project; every status and
  report of a project whose eligible slides use it says why it is engineering evidence.
* A research project refuses, at `extract` and again at `train`, an unverified format and any
  file whose content variant lacks unqualified real-fixture evidence (here: single-level Aperio
  JPEG 2000, synthetic only). Files are probed (structure), never decoded, for this check.
* A variant validated on a real fixture is eligible even in a generated file (the evidence is
  about the variant the adapter reads, not about the file).

SYNTHETIC slides and the random-weight `torch-fixture` encoder: engineering evidence only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("openslide", reason="optional extra pathology-ai[openslide]")
pytest.importorskip("torch", reason="optional extra pathology-ai[embedding]")
pytest.importorskip("PIL", reason="installed with the openslide extra")

import tests.project_support as project_support  # noqa: E402
from cli import PROJECT_EXIT_REFUSED  # noqa: E402
from tests.project_support import EXAMPLES, edit, materialize, run  # noqa: E402
from tests.tiff_support import write_variant  # noqa: E402

pytestmark = pytest.mark.filterwarnings("error")


def _research(d: dict[str, Any]) -> None:
    d["project"]["intended_use"] = "research"


def _single_level_jp2k(path: Path, bgr: Any, image_format: str) -> None:
    assert image_format == "aperio-svs"
    rgb = np.ascontiguousarray(bgr[..., ::-1])
    write_variant(path, "aperio-j2k-rgb", rgb, levels=1, mpp=0.5)


def _steps(project: Path, *stages: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for stage in stages:
        code, body = run(stage, "--project", str(project))
        assert code == 0, f"{stage}: {body}"
        assert isinstance(body, dict)
        out[stage] = body
    return out


def test_an_unverified_format_is_engineering_only(tmp_path: Path) -> None:
    engineering = materialize(EXAMPLES / "synthetic-binary", tmp_path / "eng",
                              image_format="generic-tiff")  # fmt: skip
    r = _steps(engineering, "init", "validate", "extract", "train", "evaluate", "report")
    note = "in format generic-tiff, which is unverified: engineering extraction only"
    assert any(note in reason for reason in r["validate"]["status_reasons"])
    assert r["report"]["execution_status"] == "engineering"

    research = edit(materialize(EXAMPLES / "synthetic-binary", tmp_path / "res",
                                image_format="generic-tiff"), _research)  # fmt: skip
    assert run("init", "--project", str(research))[0] == 0
    code, body = run("validate", "--project", str(research))
    assert code == 0 and isinstance(body, dict)
    assert body["execution_status"] == "engineering"  # visible before anything runs
    code, err = run("extract", "--project", str(research))
    assert code == PROJECT_EXIT_REFUSED
    assert "refuses inputs without real-fixture evidence" in str(err)
    assert "generic-tiff, which is unverified" in str(err)
    assert not list((research / "artifacts" / "stores").glob("pai-*")) + list(
        (research / "artifacts" / "stores").glob("emb-*")
    )


def test_a_synthetic_only_variant_is_refused_by_the_research_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(project_support, "write_slide", _single_level_jp2k)
    research = edit(materialize(EXAMPLES / "synthetic-multiclass", tmp_path / "res",
                                image_format="aperio-svs"), _research)  # fmt: skip
    assert run("init", "--project", str(research))[0] == 0
    code, body = run("validate", "--project", str(research), "--check-files")
    assert code == 0 and isinstance(body, dict)
    assert all("1-level: synthetic only" in v for v in body["file_variants"])
    code, err = run("extract", "--project", str(research))
    assert code == PROJECT_EXIT_REFUSED
    assert "variant Aperio JPEG 2000 RGB/RGB, 1-level: synthetic only" in str(err)
    # the same inputs as an engineering project: extracted, labelled engineering
    edit(research, lambda d: d["project"].update(intended_use="engineering"))
    r = _steps(research, "extract")
    assert r["extract"]["stores"] == {"created": r["extract"]["slides"]}


def test_engineering_extractions_cannot_be_trained_as_research(tmp_path: Path) -> None:
    """An extraction index made by an engineering run is not re-labelled scientific by
    editing `intended_use`: `train` re-applies the research gate before training."""
    project = materialize(EXAMPLES / "synthetic-binary", tmp_path / "p",
                          image_format="generic-tiff")  # fmt: skip
    _steps(project, "init", "extract")
    edit(project, _research)
    code, err = run("train", "--project", str(project))
    assert code == PROJECT_EXIT_REFUSED and "generic-tiff, which is unverified" in str(err)
    assert not list((project / "artifacts" / "checkpoints").iterdir())


def test_a_real_fixture_variant_passes_the_research_gate(tmp_path: Path) -> None:
    """Generated Aperio JPEG/RGB 3-level slides are the variant F-SVS-02 validated: the gate
    passes; the status is still engineering because the encoder is a synthetic fixture."""
    research = edit(materialize(EXAMPLES / "synthetic-multiclass", tmp_path / "res",
                                image_format="aperio-svs"), _research)  # fmt: skip
    r = _steps(research, "init", "extract", "train")
    assert r["extract"]["stores"] == {"created": r["extract"]["slides"]}
    reasons = r["train"]["status_reasons"]
    assert r["train"]["execution_status"] == "engineering"
    assert [x for x in reasons if "synthetic fixture" in x] and not [
        x for x in reasons if "format" in x
    ]
