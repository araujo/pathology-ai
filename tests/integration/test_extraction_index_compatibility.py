"""C-I1 (TASK-010-004-C): a project's own extraction index written before the Unit 010-003 reader
correction is never reused as-is.

The index (`pathology-ai.project-extraction/1`) is located by the extraction id and the eligible
slides, neither of which names reader semantics (`ADAPTER_VERSION` was not changed, C-F2). Every
command that reuses it (extract, train, evaluate, report) therefore re-derives each slide's store
identity with the current reader, plan and patch manifest and accepts the index only if every
slide derives exactly the store it names, already finalized; the store is then reused through the
verified reuse path, never re-encoded. `plan` only reads the index.

Historical artifacts are produced by emulating the 2b592ef adapter (C-F2) on a pyramid whose
level ratios differ per axis. Nothing historical is deleted, rewritten or migrated by the
framework: the researcher moves the index aside to re-extract.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("openslide", reason="optional extra pathology-ai[openslide]")
pytest.importorskip("torch", reason="optional extra pathology-ai[embedding]")
pytest.importorskip("PIL", reason="installed with the openslide extra")

import tests.project_support as project_support  # noqa: E402
from plugins.models.torch_runtime import TorchEncoder  # noqa: E402
from tests.integration.test_reader_identity_compatibility import (  # noqa: E402
    _historical_adapter,
    _odd_slide,
)
from tests.project_support import EXAMPLES, edit, materialize, run, tree  # noqa: E402

pytestmark = pytest.mark.filterwarnings("error")
EXTRACT = ("init", "validate", "plan", "extract")
TRAIN = (*EXTRACT, "train")


def _project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stages: tuple[str, ...],
             *, historical: bool) -> Path:  # fmt: skip
    monkeypatch.setattr(project_support, "write_slide", _odd_slide)
    project = materialize(EXAMPLES / "synthetic-multiclass", tmp_path / "project",
                          image_format="aperio-svs")  # fmt: skip
    mask0 = {"stage": "tissue", "key": "mask_level", "value": 0}  # see test_reader_identity_…
    edit(project, lambda d: d["extraction"]["overrides"].append(mask0))
    with monkeypatch.context() as m:
        if historical:
            _historical_adapter(m)
        for stage in stages:
            code, out = run(stage, "--project", str(project))
            assert code == 0, f"{stage}: {out}"
    return project


def _artifacts(project: Path) -> dict[str, tuple[str, int]]:
    """Every scientific artifact (operational attempt records and lock files excluded)."""
    root = project / "artifacts"
    return {
        k: v
        for k, v in tree(root).items()
        if not k.startswith(("runs/attempts/", "stores/.locks/")) and "/.locks/" not in k
    }


def _index(project: Path) -> Path:
    (found,) = (project / "artifacts" / "runs" / "extractions").glob("*.json")
    return found


def _stores(project: Path) -> set[str]:
    return {p.name for p in (project / "artifacts" / "stores").iterdir()} - {".locks"}


def _refused(project: Path, stage: str) -> str:
    code, out = run(stage, "--project", str(project))
    assert code == 3, f"{stage}: {out}"
    assert isinstance(out, str)
    assert "PROJECT_PROVENANCE" in out and "cannot be reused" in out
    return out


def test_a_pre_correction_index_is_refused_at_extract_and_train(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _project(tmp_path, monkeypatch, EXTRACT, historical=True)
    stores = _stores(project)
    code, plan = run("plan", "--project", str(project))  # reads, never verifies
    assert code == 0 and isinstance(plan, dict)
    assert plan["steps"][1]["status"] == "reusable"
    before = _artifacts(project)

    message = _refused(project, "extract")
    assert "now derives embedding store" in message and "move" in message
    assert "before the Unit 010-003 reader correction" in message
    _refused(project, "train")

    # Nothing reused, created, deleted or rewritten: no new store, no training input.
    assert _artifacts(project) == before
    assert _stores(project) == stores
    assert not list((project / "artifacts" / "datasets").glob("mil-*.json"))
    assert not list((project / "artifacts" / "datasets").glob("labels-*.csv"))


def test_a_pre_correction_experiment_is_refused_at_evaluate_and_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _project(tmp_path, monkeypatch, TRAIN, historical=True)
    before = _artifacts(project)
    _refused(project, "evaluate")
    _refused(project, "report")
    _refused(project, "train")  # the published checkpoint is not reused either
    assert _artifacts(project) == before
    assert not (project / "artifacts" / "predictions").exists() or not any(
        (project / "artifacts" / "predictions").rglob("*.json")
    )


def test_moving_the_historical_index_aside_re_extracts_with_the_current_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _project(tmp_path, monkeypatch, EXTRACT, historical=True)
    old = _stores(project)
    kept = {k: v for k, v in _artifacts(project).items() if k.startswith("stores/")}
    _refused(project, "extract")

    shutil.move(_index(project), tmp_path / "historical-index.json")  # the researcher's step
    code, out = run("extract", "--project", str(project))
    assert code == 0, out
    assert isinstance(out, dict)
    assert out["stores"] == {"created": out["slides"]}
    assert _stores(project) - old and not (_stores(project) - old) & old
    # The historical stores stay where they were, byte for byte.
    now = _artifacts(project)
    assert {k: now[k] for k in kept} == kept
    code, out = run("train", "--project", str(project))
    assert code == 0, out


def test_a_current_index_is_verified_and_reused_without_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _project(tmp_path, monkeypatch, EXTRACT, historical=False)
    before = _artifacts(project)

    def never(*_: Any, **__: Any) -> Any:
        raise AssertionError("index verification must not encode a patch")

    with monkeypatch.context() as m:
        m.setattr(TorchEncoder, "encode_batch", never)
        code, out = run("extract", "--project", str(project))
        assert code == 0, out
        assert isinstance(out, dict)
        assert out["reused_index"] is True and out["index_verified"] is True
        code, out = run("train", "--project", str(project))
        assert code == 0, out
    after = _artifacts(project)
    assert {k: after[k] for k in before} == before  # train only added its own outputs


def test_an_index_naming_a_missing_store_is_refused_without_extracting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _project(tmp_path, monkeypatch, EXTRACT, historical=False)
    stores = sorted(_stores(project))
    shutil.move(project / "artifacts" / "stores" / stores[0], tmp_path / "moved-store")
    before = _artifacts(project)
    message = _refused(project, "extract")
    assert stores[0] in message
    assert _artifacts(project) == before
    assert _stores(project) == set(stores[1:])
