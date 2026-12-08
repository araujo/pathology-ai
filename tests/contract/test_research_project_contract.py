"""SPEC-010 Unit 002 A1: `pathology-ai.research-project/1` loads deterministically, and invalid,
conflicting, missing and unknown fields are typed refusals. SYNTHETIC projects only."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pylibCZIrw.czi", reason="optional extra pathology-ai[czi]")
pytest.importorskip("torch", reason="optional extra pathology-ai[embedding]")

from tests.project_support import EXAMPLES, materialize, run, variant  # noqa: E402

pytestmark = pytest.mark.filterwarnings("error")
Doc = dict[str, Any]


@pytest.fixture(scope="module")
def shared(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return materialize(EXAMPLES / "synthetic-binary", tmp_path_factory.mktemp("shared") / "b")


def refused(project: Path, code: str, *more: str) -> str:
    status, err = run("validate", "--project", str(project))
    assert status == 3, err
    assert isinstance(err, str) and f": {code}: " in err, err
    for text in more:
        assert text in err, err
    return err


def test_a_valid_project_loads_deterministically(shared: Path, tmp_path: Path) -> None:
    project = variant(shared, tmp_path / "p")
    assert run("init", "--project", str(project))[0] == 0
    first = run("validate", "--project", str(project))
    second = run("validate", "--project", str(project / "research-project.yaml"))
    assert first[0] == second[0] == 0
    a, b = first[1], second[1]
    assert isinstance(a, dict) and isinstance(b, dict)
    for key in ("config_id", "science_id", "extraction_id"):
        assert a[key] == b[key] and a[key].startswith("pai-")
    assert a["execution_status"] == "engineering" and a["extraction_blockers"] == []
    # Project-set keys come from one place each and are listed with the researcher's overrides.
    overrides = {(s, k): v for s, k, v in a["extraction"]["overrides"]}
    assert overrides[("embed", "device")] == "cpu" and ("plan", "width") in overrides
    assert not list((project / "artifacts" / "datasets").iterdir())  # validate writes nothing


@pytest.mark.parametrize(
    ("change", "code", "text"),
    [
        (lambda d: d.update(extra=1), "PROJECT_CONTRACT", "unknown key(s) ['extra']"),
        (lambda d: d.pop("resources"), "PROJECT_CONTRACT", "missing key(s) ['resources']"),
        (lambda d: d["extraction"]["encoder"].update(x=1), "PROJECT_CONTRACT", "unknown"),
        (lambda d: d["evaluation"].update(selection=1), "PROJECT_CONTRACT", "unknown"),
        (lambda d: d["mil"]["training"].update(warmup=3), "INVALID_CONFIGURATION", "warmup"),
        (lambda d: d["project"].update(intended_use="clinical"), "PROJECT_CONTRACT", "intended"),
        (lambda d: d["project"].update(id="Bad Id"), "PROJECT_CONTRACT", "project.id"),
    ],
    ids=["top", "missing", "encoder", "evaluation", "training", "use", "id"],
)
def test_unknown_and_missing_fields_are_refused(
    shared: Path,
    tmp_path: Path,
    change: Callable[[Doc], None],
    code: str,
    text: str,
) -> None:
    refused(variant(shared, tmp_path / "p", change), code, text)


@pytest.mark.parametrize(
    ("change", "text"),
    [
        (lambda d: d["resources"].update(device="cuda"), "C-D1"),
        (lambda d: d["resources"].update(device="mps"), "F-1"),
        (lambda d: d["resources"].update(gpus=1), "F-10-1"),
        (lambda d: d["extraction"].update(identity_version=2), "engineering-only"),
        (lambda d: d["mil"].update(compatibility_policy="exact@2"), "identity version 1"),
        (lambda d: d["evaluation"].update(partitions=["train"]), "validation and/or test"),
        (lambda d: d["evaluation"].update(metrics=["kappa"]), "kappa"),
    ],
    ids=["cuda", "mps", "gpus", "v2", "exact2", "train-partition", "metric"],
)
def test_unsupported_values_fail_closed(
    shared: Path,
    tmp_path: Path,
    change: Callable[[Doc], None],
    text: str,
) -> None:
    refused(variant(shared, tmp_path / "p", change), "PROJECT_CONTRACT", text)


def test_unsupported_task_types_are_never_substituted(shared: Path, tmp_path: Path) -> None:
    project = variant(shared, tmp_path / "p", lambda d: d["task"].update(type="ordinal"))
    refused(project, "UNSUPPORTED_TASK")


def _override(stage: str, key: str, value: object) -> Callable[[Doc], None]:
    return lambda d: d["extraction"]["overrides"].append(
        {"stage": stage, "key": key, "value": value}
    )


@pytest.mark.parametrize(
    ("change", "text"),
    [
        (_override("embed", "device", "cpu"), "resources.device"),
        (_override("embed", "checkpoint_sha256", "0" * 64), "checkpoint.sha256"),
        (_override("embed", "encoder", "uni"), "pipeline definition"),
        (_override("plan", "width", 32), "names one stage key twice"),
        (lambda d: d["mil"]["training"].update(device="cpu"), "resources.device"),
    ],
    ids=["device", "checkpoint", "encoder", "duplicate", "training-device"],
)
def test_one_value_is_declared_in_one_place(
    shared: Path,
    tmp_path: Path,
    change: Callable[[Doc], None],
    text: str,
) -> None:
    refused(variant(shared, tmp_path / "p", change), "PROJECT_CONTRACT", text)


@pytest.mark.parametrize(
    ("change", "text"),
    [
        (_override("segment", "width", 32), "no stage 'segment'"),
        (_override("plan", "tile_size", 32), "no such key"),
        (_override("plan", "units", 3), "does not match"),
        (lambda d: d["extraction"]["encoder"].update(name="reference-projection"), "never"),
        (lambda d: d["extraction"]["encoder"].pop("checkpoint"), "checkpoint {path, sha256}"),
    ],
    ids=["stage", "key", "type", "encoder", "no-checkpoint"],
)
def test_pipeline_overrides_follow_the_existing_contract(
    shared: Path,
    tmp_path: Path,
    change: Callable[[Doc], None],
    text: str,
) -> None:
    refused(variant(shared, tmp_path / "p", change), "PROJECT_CONTRACT", text)


def test_paths_are_relative_or_from_named_environment_variables(
    shared: Path, tmp_path: Path, monkeypatch: Any
) -> None:
    absolute = variant(
        shared, tmp_path / "a", lambda d: d["dataset"].update(path=str(shared / "dataset"))
    )
    refused(absolute, "PROJECT_CONTRACT", "literal absolute path")
    env = variant(
        shared, tmp_path / "e", lambda d: d["dataset"]["roots"].update(wsi="${PAI_TEST_WSI}")
    )
    monkeypatch.delenv("PAI_TEST_WSI", raising=False)
    refused(env, "PROJECT_CONTRACT", "PAI_TEST_WSI is not set")
    partial = variant(
        shared, tmp_path / "x", lambda d: d["dataset"]["roots"].update(wsi="${PAI_TEST_WSI}/x")
    )
    refused(partial, "PROJECT_CONTRACT", "whole ${NAME}")
    # Bound through the environment, the project resolves and its identities do not depend on
    # where the WSI root is.
    monkeypatch.setenv("PAI_TEST_WSI", str(shared / "wsi"))
    plain = variant(shared, tmp_path / "e2")
    for project in (env, plain):
        assert run("init", "--project", str(project))[0] == 0
    a = run("validate", "--project", str(env))[1]
    b = run("validate", "--project", str(plain))[1]
    assert isinstance(a, dict) and isinstance(b, dict)
    assert (a["config_id"], a["science_id"]) == (b["config_id"], b["science_id"])


def test_labels_are_never_inferred(shared: Path, tmp_path: Path) -> None:
    unmapped = variant(shared, tmp_path / "u", lambda d: d["labels"].pop("exclude_values"))
    refused(unmapped, "LABEL_MAPPING", "'equivocal'")
    missing = variant(shared, tmp_path / "m", lambda d: d["labels"].pop("missing_label"))
    refused(missing, "LABEL_MAPPING", "missing_label is refuse")


def test_every_dataset_root_is_bound_exactly_once(shared: Path, tmp_path: Path) -> None:
    extra = variant(shared, tmp_path / "p", lambda d: d["dataset"]["roots"].update(other="x"))
    refused(extra, "PROJECT_CONTRACT", "bound exactly once")


def test_unparseable_project_file_is_refused(tmp_path: Path) -> None:
    (tmp_path / "research-project.yaml").write_text("schema: [unclosed\n", "utf-8")
    refused(tmp_path, "PROJECT_CONTRACT", "cannot be read")
    (tmp_path / "research-project.yaml").write_text("schema: other/1\n", "utf-8")
    refused(tmp_path, "PROJECT_CONTRACT")
