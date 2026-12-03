"""SPEC-009 Unit 003 (I-9, Q-N5): declarative v2 configuration, validated at load time.

v1 pipeline files, and the C2-bound ones above all, are byte-identical. The default stays
identity version 1.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from bootstrap import build_platform, validate_declared_identity
from domain.errors import ModelInputContractError
from domain.ids import PipelineId, Version
from domain.pipeline import ConfigValue, PipelineRef
from infrastructure.config import ConfigurationError, load_pipeline
from infrastructure.mil_config import load_experiment_config
from plugins.embedding.operations import validate_identity_config
from tests.conftest import REPO_ROOT

EXAMPLES = REPO_ROOT / "projects" / "examples" / "spec009"
UNI_V2 = PipelineRef(PipelineId("wsi-patch-embedding-uni"), Version("2.0.0"))


def test_the_v2_uni_pipeline_loads_beside_v1_and_v1_is_untouched() -> None:
    platform = build_platform(REPO_ROOT)
    v2 = platform.pipelines.get(UNI_V2)
    (embed,) = [s for s in v2.stages if str(s.stage_id) == "embed"]
    cfg = embed.config_dict()
    assert (cfg["identity_version"], cfg["numerics"], cfg["device"]) == (2, "strict-fp32@1", "cpu")
    v1 = platform.pipelines.get(
        PipelineRef(PipelineId("wsi-patch-embedding-uni"), Version("1.0.0"))
    )
    (embed1,) = [s for s in v1.stages if str(s.stage_id) == "embed"]
    assert "identity_version" not in embed1.config_dict()  # the default stays v1
    binding = json.loads(
        (REPO_ROOT / "projects/cohorts/surgen-msi/c2-pilot/c2-binding.json").read_text()
    )
    for name, sha in binding["files"].items():
        assert hashlib.sha256((REPO_ROOT / name).read_bytes()).hexdigest() == sha, name


@pytest.mark.parametrize(
    "cfg,error",
    [
        ({"identity_version": 2}, "must declare numerics"),  # declarative v2 must be strict
        ({"identity_version": 2, "numerics": "strict-fp32@1", "device": "cuda"}, "CUDA"),
        ({"identity_version": 2, "numerics": "strict-fp32@1", "device": "cuda:1"}, "CUDA"),
        ({"numerics": "strict-fp32@1"}, "needs identity_version 2"),
        ({"identity_version": 2, "numerics": "tf32@1"}, "unknown numerical policy"),
        ({"identity_version": 3}, "must be 1 or 2"),
    ],
)
def test_inconsistent_declarations_are_refused(cfg: dict[str, Any], error: str) -> None:
    with pytest.raises(ModelInputContractError, match=error):
        validate_identity_config(cfg, declarative=True)


def test_valid_declarations() -> None:
    assert validate_identity_config({}, declarative=True) == (1, "observed")
    v: dict[str, ConfigValue] = {
        "identity_version": 2,
        "numerics": "strict-fp32@1",
        "device": "mps",
    }
    assert validate_identity_config(v, declarative=True) == (2, "strict-fp32@1")
    # In-memory (engineering) definitions may still use observed v2 numerics (Unit 002).
    assert validate_identity_config({"identity_version": 2}) == (2, "observed")


def test_a_bad_pipeline_file_is_refused_when_loaded(tmp_path: Path) -> None:
    doc = yaml.safe_load((REPO_ROOT / "pipelines/wsi-patch-embedding-uni.v2.yaml").read_text())
    for stage in doc["stages"]:
        if stage["id"] == "embed":
            stage["config"]["device"] = "cuda"
    path = tmp_path / "bad.v2.yaml"
    path.write_text(yaml.safe_dump(doc))
    with pytest.raises(ModelInputContractError, match="bad.v2.yaml, stage embed"):
        validate_declared_identity(load_pipeline(path), path.name)


@pytest.mark.parametrize("name", ["mil-v2-cpu.yaml", "mil-v2-mps.yaml"])
def test_engineering_mil_examples_load(name: str) -> None:
    cfg = load_experiment_config(EXAMPLES / name)
    assert (cfg.identity_version, cfg.numerics, cfg.policy.ref) == (2, "strict-fp32@1", "exact@2")
    assert cfg.training.device in ("cpu", "mps")


def _write(tmp_path: Path, **changes: Any) -> Path:
    doc = yaml.safe_load((EXAMPLES / "mil-v2-cpu.yaml").read_text())
    for key, value in changes.items():
        section, _, field = key.partition(".")
        if field:
            doc[section][field] = value
        elif value is None:
            doc.pop(section)
        else:
            doc[section] = value
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


@pytest.mark.parametrize(
    "changes,error",
    [
        ({"training.device": "cuda"}, "CUDA is not authorized"),
        ({"training.device": "cuda:0"}, "device kind"),
        ({"dataset.compatibility_policy": "exact@1"}, "exact@2"),
        ({"identity": {"version": 2, "numerics": "observed"}}, "numerics strict-fp32@1"),
        ({"identity": {"version": 1, "numerics": "strict-fp32@1"}}, "identity.version 2"),
        ({"identity": None}, "identity"),
        ({"schema": "pathology-ai.mil-experiment-config/1"}, "identity"),  # v1 has no identity key
    ],
)
def test_inconsistent_mil_configurations_are_refused(
    tmp_path: Path, changes: dict[str, Any], error: str
) -> None:
    with pytest.raises(ConfigurationError, match=error):
        load_experiment_config(_write(tmp_path, **changes))


def test_v1_configurations_cannot_select_exact2(tmp_path: Path) -> None:
    path = _write(tmp_path, schema="pathology-ai.mil-experiment-config/1", identity=None)
    with pytest.raises(ConfigurationError, match="exact@2 datasets need"):
        load_experiment_config(path)
    smoke = load_experiment_config(REPO_ROOT / "projects/smoke-e2e/mil-smoke.yaml")
    assert (smoke.identity_version, smoke.numerics) == (1, None)  # unchanged default
