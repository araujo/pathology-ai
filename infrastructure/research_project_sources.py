"""`research-project.yaml` on disk (`pathology-ai.research-project/1`, SPEC-010 Unit 002).

One YAML file per project. Every section is strict: unknown keys are errors, nothing has a silent
default that can change a result, and a value is declared in exactly one place:

    schema: pathology-ai.research-project/1
    project:     {id, version, display_name, intended_use: research | engineering}
    dataset:     {path, roots: {<root>: <path>}}            dataset/1 directory, root bindings
    task:        {id, version, type, classes, positive_class}
    labels:      {field, mapping, exclude_values, missing_label, patient_label_inheritance}
    filters:     {tissue | specimen | site: [values]}        optional
    split:       task-binding/1 split request
    extraction:  {pipeline: ID@VERSION, encoder: {name, checkpoint: {path, sha256}},
                  identity_version: 1, overrides: [{stage, key, value}]}
    mil:         {architecture, hyperparameters, compatibility_policy, training}
    evaluation:  {partitions: [validation, test], metrics: [...]}
    resources:   {device: cpu, gpus: 0}
    artifacts:   {root, embedding_cache, ephemeral_storage_acknowledged}
                                                             cache optional, read-only; the
                                                             acknowledgement (default false) is
                                                             operational (Unit 010-004 preflight)
    provenance:  {description, limitations: [...], references: [...]}

`task`, `labels`, `filters` and `split` are parsed by the existing task-binding parser
(`dataset_sources.parse_binding`). `mil.training` is the existing `mil-experiment-config`
training block without `device` (set from `resources.device`); it is validated by the existing
experiment-configuration loader when the project generates that configuration.

Paths: relative to the directory holding this file, or exactly `${NAME}` (an environment
variable holding a path, for machine-specific locations such as WSI roots or checkpoints). A
literal absolute path is refused, so a project file moves between machines unchanged. An unset
variable is refused, never defaulted. Paths and variable names never enter a digest.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from domain.errors import DomainError, ProjectContractError
from domain.mil import Partition
from domain.pipeline import ConfigValue
from domain.research_project import (
    RESEARCH_PROJECT_SCHEMA,
    V1_COMPATIBILITY_POLICIES,
    EvaluationSpec,
    ExecutionResources,
    ExtractionSpec,
    IntendedUse,
    ProjectIdentity,
)
from domain.task_binding import SplitRequest, TaskBinding
from infrastructure.dataset_sources import BINDING_SCHEMA, parse_binding
from infrastructure.mil_config import CONFIG_SCHEMA, MILExperimentConfig, load_experiment_config

_ENV = re.compile(r"^\$\{([A-Z_][A-Z0-9_]*)\}$")
TEMPLATE_NOTICE = "TEMPLATE: edit every <...> value, then run pathology-ai-project validate"


def _keys(doc: Any, where: str, required: set[str], optional: set[str] = set()) -> dict[str, Any]:  # noqa: B006
    if not isinstance(doc, Mapping):
        raise ProjectContractError(f"{where} must be a mapping")
    keys = {str(k) for k in doc}
    missing = sorted(required - keys)
    unknown = sorted(keys - required - optional)
    if missing or unknown:
        parts = [f"missing key(s) {missing}" if missing else "",
                 f"unknown key(s) {unknown}" if unknown else ""]  # fmt: skip
        raise ProjectContractError(f"{where}: " + "; ".join(p for p in parts if p))
    return {str(k): v for k, v in doc.items()}


def _str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProjectContractError(f"{where} must be a non-empty string (quote versions)")
    return value.strip()


def _strs(value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ProjectContractError(f"{where} must be a list of strings")
    return tuple(_str(v, f"{where}[{i}]") for i, v in enumerate(value))


def _int(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProjectContractError(f"{where} must be an integer")
    return value


def resolve_path(value: Any, base: Path, where: str) -> Path:
    """A path relative to `base`, or the value of `${NAME}`. Never a literal absolute path."""
    text = _str(value, where)
    m = _ENV.fullmatch(text)
    if m is not None:
        env = os.environ.get(m.group(1))
        if not env:
            raise ProjectContractError(
                f"{where}: environment variable {m.group(1)} is not set (never defaulted)"
            )
        return Path(env).expanduser()
    if "$" in text:
        raise ProjectContractError(f"{where}: only a whole ${{NAME}} value is substituted")
    path = Path(text)
    if path.is_absolute() or text.startswith("~"):
        raise ProjectContractError(
            f"{where}: a literal absolute path is refused; use a path relative to the project "
            "file or ${NAME}"
        )
    return base / path


@dataclass(frozen=True)
class ProjectSources:
    """A parsed project file. Paths are operational; the domain values carry the science."""

    file: Path
    directory: Path
    identity: ProjectIdentity
    resources: ExecutionResources
    description: str
    limitations: tuple[str, ...]
    dataset_dir: Path
    roots: dict[str, Path]
    binding: TaskBinding
    split: SplitRequest
    extraction: ExtractionSpec
    checkpoint_path: Path | None
    mil: dict[str, Any]
    evaluation: EvaluationSpec
    artifacts_root: str
    embedding_cache: Path | None
    # Operational (ADR-010B D4): tmpfs / overlay storage accepted for engineering use. Never part
    # of a digest, never a deployment certification.
    ephemeral_storage_acknowledged: bool = False


def _override(doc: Any, where: str) -> tuple[str, str, ConfigValue]:
    o = _keys(doc, where, {"stage", "key", "value"})
    value = o["value"]
    if not isinstance(value, str | int | float | bool):
        raise ProjectContractError(f"{where}.value must be a scalar")
    return _str(o["stage"], f"{where}.stage"), _str(o["key"], f"{where}.key"), value


def load_project(path: Path) -> ProjectSources:
    """Parse and validate a research project file. Refusals are `PROJECT_CONTRACT` (or the
    existing task-binding codes for the task sections)."""
    path = Path(path)
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ProjectContractError(f"{path.name} cannot be read: {exc}") from None
    d = _keys(
        doc,
        path.name,
        {
            "schema",
            "project",
            "dataset",
            "task",
            "labels",
            "split",
            "extraction",
            "mil",
            "evaluation",
            "resources",
            "artifacts",
            "provenance",
        },
        {"filters"},
    )
    if d["schema"] != RESEARCH_PROJECT_SCHEMA:
        raise ProjectContractError(f"{path.name}: schema must be {RESEARCH_PROJECT_SCHEMA}")
    base = path.resolve().parent

    p = _keys(d["project"], "project", {"id", "version", "display_name", "intended_use"})
    try:
        use = IntendedUse(p["intended_use"])
    except ValueError:
        raise ProjectContractError(
            f"project.intended_use must be one of {[u.value for u in IntendedUse]}"
        ) from None
    identity = ProjectIdentity(
        project_id=_str(p["id"], "project.id"),
        version=_str(p["version"], "project.version"),
        display_name=_str(p["display_name"], "project.display_name"),
        intended_use=use,
    )

    ds = _keys(d["dataset"], "dataset", {"path", "roots"})
    roots_doc = ds["roots"]
    if not isinstance(roots_doc, Mapping) or not roots_doc:
        raise ProjectContractError("dataset.roots must map every dataset root name to a path")
    roots = {
        _str(k, "dataset.roots key"): resolve_path(v, base, f"dataset.roots.{k}")
        for k, v in roots_doc.items()
    }

    labels = _keys(
        d["labels"],
        "labels",
        {"field", "mapping"},
        {"exclude_values", "missing_label", "patient_label_inheritance"},
    )
    binding_doc: dict[str, Any] = {
        "schema": BINDING_SCHEMA,
        "task": d["task"],
        "label_field": labels.pop("field"),
        "mapping": labels.pop("mapping"),
        "split": d["split"],
        **labels,
    }
    if d.get("filters") is not None:
        binding_doc["filters"] = d["filters"]
    try:
        binding, split = parse_binding(binding_doc, f"{path.name} (task, labels, split)")
    except DomainError:
        raise
    except (TypeError, ValueError) as exc:
        raise ProjectContractError(f"task, labels or split: {exc}") from None

    ex = _keys(
        d["extraction"], "extraction", {"pipeline", "encoder", "identity_version"}, {"overrides"}
    )
    enc = _keys(ex["encoder"], "extraction.encoder", {"name"}, {"checkpoint"})
    checkpoint_path, checkpoint_sha = None, None
    if enc.get("checkpoint") is not None:
        c = _keys(enc["checkpoint"], "extraction.encoder.checkpoint", {"path", "sha256"})
        checkpoint_path = resolve_path(c["path"], base, "extraction.encoder.checkpoint.path")
        checkpoint_sha = _str(c["sha256"], "extraction.encoder.checkpoint.sha256")
    overrides_doc = ex.get("overrides") or []
    if not isinstance(overrides_doc, list):
        raise ProjectContractError("extraction.overrides must be a list of {stage, key, value}")
    overrides = [_override(o, f"extraction.overrides[{i}]") for i, o in enumerate(overrides_doc)]
    if len({(s, k) for s, k, _ in overrides}) != len(overrides):
        raise ProjectContractError("extraction.overrides names one stage key twice")
    extraction = ExtractionSpec(
        pipeline=_str(ex["pipeline"], "extraction.pipeline"),
        encoder=_str(enc["name"], "extraction.encoder.name"),
        overrides=tuple(sorted(overrides, key=lambda o: (o[0], o[1]))),
        checkpoint_sha256=checkpoint_sha,
        identity_version=_int(ex["identity_version"], "extraction.identity_version"),
    )

    mil = _keys(
        d["mil"], "mil", {"architecture", "compatibility_policy", "training"}, {"hyperparameters"}
    )
    if mil["compatibility_policy"] not in V1_COMPATIBILITY_POLICIES:
        raise ProjectContractError(
            f"mil.compatibility_policy must be one of {list(V1_COMPATIBILITY_POLICIES)} "
            f"(identity version 1), got {mil['compatibility_policy']!r}"
        )
    if isinstance(mil["training"], Mapping) and "device" in mil["training"]:
        raise ProjectContractError(
            "mil.training.device is set by resources.device; declare the device there, once"
        )

    ev = _keys(d["evaluation"], "evaluation", {"partitions", "metrics"})
    try:
        partitions = tuple(Partition(x) for x in _strs(ev["partitions"], "evaluation.partitions"))
    except ValueError as exc:
        raise ProjectContractError(f"evaluation.partitions: {exc}") from None
    evaluation = EvaluationSpec(partitions, _strs(ev["metrics"], "evaluation.metrics"))

    r = _keys(d["resources"], "resources", {"device", "gpus"})
    resources = ExecutionResources(_str(r["device"], "resources.device"), r["gpus"])

    a = _keys(d["artifacts"], "artifacts", {"root"},
              {"embedding_cache", "ephemeral_storage_acknowledged"})  # fmt: skip
    cache = a.get("embedding_cache")
    ack = a.get("ephemeral_storage_acknowledged", False)
    if not isinstance(ack, bool):
        raise ProjectContractError("artifacts.ephemeral_storage_acknowledged must be true or false")
    pv = _keys(d["provenance"], "provenance", {"description"}, {"limitations", "references"})
    _strs(pv.get("references") or [], "provenance.references")
    return ProjectSources(
        file=path,
        directory=base,
        identity=identity,
        resources=resources,
        description=_str(pv["description"], "provenance.description"),
        limitations=_strs(pv.get("limitations") or [], "provenance.limitations"),
        dataset_dir=resolve_path(ds["path"], base, "dataset.path"),
        roots=roots,
        binding=binding,
        split=split,
        extraction=extraction,
        checkpoint_path=checkpoint_path,
        mil=mil,
        evaluation=evaluation,
        artifacts_root=_str(a["root"], "artifacts.root"),
        embedding_cache=None
        if cache is None
        else resolve_path(cache, base, "artifacts.embedding_cache"),
        ephemeral_storage_acknowledged=ack,
    )


# ------------------------------------------------------------------------- generated configuration


def experiment_config_document(
    sources: ProjectSources,
    *,
    name: str,
    dataset_id: str,
    dataset_version: str,
    label_source: str,
    label_source_version: str,
    labels: str,
    split_table: str | None,
) -> dict[str, Any]:
    """The existing `mil-experiment-config/1` document a project generates (SPEC-007). Every
    value comes from exactly one project section; `labels` and `split_table` are paths relative
    to the generated file."""
    t = sources.binding.task
    task: dict[str, Any] = {
        "id": t.task_id.value,
        "version": t.version.value,
        "type": t.task_type.value,
        "classes": list(t.classes),
    }
    if t.positive_class is not None:
        task["positive_class"] = t.positive_class
    s = sources.split
    if split_table is not None:
        split: dict[str, Any] = {"strategy": "external@1", "file": split_table}
    else:
        assert s.fractions is not None and s.seed is not None
        f = s.fractions
        split = {
            "strategy": s.strategy,
            "seed": s.seed,
            "fractions": {"train": f.train, "validation": f.validation, "test": f.test},
        }
    model: dict[str, Any] = {"architecture": sources.mil["architecture"]}
    if sources.mil.get("hyperparameters") is not None:
        model["hyperparameters"] = sources.mil["hyperparameters"]
    training = sources.mil["training"]
    if not isinstance(training, Mapping):
        raise ProjectContractError("mil.training must be a mapping")
    return {
        "schema": CONFIG_SCHEMA,
        "name": name,
        "task": task,
        "dataset": {
            "id": dataset_id,
            "version": dataset_version,
            "labels": labels,
            "label_source": label_source,
            "label_source_version": label_source_version,
            "compatibility_policy": sources.mil["compatibility_policy"],
        },
        "split": split,
        "model": model,
        "training": {**dict(training), "device": sources.resources.device},
    }


GENERATED_HEADER = (
    "# GENERATED by pathology-ai-project from {project_file} ({config_id}); never edit by hand.\n"
    "# Digest-bound: its SHA-256 is recorded in the experiment record.\n"
)


def experiment_config_bytes(document: dict[str, Any]) -> bytes:
    """Deterministic YAML (sorted keys, no header: the bytes are path- and project-free)."""
    return yaml.safe_dump(document, sort_keys=True, default_flow_style=False).encode("utf-8")


def parse_experiment_config(location: Path, data: bytes) -> MILExperimentConfig:
    """The generated bytes through the existing loader, unchanged (A4)."""
    return load_experiment_config(location, source_bytes=data)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


TEMPLATE = """\
# {notice}
# A research project (pathology-ai.research-project/1).
# Paths are relative to this file, or ${{NAME}} (an environment variable).
schema: pathology-ai.research-project/1
project:
  id: {project_id}
  version: "1"
  display_name: <short human-readable name>
  intended_use: research            # research | engineering
dataset:
  path: <dataset directory holding dataset.yaml>
  roots: {{<root name>: "${{WSI_ROOT}}"}}
task:
  id: <task id>
  version: "1"
  type: binary_classification       # or multiclass_classification
  classes: [<negative class>, <positive class>]
  positive_class: <positive class>
labels:
  field: <label field of the dataset>
  mapping: {{"<raw value>": <class>}}
  missing_label: refuse
  patient_label_inheritance: forbid
split: {{strategy: official-test+group-stratified@1, seed: 7, validation_fraction: 0.2}}
extraction:
  pipeline: <pipeline id>@<version>
  encoder:
    name: <encoder declared by the pipeline>
    checkpoint: {{path: "${{CHECKPOINT}}", sha256: <64 hex>}}
  identity_version: 1
  overrides: []
mil:
  architecture: attention-mil
  hyperparameters: {{attention_dim: 16, dropout: 0.0, gated: true, hidden_dim: 32}}
  compatibility_policy: exact@1
  training:
    seed: 13
    epochs: 40
    batch_slides: 4
    optimizer: {{name: adam, learning_rate: 0.001}}
    early_stopping: {{metric: validation_loss, mode: min, patience: 8}}
    bags:
      train: {{max_instances: 512, seed: 13, max_batch_bytes: 67108864}}
      eval: {{max_instances: null, seed: 0, max_batch_bytes: 67108864}}
evaluation: {{partitions: [validation, test], metrics: [auroc, balanced_accuracy]}}
resources: {{device: cpu, gpus: 0}}
artifacts: {{root: artifacts}}
provenance:
  description: <what this project studies>
  limitations: []
"""


def template(project_id: str) -> bytes:
    return TEMPLATE.format(notice=TEMPLATE_NOTICE, project_id=project_id).encode("utf-8")
