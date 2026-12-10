"""Research projects (`pathology-ai.research-project/1`, SPEC-010 Unit 002): the declarative
contract that composes a dataset, a task binding, extraction, MIL training, evaluation and
execution resources, and the digest-bound records a project writes.

Everything here is pure. Loading YAML, resolving paths and environment variables, and running
stages belong to infrastructure; this module decides what is valid and what each identity binds.

**Identities** (ADR-010B D5; condition C-D3):

* `ProjectIdentity` (`project.id`, `version`, `display_name`, `intended_use`) is operational. It
  qualifies records, locks and reports and never enters a scientific identity.
* `ScientificConfig` holds every value that can change a result: the dataset digest, the task
  binding and split request, the extraction pipeline with its effective overrides and encoder
  checkpoint digest, the MIL model and training, the evaluation request and the declared
  scientific limitations. Paths, root bindings, environment variables, output locations, project
  names, researcher names and timestamps never enter it. `science_id` names it.
* `EffectiveConfig` = scientific + operational configuration; `config_id` names one project's
  complete effective configuration (a renamed project gets a new `config_id`, the same
  `science_id`).
* Existing artifact identities are used unchanged: dataset `manifest_id`, `bound_id`, embedding
  store ids (run identities), the SPEC-007 dataset and split digests, and the MIL experiment
  identity. The generated experiment configuration is named after the task id
  (`experiment_name`), so a project name never reaches the experiment identity.
* `ExtractionIndex` binds every eligible slide to the finalized store holding its embeddings for
  one extraction configuration. The task, the class mapping and the split are not part of it, so
  two tasks over the same encoder inputs share stores (C-D3).
* Execution attempts are operational records (`attempt_id`); they never enter an identity.

**Scientific limitations** (C-D5): `ExperimentRecord` carries the bound dataset's limitations, its
patient-identity mode, the metric unit and the official versus evaluated test membership, and
refuses to exist without them. `EvaluationRecord` binds the predictions of each partition and must
agree with the experiment's evaluated test membership. Reports are built only from these records.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import StrEnum

from domain.dataset_contract import SLIDE_IS_PATIENT_LIMITATION, PatientIdentity
from domain.errors import ProjectContractError, ProjectProvenanceError
from domain.hashing import digest, short_digest
from domain.metrics import SELECTABLE_METRICS
from domain.mil import GENERATED_STRATEGY, MILTask, Partition
from domain.mil_training import TrainingConfig
from domain.pipeline import ConfigValue
from domain.task_binding import (
    METRIC_UNIT,
    SLIDE_LEVEL_METRICS_LIMITATION,
    SPLIT_STRATEGIES,
    SplitRequest,
    TaskBinding,
)

RESEARCH_PROJECT_SCHEMA = "pathology-ai.research-project/1"
PROJECT_CONFIG_SCHEMA = "pathology-ai.project-config/1"
EXTRACTION_INDEX_SCHEMA = "pathology-ai.project-extraction/1"
EXPERIMENT_RECORD_SCHEMA = "pathology-ai.project-experiment/1"
EVALUATION_RECORD_SCHEMA = "pathology-ai.project-evaluation/1"
REPORT_SCHEMA = "pathology-ai.project-report/1"
# Not `project.yaml`: that name is the SPEC-001 `ProjectDefinition`, which the platform loads
# from every `projects/**/project.yaml`.
PROJECT_FILE = "research-project.yaml"

# The only scientific execution path authorized for research projects (C-D1): identity version 1
# on CPU. Version 2 is engineering-only (SPEC-009 N-5); CUDA is not authorized (N-6, Q-N6, I-6);
# v1 MIL training on MPS is refused (F-1).
IDENTITY_VERSION = 1
AUTHORIZED_DEVICE = "cpu"
DEVICE_KINDS = ("cpu", "cuda", "mps")
V1_COMPATIBILITY_POLICIES = ("exact-any-device@1", "exact@1")
EVALUATION_PARTITIONS = (Partition.VALIDATION, Partition.TEST)

# Stage keys a project sets itself; a researcher override naming one is a conflict (two places).
EMBED_STAGE = "embed"
PROJECT_SET_KEYS = (
    (EMBED_STAGE, "checkpoint_sha256"),
    (EMBED_STAGE, "device"),
    (EMBED_STAGE, "encoder"),
    (EMBED_STAGE, "identity_version"),
    (EMBED_STAGE, "numerics"),
)

GENERATED_TEST_LIMITATION = (
    "the test partition was generated from this dataset by group-stratified@1; it is not an "
    "official test set"
)
OFFICIAL_TEST_SUBSET_PREFIX = "official test partition: "
OFFICIAL_TEST_KEYS = (
    "official_test_digest",
    "official_test_evaluated",
    "official_test_excluded_value",
    "official_test_filtered_out",
    "official_test_missing_label",
    "official_test_slides",
)
ISOLATION_STATEMENT = (
    "artifact isolation is enforced by the framework inside one researcher instance (path "
    "confinement, ownership markers, write-once artifacts, private locks); it is not "
    "operating-system security isolation, and nothing coordinates GPUs or storage between "
    "researchers"
)
SLIDE_LEVEL_STATEMENT = (
    "predictions and metrics are slide-level: one prediction per slide; no patient-level "
    "prediction or metric is computed"
)
SELECTION_STATEMENT = (
    "model selection and early stopping use the validation partition only; the test partition "
    "is never used for selection, early stopping, hyperparameter tuning or threshold choice; the "
    "decision rule is fixed by the task type"
)

_PROJECT_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")
_PIPELINE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}@[0-9A-Za-z][0-9A-Za-z.+-]{0,31}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_KEY = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


def _text(what: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ProjectContractError(f"{what} must be a non-empty string without outer spaces")
    return value


def _sorted_unique(what: str, items: tuple[str, ...]) -> None:
    if list(items) != sorted(set(items)):
        raise ProjectContractError(f"{what} must be sorted and unique")


def scalar_type(value: ConfigValue) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int | float):
        return "number"
    return "str"


class IntendedUse(StrEnum):
    RESEARCH = "research"
    ENGINEERING = "engineering"


class ExecutionStatus(StrEnum):
    """`engineering`: evidence about the software only (a synthetic encoder or dataset, or an
    engineering project). `research`: produced by the authorized scientific path. Neither means
    clinically or scientifically validated."""

    RESEARCH = "research"
    ENGINEERING = "engineering"


@dataclass(frozen=True, slots=True)
class ProjectIdentity:
    project_id: str
    version: str
    display_name: str
    intended_use: IntendedUse

    def __post_init__(self) -> None:
        if not isinstance(self.project_id, str) or not _PROJECT_ID.fullmatch(self.project_id):
            raise ProjectContractError(
                f"project.id must match [a-z0-9][a-z0-9._-]{{0,63}}, got {self.project_id!r}"
            )
        if not isinstance(self.version, str) or not _VERSION.fullmatch(self.version):
            raise ProjectContractError(
                f"project.version must be a quoted token, got {self.version!r}"
            )
        _text("project.display_name", self.display_name)

    @property
    def ref(self) -> str:
        return f"{self.project_id}@{self.version}"


@dataclass(frozen=True, slots=True)
class ExecutionResources:
    """What the project declares it needs. A research project runs on CPU only (C-D1) and
    requests no GPU: CUDA is not authorized for scientific execution (N-6). Explicit GPU grants of
    independent instances (Unit 010-004, F-10-1) govern the SPEC-009 supervisor's instance
    profile, not research projects."""

    device: str
    gpus: int

    def __post_init__(self) -> None:
        if self.device not in DEVICE_KINDS:
            raise ProjectContractError(
                f"resources.device must be one of {list(DEVICE_KINDS)}, got {self.device!r}"
            )
        if self.device == "cuda":
            raise ProjectContractError(
                "resources.device cuda is refused: scientific CUDA execution is not authorized "
                "until G9-GPU-VALIDATION and a scientific CUDA authorization (C-D1, N-6); there "
                "is no fallback to CPU"
            )
        if self.device == "mps":
            raise ProjectContractError(
                "resources.device mps is refused: identity-version-1 MIL training on MPS is "
                "refused (F-1); research-project/1 runs on cpu"
            )
        if isinstance(self.gpus, bool) or not isinstance(self.gpus, int) or self.gpus != 0:
            raise ProjectContractError(
                "resources.gpus must be 0: a research project runs on cpu and never acquires "
                "a GPU (scientific CUDA is not authorized, N-6); F-10-1 GPU grants (Unit "
                "010-004) never change that"
            )


@dataclass(frozen=True, slots=True)
class ExtractionSpec:
    """Patch extraction and embedding through an existing pipeline definition.

    `overrides` are the researcher's `(stage, key, value)` changes to existing keys only (the
    runner's override semantics). The encoder is the one the definition declares; `encoder`
    restates it so a project file names what it runs, and a mismatch is refused, never
    substituted."""

    pipeline: str
    encoder: str
    overrides: tuple[tuple[str, str, ConfigValue], ...]
    checkpoint_sha256: str | None
    identity_version: int = IDENTITY_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.pipeline, str) or not _PIPELINE.fullmatch(self.pipeline):
            raise ProjectContractError(
                f"extraction.pipeline must be ID@VERSION, got {self.pipeline!r}"
            )
        _text("extraction.encoder.name", self.encoder)
        if self.identity_version != IDENTITY_VERSION:
            raise ProjectContractError(
                f"extraction.identity_version {self.identity_version!r} is refused: research "
                "projects use identity version 1; version 2 is engineering-only (SPEC-009 N-5)"
            )
        if self.checkpoint_sha256 is not None and not _SHA256.fullmatch(self.checkpoint_sha256):
            raise ProjectContractError("extraction.encoder.checkpoint.sha256 must be 64 hex chars")
        keys = [(s, k) for s, k, _ in self.overrides]
        if keys != sorted(set(keys)):
            raise ProjectContractError("extraction overrides must be sorted and unique")
        for stage, key, value in self.overrides:
            if not _KEY.fullmatch(stage) or not _KEY.fullmatch(key):
                raise ProjectContractError(f"override {stage}.{key}: malformed stage or key")
            if (stage, key) in PROJECT_SET_KEYS:
                raise ProjectContractError(
                    f"override {stage}.{key} is set by the project itself (from "
                    f"{_owner(stage, key)}); declare it there, once"
                )
            if not isinstance(value, str | int | float | bool) or (
                isinstance(value, float) and not math.isfinite(value)
            ):
                raise ProjectContractError(f"override {stage}.{key}: values are finite scalars")


def _owner(stage: str, key: str) -> str:
    return {
        "checkpoint_sha256": "extraction.encoder.checkpoint.sha256",
        "device": "resources.device",
        "encoder": "the pipeline definition (extraction.encoder.name restates it)",
        "identity_version": "extraction.identity_version",
        "numerics": "extraction.identity_version",
    }[key]


@dataclass(frozen=True, slots=True)
class MILSpec:
    architecture: str
    hyperparameters: tuple[tuple[str, ConfigValue], ...]
    training: TrainingConfig
    compatibility_policy: str

    def __post_init__(self) -> None:
        _text("mil.architecture", self.architecture)
        _sorted_unique("mil.hyperparameters", tuple(k for k, _ in self.hyperparameters))
        if self.compatibility_policy not in V1_COMPATIBILITY_POLICIES:
            raise ProjectContractError(
                f"mil.compatibility_policy must be one of {list(V1_COMPATIBILITY_POLICIES)} "
                f"(identity version 1), got {self.compatibility_policy!r}"
            )
        if self.training.device != AUTHORIZED_DEVICE:
            raise ProjectContractError(
                f"MIL training runs on {AUTHORIZED_DEVICE} (resources.device), not "
                f"{self.training.device!r}"
            )


@dataclass(frozen=True, slots=True)
class EvaluationSpec:
    partitions: tuple[Partition, ...]
    metrics: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.partitions or any(p not in EVALUATION_PARTITIONS for p in self.partitions):
            raise ProjectContractError(
                "evaluation.partitions must name validation and/or test "
                f"(got {[p.value for p in self.partitions]})"
            )
        order = [p for p in EVALUATION_PARTITIONS if p in self.partitions]
        if list(self.partitions) != order:
            raise ProjectContractError("evaluation.partitions must be unique, validation first")
        unknown = [m for m in self.metrics if m not in SELECTABLE_METRICS]
        if not self.metrics or unknown:
            raise ProjectContractError(
                f"evaluation.metrics must name existing slide-level metrics "
                f"({', '.join(SELECTABLE_METRICS)}); unknown: {unknown}"
            )
        if len(set(self.metrics)) != len(self.metrics):
            raise ProjectContractError("evaluation.metrics must be unique")


@dataclass(frozen=True, slots=True)
class ScientificConfig:
    """Every value that can change a scientific result, and nothing operational."""

    dataset_ref: str
    dataset_digest: str
    binding: TaskBinding
    split: SplitRequest
    extraction: ExtractionSpec
    pipeline_digest: str
    mil: MILSpec
    evaluation: EvaluationSpec
    limitations: tuple[str, ...]

    def __post_init__(self) -> None:
        for text in self.limitations:
            _text("provenance.limitations[]", text)

    @property
    def task(self) -> MILTask:
        return self.binding.task

    @property
    def digest(self) -> str:
        return digest(self)

    @property
    def science_id(self) -> str:
        return short_digest(self, "science")

    @property
    def extraction_id(self) -> str:
        """The extraction configuration only: two tasks over the same encoder inputs share it."""
        return short_digest(
            {
                "domain": EXTRACTION_INDEX_SCHEMA,
                "dataset_ref": self.dataset_ref,
                "dataset_digest": self.dataset_digest,
                "extraction": self.extraction,
                "pipeline_digest": self.pipeline_digest,
            },
            "extract",
        )


def experiment_name(binding: TaskBinding) -> str:
    """The `name` of the generated SPEC-007 experiment configuration. It enters the experiment
    identity, so it is derived from the task (already bound by it), never from the project."""
    return binding.task.task_id.value


@dataclass(frozen=True, slots=True)
class OperationalConfig:
    """Values that locate or label work and never change a result. Bound paths are not recorded:
    only the names of the dataset roots and whether a read-only cache is declared."""

    project: ProjectIdentity
    resources: ExecutionResources
    source_roots: tuple[str, ...]
    embedding_cache: bool
    description: str

    def __post_init__(self) -> None:
        _sorted_unique("dataset roots", self.source_roots)
        _text("provenance.description", self.description)


@dataclass(frozen=True, slots=True)
class EffectiveConfig:
    """The complete effective configuration of a project (`pathology-ai.project-config/1`)."""

    scientific: ScientificConfig
    operational: OperationalConfig
    schema_version: str = PROJECT_CONFIG_SCHEMA

    def __post_init__(self) -> None:
        if self.schema_version != PROJECT_CONFIG_SCHEMA:
            raise ProjectContractError(f"unsupported project config {self.schema_version!r}")

    @property
    def digest(self) -> str:
        return digest(self)

    @property
    def config_id(self) -> str:
        return short_digest(self, "projcfg")


def check_overrides(
    stages: dict[str, dict[str, ConfigValue]],
    overrides: tuple[tuple[str, str, ConfigValue], ...],
    where: str,
) -> None:
    """The runner's override rule, checked at validation: an existing key of an existing stage,
    with a value of the same type. Nothing is added silently."""
    problems = []
    for stage, key, value in overrides:
        if stage not in stages:
            problems.append(f"{stage}.{key}: {where} has no stage {stage!r}")
        elif key not in stages[stage]:
            problems.append(f"{stage}.{key}: stage {stage!r} of {where} has no such key")
        elif scalar_type(stages[stage][key]) != scalar_type(value):
            problems.append(
                f"{stage}.{key}: {type(value).__name__} does not match the definition's "
                f"{type(stages[stage][key]).__name__}"
            )
    if problems:
        raise ProjectContractError("invalid extraction override(s): " + "; ".join(problems))


def execution_status(
    intended_use: IntendedUse, encoder_synthetic: bool, dataset_notes: tuple[str, ...] = ()
) -> tuple[ExecutionStatus, tuple[str, ...]]:
    reasons = list(dataset_notes)
    if intended_use is IntendedUse.ENGINEERING:
        reasons.append("the project declares intended_use: engineering")
    if encoder_synthetic:
        reasons.append("the encoder is a synthetic fixture (random weights): embeddings carry no "
                       "biological meaning")  # fmt: skip
    if reasons:
        return ExecutionStatus.ENGINEERING, tuple(reasons)
    return ExecutionStatus.RESEARCH, ()


# --------------------------------------------------------------------------- extraction index


@dataclass(frozen=True, slots=True)
class ExtractedSlide:
    slide_id: str
    image_id: str
    sha256: str
    store_id: str
    run_identity: str
    content_digest: str
    rows: int


@dataclass(frozen=True, slots=True)
class ExtractionIndex:
    """The finalized store of every eligible slide for one extraction configuration
    (`pathology-ai.project-extraction/1`). Store ids are the existing run-identity-derived ids,
    so a store reused from a cache is the same artifact a fresh extraction would produce."""

    extraction_id: str
    dataset_ref: str
    dataset_digest: str
    pipeline: str
    pipeline_digest: str
    encoder: str
    checkpoint_sha256: str | None
    overrides: tuple[tuple[str, str, ConfigValue], ...]
    encoder_synthetic: bool  # from the finalized embedding manifests, never from a name
    slides: tuple[ExtractedSlide, ...]
    schema_version: str = EXTRACTION_INDEX_SCHEMA

    def __post_init__(self) -> None:
        if self.schema_version != EXTRACTION_INDEX_SCHEMA:
            raise ProjectProvenanceError(f"unsupported extraction index {self.schema_version!r}")
        ids = [s.slide_id for s in self.slides]
        if not ids or ids != sorted(set(ids)):
            raise ProjectProvenanceError("extracted slides must be non-empty, sorted and unique")
        stores = [s.store_id for s in self.slides]
        if len(set(stores)) != len(stores):
            raise ProjectProvenanceError("two slides cannot share one embedding store")

    @property
    def digest(self) -> str:
        return digest(self)

    def store_map(self) -> dict[str, str]:
        """image id -> store id (the SPEC-010 label-table input)."""
        return {s.image_id: s.store_id for s in self.slides}


# --------------------------------------------------------------------------- experiment record


@dataclass(frozen=True, slots=True)
class ExperimentRecord:
    """The scientific provenance of one trained experiment (`pathology-ai.project-experiment/1`),
    a digest-bound companion of the SPEC-007 checkpoint. No historical schema carries these
    facts, so they live here; the record refuses to exist without them (C-D5)."""

    experiment_identity: str
    checkpoint_id: str
    checkpoint_digest: str
    science_id: str
    scientific_digest: str
    dataset_ref: str
    dataset_digest: str
    bound_id: str
    bound_digest: str
    extraction_index_digest: str
    mil_dataset_ref: str
    mil_dataset_digest: str
    split_id: str
    split_digest: str
    split_strategy: str
    experiment_config_sha256: str
    labels_sha256: str
    split_table_sha256: str | None
    patient_identity: str
    metric_unit: str
    official_test: tuple[tuple[str, str], ...]
    evaluated_test_slides: int
    evaluated_test_digest: str
    execution_status: ExecutionStatus
    status_reasons: tuple[str, ...]
    limitations: tuple[str, ...]
    schema_version: str = EXPERIMENT_RECORD_SCHEMA

    def __post_init__(self) -> None:
        if self.schema_version != EXPERIMENT_RECORD_SCHEMA:
            raise ProjectProvenanceError(f"unsupported experiment record {self.schema_version!r}")
        if self.metric_unit != METRIC_UNIT:
            raise ProjectProvenanceError(f"the metric unit must be {METRIC_UNIT!r}")
        try:
            identity = PatientIdentity(self.patient_identity)
        except ValueError:
            raise ProjectProvenanceError("the record must name the patient identity") from None
        if identity is PatientIdentity.SLIDE_IS_PATIENT:
            absent = [
                t
                for t in (SLIDE_IS_PATIENT_LIMITATION, SLIDE_LEVEL_METRICS_LIMITATION)
                if t not in self.limitations
            ]
            if absent:
                raise ProjectProvenanceError(
                    "a slide_is_patient experiment must carry its limitations: " + "; ".join(absent)
                )
        if self.split_strategy not in SPLIT_STRATEGIES:
            raise ProjectProvenanceError(f"unknown split strategy {self.split_strategy!r}")
        if isinstance(self.evaluated_test_slides, bool) or self.evaluated_test_slides < 0:
            raise ProjectProvenanceError("evaluated_test_slides must be a non-negative integer")
        facts = dict(self.official_test)
        if self.split_strategy == GENERATED_STRATEGY:
            if self.official_test or self.split_table_sha256 is not None:
                raise ProjectProvenanceError("a generated split has no official test membership")
            if GENERATED_TEST_LIMITATION not in self.limitations:
                raise ProjectProvenanceError(
                    "a generated test partition must be declared as not official"
                )
        else:
            if sorted(facts) != list(OFFICIAL_TEST_KEYS) or self.split_table_sha256 is None:
                raise ProjectProvenanceError(
                    f"a {self.split_strategy} experiment must record the official test "
                    f"membership ({', '.join(OFFICIAL_TEST_KEYS)}) and its split table"
                )
            official, evaluated = int(facts["official_test_slides"]), self.evaluated_test_slides
            if int(facts["official_test_evaluated"]) != evaluated or evaluated > official:
                raise ProjectProvenanceError(
                    f"evaluated test membership ({evaluated}) disagrees with the bound dataset "
                    f"({facts['official_test_evaluated']} of {official} official test slides)"
                )
            if evaluated < official and not any(
                t.startswith(OFFICIAL_TEST_SUBSET_PREFIX) for t in self.limitations
            ):
                raise ProjectProvenanceError(
                    "the evaluated test set is a subset of the official one; the record must "
                    "carry that limitation"
                )
        if (self.execution_status is ExecutionStatus.ENGINEERING) != bool(self.status_reasons):
            raise ProjectProvenanceError("an engineering status needs reasons, and only it")

    @property
    def digest(self) -> str:
        return digest(self)

    @property
    def test_source(self) -> str:
        return "generated" if self.split_strategy == GENERATED_STRATEGY else "official"


def missing_limitations(record: ExperimentRecord, required: tuple[str, ...]) -> list[str]:
    return [t for t in required if t not in record.limitations]


# --------------------------------------------------------------------------- evaluation record


@dataclass(frozen=True, slots=True)
class PartitionEvaluation:
    partition: Partition
    predictions_digest: str
    slides: int
    slide_ids_digest: str
    loss: float
    report: str  # canonical JSON of the existing slide-level ClassificationReport

    def __post_init__(self) -> None:
        if self.partition not in EVALUATION_PARTITIONS or self.slides < 1:
            raise ProjectProvenanceError("an evaluation covers a non-empty validation/test set")
        if not math.isfinite(self.loss):
            raise ProjectProvenanceError("the evaluation loss must be finite")


@dataclass(frozen=True, slots=True)
class EvaluationRecord:
    experiment_identity: str
    experiment_record_digest: str
    checkpoint_id: str
    metric_unit: str
    partitions: tuple[PartitionEvaluation, ...]
    schema_version: str = EVALUATION_RECORD_SCHEMA

    def __post_init__(self) -> None:
        if self.schema_version != EVALUATION_RECORD_SCHEMA:
            raise ProjectProvenanceError(f"unsupported evaluation record {self.schema_version!r}")
        if self.metric_unit != METRIC_UNIT:
            raise ProjectProvenanceError(f"the metric unit must be {METRIC_UNIT!r}")
        order = [p.partition for p in self.partitions]
        if not order or order != [p for p in EVALUATION_PARTITIONS if p in order]:
            raise ProjectProvenanceError("evaluated partitions must be unique, validation first")

    @property
    def digest(self) -> str:
        return digest(self)

    def partition(self, p: Partition) -> PartitionEvaluation | None:
        return next((e for e in self.partitions if e.partition is p), None)


def check_evaluation(experiment: ExperimentRecord, evaluation: EvaluationRecord) -> None:
    """The evaluation belongs to the experiment and evaluated exactly its test membership."""
    if (evaluation.experiment_identity, evaluation.experiment_record_digest) != (
        experiment.experiment_identity,
        experiment.digest,
    ) or evaluation.checkpoint_id != experiment.checkpoint_id:
        raise ProjectProvenanceError("the evaluation record belongs to another experiment")
    test = evaluation.partition(Partition.TEST)
    if test is not None and (test.slides, test.slide_ids_digest) != (
        experiment.evaluated_test_slides,
        experiment.evaluated_test_digest,
    ):
        raise ProjectProvenanceError(
            "the evaluated test predictions do not cover exactly the recorded test membership"
        )


def membership_digest(slide_ids: tuple[str, ...]) -> str:
    return digest(tuple(sorted(slide_ids)))


# --------------------------------------------------------------------------- report


def _official_population(record: ExperimentRecord) -> dict[str, object] | None:
    if not record.official_test:
        return None
    f = dict(record.official_test)
    return {
        "slides": int(f["official_test_slides"]),
        "membership_digest": f["official_test_digest"],
        "not_evaluated": {
            "missing_label": int(f["official_test_missing_label"]),
            "excluded_value": int(f["official_test_excluded_value"]),
            "outside_filters": int(f["official_test_filtered_out"]),
        },
    }


def build_report(
    project: ProjectIdentity,
    config_id: str,
    experiment: ExperimentRecord,
    evaluation: EvaluationRecord,
    metrics: tuple[str, ...],
    reports: dict[str, dict[str, object]],
    selection_metric: str,
) -> dict[str, object]:
    """The facts of one evaluated experiment (`pathology-ai.project-report/1`). `reports` maps
    each evaluated partition to its canonical ClassificationReport; only `metrics` are listed,
    every one labelled slide-level. Rendering beyond Markdown facts is SPEC-011."""
    check_evaluation(experiment, evaluation)
    engineering = experiment.execution_status is ExecutionStatus.ENGINEERING
    partitions: dict[str, object] = {}
    for e in evaluation.partitions:
        r = reports[e.partition.value]
        partitions[e.partition.value] = {
            "slides": e.slides,
            "metric_unit": METRIC_UNIT,
            "loss": e.loss,
            "metrics": {m: r[m] for m in metrics},
            "confusion_matrix": r["confusion_matrix"],
            "classes": r["classes"],
            "predictions_digest": e.predictions_digest,
        }
    return {
        "schema": REPORT_SCHEMA,
        "notice": ("ENGINEERING EVIDENCE ONLY: not a scientific result. " if engineering else "")
        + "Research use only; not a validated diagnostic or biomarker model.",
        "project": {
            "ref": project.ref,
            "display_name": project.display_name,
            "intended_use": project.intended_use.value,
            "config_id": config_id,
        },
        "execution_status": experiment.execution_status.value,
        "status_reasons": list(experiment.status_reasons),
        "experiment": {
            "identity": experiment.experiment_identity,
            "checkpoint_id": experiment.checkpoint_id,
            "science_id": experiment.science_id,
            "record_digest": experiment.digest,
            "evaluation_digest": evaluation.digest,
        },
        "dataset": {
            "ref": experiment.dataset_ref,
            "digest": experiment.dataset_digest,
            "bound_id": experiment.bound_id,
            "mil_dataset_digest": experiment.mil_dataset_digest,
        },
        "metric_unit": METRIC_UNIT,
        "slide_level": SLIDE_LEVEL_STATEMENT,
        "patient_identity": experiment.patient_identity,
        "split": {
            "strategy": experiment.split_strategy,
            "split_id": experiment.split_id,
            "test_partition": experiment.test_source,
        },
        "test_population": {
            "official": _official_population(experiment),
            "evaluated": {
                "slides": experiment.evaluated_test_slides,
                "membership_digest": experiment.evaluated_test_digest,
            },
        },
        "model_selection": {
            "metric": selection_metric,
            "partition": Partition.VALIDATION.value,
            "statement": SELECTION_STATEMENT,
        },
        "partitions": partitions,
        "limitations": list(experiment.limitations),
        "isolation": ISOLATION_STATEMENT,
    }


def _value(v: object) -> str:
    if isinstance(v, dict):
        value = v.get("value")
        return "undefined (" + str(v.get("reason")) + ")" if value is None else f"{value:.4f}"
    return str(v)


def report_markdown(report: dict[str, object]) -> str:
    """Markdown facts of a report: the same values as the JSON, no interpretation."""
    p = report["project"]
    e = report["experiment"]
    d = report["dataset"]
    s = report["split"]
    t = report["test_population"]
    m = report["model_selection"]
    assert isinstance(p, dict) and isinstance(e, dict) and isinstance(d, dict)
    assert isinstance(s, dict) and isinstance(t, dict) and isinstance(m, dict)
    lines = [
        f"# Research project report: {p['ref']}",
        "",
        f"> {report['notice']}",
        "",
        f"- Execution status: **{report['execution_status']}**",
    ]
    lines += [f"  - {r}" for r in report["status_reasons"]]  # type: ignore[attr-defined]
    lines += [
        f"- Project configuration: `{p['config_id']}`; science: `{e['science_id']}`",
        f"- Experiment: `{e['identity']}`; checkpoint `{e['checkpoint_id']}`",
        f"- Dataset: `{d['ref']}` (`{d['digest'][:16]}…`), bound `{d['bound_id']}`",
        f"- Patient identity: `{report['patient_identity']}`",
        f"- Metric unit: **{report['metric_unit']}**. {report['slide_level']}",
        f"- Split: `{s['strategy']}` (`{s['split_id']}`); test partition: {s['test_partition']}",
        f"- Model selection: `{m['metric']}` on {m['partition']}. {m['statement']}",
        "",
        "## Test population",
        "",
    ]
    official, evaluated = t["official"], t["evaluated"]
    assert isinstance(evaluated, dict)
    if isinstance(official, dict):
        nev = official["not_evaluated"]
        assert isinstance(nev, dict)
        lines += [
            f"- Official test slides: {official['slides']} "
            f"(membership `{str(official['membership_digest'])[:16]}…`)",
            f"- Evaluated test slides: {evaluated['slides']}",
            f"- Not evaluated: {nev['missing_label']} missing label, {nev['excluded_value']} "
            f"excluded value, {nev['outside_filters']} outside the filters",
        ]
    else:
        lines += [
            "- No official test partition: the test partition was generated.",
            f"- Evaluated test slides: {evaluated['slides']}",
        ]
    parts = report["partitions"]
    assert isinstance(parts, dict)
    for name, body in parts.items():
        assert isinstance(body, dict)
        lines += ["", f"## {name} ({body['slides']} slides, slide-level)", ""]
        lines += ["| Metric | Value |", "|---|---|"]
        metrics = body["metrics"]
        assert isinstance(metrics, dict)
        lines += [f"| {k} | {_value(v)} |" for k, v in metrics.items()]
        lines += [f"| loss | {float(body['loss']):.4f} |"]
        lines += ["", f"Classes {body['classes']}; confusion matrix {body['confusion_matrix']}"]
    lines += ["", "## Limitations", ""]
    lines += [f"- {x}" for x in report["limitations"]]  # type: ignore[attr-defined]
    lines += ["", "## Isolation", "", str(report["isolation"]), ""]
    return "\n".join(lines)
