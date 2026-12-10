"""The research project service (SPEC-010 Unit 002): one declarative project file drives the
existing stages, through their existing services and contracts.

Commands (writes are below the artifact root):

* `init`: writes a template when no project file exists; otherwise the ownership marker and the
  artifact directories.
* `validate`: reads the project, dataset, binding and pipeline; writes nothing.
* `plan`: also reads existing artifacts; writes nothing and runs nothing.
* `extract`: writes the dataset and bound documents, embedding stores and the extraction index.
* `train`: writes the label and split tables, the generated experiment configuration, the MIL
  dataset and split, the checkpoint and the experiment record.
* `evaluate`: writes predictions and the evaluation record.
* `report`: writes the report facts (JSON and Markdown).

Every command recomputes the effective configuration from the project file. Nothing earlier is
run implicitly: a missing prerequisite is `PROJECT_PREREQUISITE`. Finalized artifacts with the same
identity are reused, never recomputed: an extraction index or finalized store is reused, a
partially written store resumes from its verified chunks (SPEC-005), a published checkpoint of the
same experiment is reused. An interrupted MIL training is not resumed: it restarts from the
beginning (SPEC-009 N-8). Every output is write-once; a different value at an existing location is
refused (`ExperimentConflictError`). Mutating commands hold the project lock and leave operational
attempt records under `runs/attempts/`.

Execution boundaries (C-D1): identity version 1 on CPU only; extraction runs in this process, one
slide at a time, and never acquires a GPU. The SPEC-009 supervisor and its operator-managed mode
are not used and not changed.

Independent instances (Unit 010-004, `infrastructure.instance`): `init` and every mutating command
first run the storage preflight (local filesystems for the artifact root, the instance root and
every read root; ownership, permissions, storage reserve; with `$PATHOLOGY_AI_INSTANCE_ROOT`, the
instance root and its private lock namespace) and refuse with `INSTANCE_PREFLIGHT`. `validate`
reports the preflight. Projects import no GPU inventory: GPU grants (`infrastructure.gpu_grant`)
belong to the supervisor's instance profile.

This module lives in infrastructure because it composes file-backed adapters (as the SPEC-009
orchestration does); the platform and MIL services are injected by the composition root.
"""

from __future__ import annotations

import contextlib
import json
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from application.dataset_service import (
    EXTRACTABLE,
    SCIENTIFIC,
    DatasetService,
    FormatStatus,
    variant_ineligibility,
)
from application.embedding_service import EmbeddingService
from application.imaging_service import ImageBackendRegistry, ImagingService
from application.mil_dataset import MILDatasetService
from application.mil_training import MILTrainingService
from application.registries import EncoderRegistry, InMemoryPipelineRegistry
from application.runner import PipelineRunner
from domain.dataset_contract import DatasetManifest
from domain.embedding import EmbeddingManifest
from domain.errors import (
    DomainError,
    ProjectContractError,
    ProjectPrerequisiteError,
    ProjectProvenanceError,
)
from domain.hashing import canonical_json, short_digest, to_canonical
from domain.ids import ImageId, PipelineId, StageId, Version
from domain.mil import GENERATED_STRATEGY, MILDatasetManifest, Partition, SplitManifest
from domain.modality import KNOWN_MODALITIES
from domain.orchestration import estimate_extraction_bytes, pipeline_digest
from domain.pipeline import ConfigValue, PipelineDefinition, PipelineRef
from domain.research_project import (
    AUTHORIZED_DEVICE,
    EMBED_STAGE,
    GENERATED_TEST_LIMITATION,
    PROJECT_FILE,
    EffectiveConfig,
    EvaluationRecord,
    ExecutionStatus,
    ExperimentRecord,
    ExtractedSlide,
    ExtractionIndex,
    IntendedUse,
    MILSpec,
    OperationalConfig,
    PartitionEvaluation,
    ScientificConfig,
    build_report,
    check_evaluation,
    check_overrides,
    execution_status,
    experiment_name,
    membership_digest,
    missing_limitations,
    report_markdown,
)
from domain.task_binding import BoundDataset, bind
from infrastructure.dataset_sources import (
    load_dataset,
    read_bound,
    sha256_bytes,
    table_bytes,
)
from infrastructure.durable import storage_io
from infrastructure.embedding_store import NumpyEmbeddingStoreProvider
from infrastructure.instance import Preflight, instance_root, preflight
from infrastructure.mil_artifacts import (
    read_dataset,
    read_document,
    read_predictions,
    read_split,
    write_once,
)
from infrastructure.mil_config import LABEL_COLUMNS, build_dataset, build_split
from infrastructure.project_workspace import (
    CachedStoreProvider,
    IndexedStoreCheck,
    ProjectLayout,
    SourceCheck,
    StaleIndexError,
    cache_candidates,
    check_disjoint,
    claim,
    new_attempt_id,
    project_lock,
    read_owner,
    record_attempt,
    require_owned,
    resolve_layout,
    utc_now,
    write_bytes_once,
)
from infrastructure.research_project_sources import (
    ProjectSources,
    experiment_config_bytes,
    experiment_config_document,
    load_project,
    parse_experiment_config,
    sha256_file,
    template,
)
from infrastructure.source_binding import bind_source
from ports import ImageSource

EMBED_OPERATION = "embed.patches"
SPLIT_COLUMNS = ("slide_id", "partition")


class PlatformParts(Protocol):
    """What the service needs from the composition root's platform."""

    @property
    def pipelines(self) -> InMemoryPipelineRegistry: ...

    @property
    def imaging(self) -> ImagingService: ...

    @property
    def runner(self) -> PipelineRunner: ...

    @property
    def encoders(self) -> EncoderRegistry: ...


class BagSource(Protocol):
    def close(self) -> None: ...


class MILParts(Protocol):
    @property
    def datasets(self) -> MILDatasetService: ...

    @property
    def training(self) -> MILTrainingService: ...

    @property
    def bags(self) -> BagSource: ...


PlatformFactory = Callable[[Mapping[str, Path]], PlatformParts]
MILFactory = Callable[[Sequence[Path], Path], MILParts]


def project_file(path: Path) -> Path:
    """`--project` names the project directory or its `research-project.yaml`."""
    path = Path(path)
    return path if path.suffix in (".yaml", ".yml") else path / PROJECT_FILE


@dataclass(frozen=True)
class Prepared:
    sources: ProjectSources
    layout: ProjectLayout
    dataset: DatasetManifest
    bound: BoundDataset
    pipeline: PipelineDefinition
    overrides: tuple[tuple[str, str, ConfigValue], ...]  # effective: researcher + project-set
    config: EffectiveConfig
    encoder_synthetic: bool

    @property
    def science(self) -> ScientificConfig:
        return self.config.scientific


@dataclass(frozen=True)
class ExperimentInputs:
    index: ExtractionIndex
    labels: Path
    labels_sha256: str
    split_table: Path | None
    split_sha256: str | None
    config: Path
    config_sha256: str


def _documents(layout: ProjectLayout, p: Prepared) -> tuple[Path, Path]:
    return (
        layout.output("datasets", f"{p.dataset.manifest_id}.json"),
        layout.output("datasets", f"{p.bound.bound_id}.json"),
    )


def _index_path(p: Prepared) -> Path:
    eligible = tuple((r.slide_id, r.image_id) for r in p.bound.eligible())
    slides = short_digest(
        tuple((sid, iid, p.dataset.slide(sid).sha256) for sid, iid in eligible), "slides", 16
    )
    return p.layout.output("runs", "extractions", f"{p.science.extraction_id}-{slides}.json")


def _experiment_dir(p: Prepared, identity: str) -> Path:
    return p.layout.output("runs", "experiments", identity)


class ResearchProjectService:
    def __init__(
        self,
        *,
        platform: PlatformFactory,
        mil: MILFactory,
        formats: Mapping[str, FormatStatus],
        backends: ImageBackendRegistry | None = None,
        hasher: Callable[[Path], str] = sha256_file,
    ) -> None:
        self._platform = platform
        self._mil = mil
        self._formats = formats
        self._backends = backends
        self._hasher = hasher

    # ------------------------------------------------------------------ preparation

    def _prepare(self, path: Path, platform: PlatformParts | None = None) -> Prepared:
        sources = load_project(project_file(path))
        layout = resolve_layout(sources)
        check_disjoint(layout, sources)
        dataset = load_dataset(sources.dataset_dir)
        if set(sources.roots) != set(dataset.roots):
            raise ProjectContractError(
                f"dataset.roots binds {sorted(sources.roots)}; the dataset declares "
                f"{sorted(dataset.roots)} (each root is bound exactly once)"
            )
        bound = bind(dataset, sources.binding, sources.split)
        platform = platform or self._platform({})
        ex = sources.extraction
        pid, _, version = ex.pipeline.partition("@")
        pipeline = platform.pipelines.get(PipelineRef(PipelineId(pid), Version(version)))
        stages = {str(s.stage_id): s.config_dict() for s in pipeline.stages}
        embed = [s for s in pipeline.stages if s.operation.name == EMBED_OPERATION]
        if len(embed) != 1 or str(embed[0].stage_id) != EMBED_STAGE:
            raise ProjectContractError(
                f"{ex.pipeline} must have exactly one {EMBED_OPERATION} stage named {EMBED_STAGE}"
            )
        cfg = stages[EMBED_STAGE]
        if cfg.get("encoder") != ex.encoder:
            raise ProjectContractError(
                f"{ex.pipeline} declares encoder {cfg.get('encoder')!r}, the project names "
                f"{ex.encoder!r}; an encoder is never substituted (choose the pipeline that "
                "declares it)"
            )
        if cfg.get("identity_version", 1) != 1 or "numerics" in cfg:
            raise ProjectContractError(
                f"{ex.pipeline} declares identity version {cfg.get('identity_version')}; "
                "research projects use version 1 (version 2 is engineering-only)"
            )
        check_overrides(stages, ex.overrides, ex.pipeline)
        own: list[tuple[str, str, ConfigValue]] = []
        if "device" not in cfg:
            raise ProjectContractError(f"{ex.pipeline} declares no {EMBED_STAGE}.device")
        own.append((EMBED_STAGE, "device", sources.resources.device))
        if "checkpoint_sha256" in cfg:
            if ex.checkpoint_sha256 is None:
                raise ProjectContractError(
                    f"encoder {ex.encoder} takes its checkpoint digest from the project: declare "
                    "extraction.encoder.checkpoint {path, sha256}"
                )
            own.append((EMBED_STAGE, "checkpoint_sha256", ex.checkpoint_sha256))
        overrides = tuple(sorted([*ex.overrides, *own], key=lambda o: (o[0], o[1])))
        try:
            synthetic = platform.encoders.resolve(ex.encoder).descriptor.synthetic
        except DomainError as exc:
            raise ProjectContractError(f"extraction.encoder.name: {exc}") from None
        mil_cfg = parse_experiment_config(
            sources.directory / "validate.yaml",
            experiment_config_bytes(
                experiment_config_document(
                    sources,
                    name=experiment_name(bound.binding),
                    dataset_id=dataset.dataset_id.value,
                    dataset_version=dataset.version.value,
                    label_source=bound.dataset_ref,
                    label_source_version=bound.bound_id,
                    labels="labels.csv",
                    split_table=None if sources.split.strategy == GENERATED_STRATEGY else "s.csv",
                )
            ),
        )
        science = ScientificConfig(
            dataset_ref=dataset.ref,
            dataset_digest=dataset.digest,
            binding=bound.binding,
            split=bound.split,
            extraction=ex,
            pipeline_digest=pipeline_digest(pipeline),
            mil=MILSpec(
                architecture=mil_cfg.architecture,
                hyperparameters=mil_cfg.hyperparameters,
                training=mil_cfg.training,
                compatibility_policy=str(sources.mil["compatibility_policy"]),
            ),
            evaluation=sources.evaluation,
            limitations=sources.limitations,
        )
        config = EffectiveConfig(
            scientific=science,
            operational=OperationalConfig(
                project=sources.identity,
                resources=sources.resources,
                source_roots=tuple(sorted(sources.roots)),
                embedding_cache=sources.embedding_cache is not None,
                description=sources.description,
            ),
        )
        return Prepared(sources, layout, dataset, bound, pipeline, overrides, config, synthetic)

    def _status(
        self, p: Prepared, encoder_synthetic: bool
    ) -> tuple[ExecutionStatus, tuple[str, ...]]:
        return execution_status(
            p.sources.identity.intended_use, encoder_synthetic, self._format_notes(p)
        )

    def _format_notes(self, p: Prepared) -> tuple[str, ...]:
        """Declared formats of eligible slides that the scientific path does not accept
        (C-F3): their outputs are engineering evidence, whatever the project declares."""
        svc = DatasetService(self._formats)
        counts = Counter(p.dataset.slide(r.slide_id).format for r in p.bound.eligible())
        return tuple(
            f"{n} slide(s) in format {code}, which is {status.support.value}: engineering "
            "extraction only, not scientifically eligible"
            for code, n in sorted(counts.items())
            if (status := svc.format_status(code)).support not in SCIENTIFIC
        )

    def _require_scientific_inputs(self, p: Prepared) -> None:
        """A research project refuses (C-F3, A17) unverified formats and every file whose
        content variant lacks real-fixture evidence; the files are probed, never decoded. An
        engineering project is not gated here: its status already says engineering."""
        if p.sources.identity.intended_use is not IntendedUse.RESEARCH:
            return
        notes = list(self._format_notes(p))
        if not notes:
            eligible = {r.slide_id for r in p.bound.eligible()}
            svc = DatasetService(self._formats, self._backends, self._hasher)
            checks = svc.check_files(p.dataset, p.sources.roots)
            notes = [n for c in checks if c.slide_id in eligible
                     if (n := variant_ineligibility(c)) is not None]  # fmt: skip
        if notes:
            raise ProjectContractError(
                "the scientific research path refuses inputs without real-fixture evidence ("
                + "; ".join(notes[:10])
                + "); declare project.intended_use: engineering to extract them as "
                "engineering evidence"
            )

    @staticmethod
    def _estimate(p: Prepared) -> int | None:
        """Upper bound of the embedding stores extraction may still write (every eligible slide at
        its patch budget); None when the pipeline declares no embedding dimension."""
        if _index_path(p).exists():
            return 0
        configs = {}
        for stage in (EMBED_STAGE, "plan"):
            definition = p.pipeline.stage(StageId(stage))
            configs[stage] = dict(definition.config) if definition is not None else {}
        for stage, key, value in p.overrides:
            configs.setdefault(stage, {})[key] = value
        embed = configs[EMBED_STAGE]
        dim, budgets = (
            embed.get("embedding_dim"),
            [
                c.get("max_patches")
                for c in configs.values()
                if isinstance(c.get("max_patches"), int)
            ],
        )
        if not isinstance(dim, int) or isinstance(dim, bool) or dim < 1 or not budgets:
            return None
        rows = min(b for b in budgets if isinstance(b, int))
        return len(p.bound.eligible()) * estimate_extraction_bytes(rows, dim)

    @staticmethod
    def _preflight_for(
        sources: ProjectSources, layout: ProjectLayout, estimate: int | None
    ) -> Preflight:
        reads: dict[str, Path] = {"dataset": sources.dataset_dir}
        reads.update({f"wsi root {k}": v for k, v in sources.roots.items()})
        if sources.embedding_cache is not None:
            reads["embedding cache"] = Path(sources.embedding_cache)
        return preflight(
            artifact_root=layout.root,
            read_roots=reads,
            ephemeral_ack=sources.ephemeral_storage_acknowledged,
            estimate_bytes=estimate,
            instance=instance_root(),
        )

    @staticmethod
    def _require_instance(pf: Preflight) -> None:
        pf.require()

    def _summary(self, p: Prepared) -> dict[str, object]:
        b = p.bound
        status, reasons = self._status(p, p.encoder_synthetic)
        return {
            "project": p.sources.identity.ref,
            "config_id": p.config.config_id,
            "science_id": p.science.science_id,
            "extraction_id": p.science.extraction_id,
            "artifact_root": p.layout.relative(p.layout.root),
            "dataset": {"ref": p.dataset.ref, "manifest_id": p.dataset.manifest_id},
            "bound": {
                "bound_id": b.bound_id,
                "task": f"{b.binding.task.task_id}@{b.binding.task.version}",
                "status": dict(sorted(Counter(r.status.value for r in b.records).items())),
                "partitions": dict(
                    sorted(Counter(r.partition.value for r in b.eligible() if r.partition).items())
                ),
                "derivation": dict(b.derivation),
                "limitations": list(b.limitations),
            },
            "extraction": {
                "pipeline": p.sources.extraction.pipeline,
                "pipeline_digest": p.science.pipeline_digest,
                "encoder": p.sources.extraction.encoder,
                "encoder_synthetic": p.encoder_synthetic,
                "overrides": [list(o) for o in p.overrides],
                "identity_version": p.sources.extraction.identity_version,
            },
            "resources": to_canonical(p.sources.resources),
            "execution_status": status.value,
            "status_reasons": list(reasons),
        }

    @contextmanager
    def _command(self, path: Path, command: str) -> Iterator[tuple[Prepared, str]]:
        """Prepare, take the project lock, and record the attempt (operational only)."""
        p = self._prepare(path)
        require_owned(p.layout, p.sources.identity)
        self._require_instance(self._preflight_for(p.sources, p.layout, self._estimate(p)))
        attempt = new_attempt_id()
        with project_lock(p.layout, p.sources.identity):
            base = {
                "command": command,
                "project": p.sources.identity.ref,
                "config_id": p.config.config_id,
                "science_id": p.science.science_id,
            }
            record_attempt(p.layout, attempt, "started", {**base, "at": utc_now()})
            # Every effective value, recorded once per configuration (write-once, path-free).
            write_once(p.layout.output("runs", "configs", f"{p.config.config_id}.json"), p.config)
            write_once(
                p.layout.output("runs", "configs", f"{p.science.science_id}.json"), p.science
            )
            outcome: dict[str, object] = {"outcome": "failed", "code": "INTERRUPTED"}
            try:
                yield p, attempt
                outcome = {"outcome": "succeeded"}
            except DomainError as exc:
                outcome = {"outcome": "refused", "code": exc.code, "message": str(exc)[:500]}
                raise
            finally:
                record_attempt(p.layout, attempt, "finished", {**base, **outcome, "at": utc_now()})

    # ------------------------------------------------------------------ init

    def init(self, path: Path) -> dict[str, object]:
        """Write a template when no project file exists (never overwriting one); otherwise
        claim and lay out the artifact root of a parseable project (idempotent)."""
        file = project_file(path)
        if not file.exists():
            directory = file.parent
            name = directory.resolve().name.lower()
            project_id = name if name.replace("-", "").replace("_", "").isalnum() else "my-project"
            created = write_bytes_once(file, template(project_id))
            return {"status": "template-written" if created else "unchanged", "file": file.name}
        sources = load_project(file)
        layout = resolve_layout(sources)
        check_disjoint(layout, sources)
        self._require_instance(self._preflight_for(sources, layout, None))
        owner = read_owner(layout)
        if owner is not None and owner != sources.identity.project_id:
            claim(layout, sources.identity)  # raises the ownership refusal
        with storage_io("create artifact root", layout.root):
            layout.root.mkdir(parents=True, exist_ok=True)
        with project_lock(layout, sources.identity):
            dirs = claim(layout, sources.identity)
        return {
            "status": "initialized",
            "project": sources.identity.ref,
            "artifact_root": layout.relative(layout.root),
            **dirs,
        }

    # ------------------------------------------------------------------ validate and plan

    def validate(
        self, path: Path, *, check_files: bool = False, verify_checksums: bool = False
    ) -> dict[str, object]:
        """Every refusal that can be detected without extraction or training. Writes nothing."""
        p = self._prepare(path)
        require_owned(p.layout, p.sources.identity)
        blockers = self._blockers(p, verify_checkpoint=verify_checksums)
        files = variants = None
        if check_files or verify_checksums:
            svc = DatasetService(self._formats, self._backends, self._hasher)
            checks = svc.check_files(p.dataset, p.sources.roots, verify_checksums=verify_checksums)
            files = dict(sorted(Counter(c.checksum for c in checks).items()))
            variants = dict(sorted(Counter(c.variant or "<none>" for c in checks).items()))
        pf = self._preflight_for(p.sources, p.layout, self._estimate(p))
        return {
            **self._summary(p),
            "extraction_blockers": blockers,
            "file_checks": files,
            "file_variants": variants,
            "preflight": pf.report(),
        }

    def _blockers(self, p: Prepared, *, verify_checkpoint: bool) -> list[str]:
        """Why extraction would refuse (ADR-010A D7: a slide without a recorded checksum may be
        validated and planned, but not extracted)."""
        out = []
        svc = DatasetService(self._formats)
        for r in p.bound.eligible():
            s = p.dataset.slide(r.slide_id)
            status = svc.format_status(s.format)
            if status.support not in EXTRACTABLE:
                out.append(f"{s.slide_id}: format {s.format} is {status.support.value}")
            if s.sha256 is None:
                out.append(f"{s.slide_id}: no recorded SHA-256")
        ckpt = p.sources.checkpoint_path
        if ckpt is not None:
            if not Path(ckpt).is_file():
                out.append("the encoder checkpoint file does not exist")
            elif (
                verify_checkpoint
                and self._hasher(Path(ckpt)) != p.sources.extraction.checkpoint_sha256
            ):
                out.append("the encoder checkpoint SHA-256 differs from the declared one")
        return out

    def plan(self, path: Path) -> dict[str, object]:
        """Which stages are complete, reusable, missing or blocked. Writes nothing and launches
        nothing; finalized stores are only read."""
        p = self._prepare(path)
        steps: list[dict[str, object]] = []
        owner = read_owner(p.layout)
        initialized = owner == p.sources.identity.project_id
        if owner is not None and not initialized:
            require_owned(p.layout, p.sources.identity)  # refuses
        steps.append({"stage": "init", "status": "done" if initialized else "missing"})
        blockers = self._blockers(p, verify_checkpoint=False)
        index_path = _index_path(p)
        index = self._read_index(p, index_path, None) if index_path.exists() else None
        if index is not None:
            steps.append(
                {
                    "stage": "extract",
                    "status": "reusable",
                    "stores": len(index.slides),
                    "index": p.layout.relative(index_path),
                }  # fmt: skip
            )
        else:
            image_ids = {r.image_id for r in p.bound.eligible()}
            candidates = (
                cache_candidates(p.sources.embedding_cache, image_ids)
                if p.sources.embedding_cache is not None
                else []
            )
            steps.append(
                {
                    "stage": "extract",
                    "status": "blocked" if blockers else "missing",
                    "slides": len(image_ids),
                    "blockers": blockers,
                    "cache_candidates": len(candidates),
                    "note": "a finalized store whose run identity equals this extraction's is "
                    "reused without re-encoding (project store root first, then the read-only "
                    "cache); candidates are verified only during extract",
                }
            )
        train: dict[str, object] = {"stage": "train", "status": "missing"}
        evaluation: dict[str, object] = {"stage": "evaluate", "status": "missing"}
        report: dict[str, object] = {"stage": "report", "status": "missing"}
        if index is not None and initialized:
            ctx = self._experiment_inputs(p, write=False, attempt=None, required=False)
            if ctx is not None:
                mil = self._mil([p.layout.stores, *self._caches(p)], p.layout.checkpoints)
                try:
                    _, dataset, split, identity = self._experiment(p, ctx, mil)
                    found = mil.training.checkpoints.find(identity)
                finally:
                    mil.bags.close()
                train = {
                    "stage": "train",
                    "status": "reusable" if found else "missing",
                    "experiment_identity": identity,
                    "mil_dataset_digest": dataset.digest,
                    "split_id": split.split_id,
                }
                record = _experiment_dir(p, identity) / f"{p.science.science_id}.json"
                ev = _experiment_dir(p, identity) / f"{p.science.science_id}-evaluation.json"
                rep = p.layout.output("reports", identity, f"{p.config.config_id}.json")
                if found and record.exists():
                    evaluation = {
                        "stage": "evaluate",
                        "status": "done" if ev.exists() else "missing",
                    }
                    if ev.exists():
                        report = {
                            "stage": "report",
                            "status": "done" if rep.exists() else "missing",
                        }
        steps += [train, evaluation, report]
        pending = [s["stage"] for s in steps if s["status"] in ("missing", "blocked")]
        return {
            **self._summary(p),
            "steps": steps,
            "next": pending[0] if pending else None,
            "missing_prerequisites": blockers,
        }

    # ------------------------------------------------------------------ extract

    def _caches(self, p: Prepared) -> list[Path]:
        return [] if p.sources.embedding_cache is None else [Path(p.sources.embedding_cache)]

    def _read_index(self, p: Prepared, path: Path, attempt: str | None) -> ExtractionIndex:
        """The extraction index of this configuration. With `attempt` (every command that
        reuses it: extract, train, evaluate, report) it is also verified against the current
        reader and extraction semantics (C-I1): the index names no reader version, so one written
        under other semantics (for example before the Unit 010-003 reader correction) would
        otherwise be reused as-is. Without `attempt` (`plan`) it is only read."""
        index = read_document(ExtractionIndex, path, ProjectProvenanceError)
        expected = [(r.slide_id, r.image_id, p.dataset.slide(r.slide_id).sha256)
                    for r in p.bound.eligible()]  # fmt: skip
        if (
            index.extraction_id != p.science.extraction_id
            or index.dataset_digest != p.dataset.digest
            or [(s.slide_id, s.image_id, s.sha256) for s in index.slides] != expected
        ):
            raise ProjectProvenanceError(f"{path.name} does not describe this extraction")
        if attempt is not None:
            try:
                slides, _, synthetic = self._derive(p, attempt, index)
            except StaleIndexError as exc:
                raise ProjectProvenanceError(
                    f"{path.name} cannot be reused: {exc}. The index was written under other "
                    "reader or extraction semantics (for example before the Unit 010-003 reader "
                    "correction). Nothing was reused, deleted or rewritten. To extract with the "
                    f"current reader, move {p.layout.relative(path)} out of the project (keep it "
                    "as historical evidence) and run extract again, or use a new artifacts.root"
                ) from None
            if self._index(p, slides, synthetic).digest != index.digest:
                raise ProjectProvenanceError(
                    f"{path.name} cannot be reused: its stores now derive another index (run "
                    "identity, content or encoder flag differ); move it out of the project and "
                    "run extract again"
                )
        return index

    def extract(self, path: Path) -> dict[str, object]:
        with self._command(path, "extract") as (p, attempt):
            self._require_scientific_inputs(p)
            dataset_doc, bound_doc = _documents(p.layout, p)
            write_once(dataset_doc, p.dataset)
            write_once(bound_doc, p.bound)
            index_path = _index_path(p)
            if index_path.exists():
                index = self._read_index(p, index_path, attempt)
                return {**self._summary(p), "reused_index": True, "slides": len(index.slides),
                        "index_verified": True,
                        "index": p.layout.relative(index_path)}  # fmt: skip
            slides, fates, synthetic = self._derive(p, attempt, None)
            index = self._index(p, slides, synthetic)
            write_once(index_path, index)
            return {
                **self._summary(p),
                "reused_index": False,
                "slides": len(slides),
                "stores": dict(sorted(fates.items())),
                "index": p.layout.relative(index_path),
                "index_digest": index.digest,
            }

    @staticmethod
    def _index(p: Prepared, slides: list[ExtractedSlide], synthetic: set[bool]) -> ExtractionIndex:
        if len(synthetic) != 1:
            raise ProjectProvenanceError("the stores disagree on the encoder's synthetic flag")
        ex = p.sources.extraction
        return ExtractionIndex(
            extraction_id=p.science.extraction_id,
            dataset_ref=p.dataset.ref,
            dataset_digest=p.dataset.digest,
            pipeline=ex.pipeline,
            pipeline_digest=p.science.pipeline_digest,
            encoder=ex.encoder,
            checkpoint_sha256=ex.checkpoint_sha256,
            overrides=p.overrides,
            encoder_synthetic=next(iter(synthetic)),
            slides=tuple(sorted(slides, key=lambda s: s.slide_id)),
        )

    def _derive(
        self, p: Prepared, attempt: str, expected: ExtractionIndex | None
    ) -> tuple[list[ExtractedSlide], Counter[str], set[bool]]:
        """Run the extraction pipeline over every eligible slide with the current reader,
        pipeline and encoder. With `expected` (index verification, C-I1), every slide must derive
        exactly the store the index names, already finalized: nothing is created, resumed or
        encoded, and the first difference is refused."""
        rows = DatasetService(self._formats).slide_list(p.dataset, p.bound, p.sources.roots)
        ckpt = p.sources.checkpoint_path
        bindings: dict[str, Path] = {}
        if ckpt is not None:
            if not Path(ckpt).is_file():
                raise ProjectPrerequisiteError("the encoder checkpoint file does not exist")
            if self._hasher(Path(ckpt)) != p.sources.extraction.checkpoint_sha256:
                raise ProjectContractError(
                    "the encoder checkpoint SHA-256 differs from the declared one"
                )
            bindings = {p.sources.extraction.encoder: Path(ckpt)}
        platform = self._platform(bindings)
        pipeline = platform.pipelines.get(p.pipeline.ref)
        if pipeline_digest(pipeline) != p.science.pipeline_digest:
            raise ProjectProvenanceError("the pipeline definition changed during the command")
        workspace = p.layout.output("runs", "attempts", attempt)
        with storage_io("create attempt workspace", workspace):
            workspace.mkdir(parents=True, exist_ok=True)
        caches = [NumpyEmbeddingStoreProvider(c) for c in self._caches(p)]
        indexed = {} if expected is None else {s.slide_id: s for s in expected.slides}
        slides: list[ExtractedSlide] = []
        fates, synthetic = Counter[str](), set[bool]()
        for record, row in zip(p.bound.eligible(), rows, strict=True):
            bound_source = bind_source(
                Path(row["source"]), row["sha256"], workspace, what=f"slide {record.slide_id}"
            )
            with bound_source:
                provider = CachedStoreProvider(
                    NumpyEmbeddingStoreProvider(
                        p.layout.stores, observer=SourceCheck(bound_source)
                    ),
                    caches,
                )
                chosen: CachedStoreProvider | IndexedStoreCheck = provider
                if expected is not None:
                    chosen = IndexedStoreCheck(provider, indexed[record.slide_id])
                service = EmbeddingService(
                    imaging=platform.imaging,
                    runner=platform.runner,
                    stores=lambda _out, prov=chosen: prov,  # type: ignore[misc]
                )
                source = ImageSource(
                    ImageId(row["image_id"]), bound_source.reader_path, KNOWN_MODALITIES["wsi"]
                )
                outcome = service.run(source, pipeline, p.layout.stores, overrides=p.overrides)
                bound_source.check()
            m = outcome.manifest
            if not isinstance(m, EmbeddingManifest):
                raise ProjectContractError("research projects produce identity-version-1 stores")
            store_id = m.store.store_id
            metrics = outcome.payload.metrics
            fates[
                "reused_from_cache"
                if store_id in provider.reused_from_cache
                else "reused_in_project"
                if metrics.reused_finalized_store
                else "resumed"
                if metrics.patches_resumed
                else "created"
            ] += 1
            synthetic.add(m.encoder.synthetic)
            slides.append(
                ExtractedSlide(
                    slide_id=record.slide_id,
                    image_id=row["image_id"],
                    sha256=row["sha256"],
                    store_id=store_id,
                    run_identity=m.run_identity,
                    content_digest=m.content_digest,
                    rows=m.row_count,
                )
            )
        with contextlib.suppress(OSError):
            workspace.rmdir()  # only if empty: bound views are removed as each slide ends
        return slides, fates, synthetic

    # ------------------------------------------------------------------ train

    def _experiment_inputs(
        self, p: Prepared, *, write: bool, attempt: str | None, required: bool = True
    ) -> ExperimentInputs | None:
        """The SPEC-007 inputs generated from the bound dataset and the extraction index:
        content-addressed, deterministic, and (when `write` is false) required to exist with
        exactly the bytes this configuration generates. With `attempt`, the index is verified
        against the current reader first (`_read_index`)."""
        index_path = _index_path(p)
        if not index_path.exists():
            if not required:
                return None
            raise ProjectPrerequisiteError("no extraction for this configuration; run extract")
        index = self._read_index(p, index_path, attempt)
        labels_data = table_bytes(
            LABEL_COLUMNS, DatasetService.label_table(p.bound, index.store_map())
        )
        labels = p.layout.output("datasets", f"labels-{sha256_bytes(labels_data)[:16]}.csv")
        split_data = split_path = None
        if p.bound.split.strategy != GENERATED_STRATEGY:
            split_data = table_bytes(SPLIT_COLUMNS, DatasetService.split_table(p.bound))
            split_path = p.layout.output("splits", f"split-{sha256_bytes(split_data)[:16]}.csv")
        config_data = experiment_config_bytes(
            experiment_config_document(
                p.sources,
                name=experiment_name(p.bound.binding),
                dataset_id=p.dataset.dataset_id.value,
                dataset_version=p.dataset.version.value,
                label_source=p.bound.dataset_ref,
                label_source_version=p.bound.bound_id,
                labels=f"../../datasets/{labels.name}",
                split_table=None if split_path is None else f"../../splits/{split_path.name}",
            )
        )
        config = p.layout.output(
            "runs", "configs", f"experiment-{sha256_bytes(config_data)[:16]}.yaml"
        )
        files = [(labels, labels_data), (config, config_data)]
        if split_path is not None and split_data is not None:
            files.append((split_path, split_data))
        for target, data in files:
            if write:
                write_bytes_once(target, data)
            elif not target.exists():
                if not required:
                    return None
                raise ProjectPrerequisiteError(f"{target.name} is absent; run train")
            elif target.read_bytes() != data:
                raise ProjectProvenanceError(
                    f"{target.name} differs from what this project generates"
                )
        return ExperimentInputs(
            index=index,
            labels=labels,
            labels_sha256=sha256_bytes(labels_data),
            split_table=split_path,
            split_sha256=None if split_data is None else sha256_bytes(split_data),
            config=config,
            config_sha256=sha256_bytes(config_data),
        )

    def _experiment(
        self, p: Prepared, ctx: ExperimentInputs, mil: MILParts
    ) -> tuple[Any, MILDatasetManifest, SplitManifest, str]:
        """Through the existing loader and builders, exactly as `pathology-ai-mil` would."""
        cfg = parse_experiment_config(ctx.config, ctx.config.read_bytes())
        if cfg.identity_version != 1 or cfg.training.device != AUTHORIZED_DEVICE:
            raise ProjectContractError("research projects train identity version 1 on cpu")
        dataset = build_dataset(mil.datasets, cfg)
        split = build_split(mil.datasets, cfg, dataset)
        exp = mil.training.experiment(
            name=cfg.name,
            dataset=dataset,
            split=split,
            architecture=cfg.architecture,
            hyperparameters=cfg.hyperparameters,
            training=cfg.training,
            accepted_key=cfg.accepted_key,
        )
        return exp, dataset, split, exp.identity

    def _limitations(self, p: Prepared) -> tuple[str, ...]:
        notes = [*p.bound.limitations, *p.sources.limitations]
        if p.bound.split.strategy == GENERATED_STRATEGY:
            notes.append(GENERATED_TEST_LIMITATION)
        return tuple(dict.fromkeys(notes))

    def train(self, path: Path) -> dict[str, object]:
        with self._command(path, "train") as (p, attempt):
            # Re-checked: an extraction index may come from an engineering run of this project.
            self._require_scientific_inputs(p)
            ctx = self._experiment_inputs(p, write=True, attempt=attempt)
            assert ctx is not None
            mil = self._mil([p.layout.stores, *self._caches(p)], p.layout.checkpoints)
            try:
                exp, dataset, split, identity = self._experiment(p, ctx, mil)
                write_once(p.layout.output("datasets", f"mil-{dataset.digest[:32]}.json"), dataset)
                write_once(p.layout.output("splits", f"{split.split_id}.json"), split)
                outcome = mil.training.train(exp, dataset, split)
            finally:
                mil.bags.close()
            c = outcome.checkpoint
            status, reasons = self._status(p, ctx.index.encoder_synthetic)
            test = split.members(Partition.TEST)
            derivation = dict(p.bound.derivation)
            record = ExperimentRecord(
                experiment_identity=identity,
                checkpoint_id=c.checkpoint_id,
                checkpoint_digest=c.digest,
                science_id=p.science.science_id,
                scientific_digest=p.science.digest,
                dataset_ref=p.dataset.ref,
                dataset_digest=p.dataset.digest,
                bound_id=p.bound.bound_id,
                bound_digest=p.bound.digest,
                extraction_index_digest=ctx.index.digest,
                mil_dataset_ref=dataset.ref,
                mil_dataset_digest=dataset.digest,
                split_id=split.split_id,
                split_digest=split.digest,
                split_strategy=p.bound.split.strategy,
                experiment_config_sha256=ctx.config_sha256,
                labels_sha256=ctx.labels_sha256,
                split_table_sha256=ctx.split_sha256,
                patient_identity=derivation["patient_identity"],
                metric_unit=derivation["metric_unit"],
                official_test=tuple(
                    sorted((k, v) for k, v in derivation.items() if k.startswith("official_test_"))
                ),
                evaluated_test_slides=len(test),
                evaluated_test_digest=membership_digest(test),
                execution_status=status,
                status_reasons=reasons,
                limitations=self._limitations(p),
            )
            path_ = _experiment_dir(p, identity) / f"{p.science.science_id}.json"
            write_once(path_, record)
            h = c.history
            return {
                **self._summary(p),
                "experiment_identity": identity,
                "checkpoint_id": c.checkpoint_id,
                "reused_checkpoint": outcome.reused,
                "epochs_run": len(h.epochs),
                "best_epoch": h.best_epoch,
                "selection_metric": h.selection_metric,
                "mil_dataset_digest": dataset.digest,
                "split_id": split.split_id,
                "experiment_record": p.layout.relative(path_),
                "generated": {
                    "experiment_config": p.layout.relative(ctx.config),
                    "labels": p.layout.relative(ctx.labels),
                    "split_table": None
                    if ctx.split_table is None
                    else p.layout.relative(ctx.split_table),
                },
            }

    # ------------------------------------------------------------------ evaluate and report

    def _trained(
        self, p: Prepared, attempt: str
    ) -> tuple[
        ExperimentInputs, Any, MILDatasetManifest, SplitManifest, ExperimentRecord, MILParts
    ]:
        """The written experiment of this configuration, verified; never trains."""
        ctx = self._experiment_inputs(p, write=False, attempt=attempt)
        assert ctx is not None
        mil = self._mil([p.layout.stores, *self._caches(p)], p.layout.checkpoints)
        try:
            exp, dataset, split, identity = self._experiment(p, ctx, mil)
            for doc, value in (
                (p.layout.output("datasets", f"mil-{dataset.digest[:32]}.json"), dataset),
                (p.layout.output("splits", f"{split.split_id}.json"), split),
            ):
                if not doc.exists():
                    raise ProjectPrerequisiteError(f"{doc.name} is absent; run train")
                written = read_dataset(doc) if value is dataset else read_split(doc)
                if written.digest != value.digest:
                    raise ProjectProvenanceError(f"{doc.name} differs from this configuration")
            checkpoint = mil.training.checkpoints.find(identity)
            if checkpoint is None:
                raise ProjectPrerequisiteError(
                    f"no checkpoint for experiment {identity}; run train (evaluate never trains)"
                )
            path_ = _experiment_dir(p, identity) / f"{p.science.science_id}.json"
            if not path_.exists():
                raise ProjectPrerequisiteError(f"no experiment record for {identity}; run train")
            record = read_document(ExperimentRecord, path_, ProjectProvenanceError)
            self._check_record(
                p, record, ctx, dataset, split, checkpoint.checkpoint_id, checkpoint.digest
            )
        except BaseException:
            mil.bags.close()
            raise
        return ctx, exp, dataset, split, record, mil

    def _check_record(
        self,
        p: Prepared,
        record: ExperimentRecord,
        ctx: ExperimentInputs,
        dataset: MILDatasetManifest,
        split: SplitManifest,
        checkpoint_id: str,
        checkpoint_digest: str,
    ) -> None:
        """The record still describes these artifacts, and every limitation of the bound
        dataset and the project survived (C-D5)."""
        expected = {
            "science_id": p.science.science_id,
            "bound_digest": p.bound.digest,
            "extraction_index_digest": ctx.index.digest,
            "mil_dataset_digest": dataset.digest,
            "split_digest": split.digest,
            "checkpoint_id": checkpoint_id,
            "checkpoint_digest": checkpoint_digest,
            "experiment_config_sha256": ctx.config_sha256,
            "labels_sha256": ctx.labels_sha256,
            "split_table_sha256": ctx.split_sha256,
        }
        wrong = [k for k, v in expected.items() if getattr(record, k) != v]
        if wrong:
            raise ProjectProvenanceError(f"the experiment record disagrees on {', '.join(wrong)}")
        bound = read_bound(_documents(p.layout, p)[1])
        lost = missing_limitations(record, self._limitations(p)) + missing_limitations(
            record, bound.limitations
        )
        facts = dict(bound.derivation)
        if lost or (record.patient_identity, record.metric_unit) != (
            facts["patient_identity"],
            facts["metric_unit"],
        ):
            raise ProjectProvenanceError(
                "the experiment record dropped scientific facts of its bound dataset: "
                + "; ".join(lost or ["patient identity or metric unit"])
            )

    def evaluate(self, path: Path) -> dict[str, object]:
        with self._command(path, "evaluate") as (p, attempt):
            _, _, dataset, split, record, mil = self._trained(p, attempt)
            target = _experiment_dir(p, record.experiment_identity) / (
                f"{p.science.science_id}-evaluation.json"
            )
            if target.exists():  # finalized: verified and reused, never recomputed
                mil.bags.close()
                done = read_document(EvaluationRecord, target, ProjectProvenanceError)
                check_evaluation(record, done)
                return {
                    **self._summary(p),
                    "experiment_identity": record.experiment_identity,
                    "evaluation_record": p.layout.relative(target),
                    "reused_evaluation": True,
                }
            results, summary = [], {}
            try:
                for partition in p.science.evaluation.partitions:
                    ids = split.members(partition)
                    if not ids:
                        raise ProjectContractError(
                            f"evaluation.partitions names {partition.value}, which is empty in "
                            "this split"
                        )
                    outcome = mil.training.evaluate(
                        record.experiment_identity, dataset, split, partition
                    )
                    m = outcome.predictions
                    write_once(
                        p.layout.output(
                            "predictions", record.experiment_identity, f"{partition.value}.json"
                        ),
                        m,
                    )
                    results.append(
                        PartitionEvaluation(
                            partition=partition,
                            predictions_digest=m.content_digest,
                            slides=len(m.predictions),
                            slide_ids_digest=membership_digest(
                                tuple(x.slide_id for x in m.predictions)
                            ),
                            loss=outcome.loss,
                            report=canonical_json(outcome.report),
                        )
                    )
                    summary[partition.value] = {
                        "slides": len(m.predictions),
                        "metric_unit": record.metric_unit,
                        "metrics": {
                            k: to_canonical(outcome.report.metric(k))
                            for k in p.science.evaluation.metrics
                        },
                    }
            finally:
                mil.bags.close()
            evaluation = EvaluationRecord(
                experiment_identity=record.experiment_identity,
                experiment_record_digest=record.digest,
                checkpoint_id=record.checkpoint_id,
                metric_unit=record.metric_unit,
                partitions=tuple(results),
            )
            check_evaluation(record, evaluation)
            write_once(target, evaluation)
            return {
                **self._summary(p),
                "experiment_identity": record.experiment_identity,
                "evaluation_record": p.layout.relative(target),
                "reused_evaluation": False,
                "partitions": summary,
            }

    def report(self, path: Path) -> dict[str, object]:
        with self._command(path, "report") as (p, attempt):
            _, _, dataset, split, record, mil = self._trained(p, attempt)
            mil.bags.close()
            target = _experiment_dir(p, record.experiment_identity) / (
                f"{p.science.science_id}-evaluation.json"
            )
            if not target.exists():
                raise ProjectPrerequisiteError(
                    "no evaluation for this experiment; run evaluate (report never evaluates)"
                )
            evaluation = read_document(EvaluationRecord, target, ProjectProvenanceError)
            check_evaluation(record, evaluation)
            reports: dict[str, dict[str, object]] = {}
            for e in evaluation.partitions:
                m = read_predictions(
                    p.layout.output(
                        "predictions", record.experiment_identity, f"{e.partition.value}.json"
                    )
                )
                if (
                    m.content_digest != e.predictions_digest
                    or m.dataset_digest != record.mil_dataset_digest
                    or m.split_digest != record.split_digest
                    or m.checkpoint_id != record.checkpoint_id
                ):
                    raise ProjectProvenanceError(
                        f"the {e.partition.value} predictions do not belong to this evaluation"
                    )
                body = json.loads(e.report)
                assert isinstance(body, dict)
                reports[e.partition.value] = body
            facts = build_report(
                p.sources.identity,
                p.config.config_id,
                record,
                evaluation,
                p.science.evaluation.metrics,
                reports,
                p.science.mil.training.early_stopping.metric,
            )
            base = p.layout.output("reports", record.experiment_identity, p.config.config_id)
            write_once(base.with_suffix(".json"), facts)
            write_bytes_once(base.with_suffix(".md"), report_markdown(facts).encode("utf-8"))
            return {
                **self._summary(p),
                "experiment_identity": record.experiment_identity,
                "report": p.layout.relative(base.with_suffix(".json")),
                "markdown": p.layout.relative(base.with_suffix(".md")),
                "execution_status": record.execution_status.value,
                "limitations": len(record.limitations),
                "split": split.split_id,
                "mil_dataset": dataset.digest,
            }
