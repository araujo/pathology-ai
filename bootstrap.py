"""Composition root: wires ports to concrete adapters and synthetic plugins.

This is the only module allowed to import every layer.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from application.analysis_service import AnalysisService
from application.embedding_service import EmbeddingService
from application.imaging_service import ImageBackendRegistry, ImagingService
from application.mil_dataset import MILDatasetService
from application.mil_training import MILTrainingService
from application.model_operations import ModelInvocationOperation
from application.preprocessing_service import WSI_PREPROCESSING_TASK, PreprocessingService
from application.project_service import ProjectRunner, ProjectServices
from application.registries import (
    EncoderRegistry,
    InMemoryArtifactStore,
    InMemoryDatasetRepository,
    InMemoryModelRegistry,
    InMemoryPipelineRegistry,
    InMemoryProvenanceStore,
    InMemoryTaskRegistry,
    MILArchitectureRegistry,
    OperationRegistry,
    PreprocessingRegistry,
    ReaderRegistry,
)
from application.runner import PipelineRunner
from domain.image import ChannelOrder
from domain.mil import MILDatasetManifest, SplitManifest
from domain.orchestration import (
    ExtractionWork,
    JobKind,
    JobSpec,
    MILWork,
    Slot,
    StorageReserve,
    pipeline_digest,
)
from domain.pipeline import PipelineDefinition, ResourceBudget
from domain.project import ProjectDefinition
from domain.reading import ReadLimits
from infrastructure.config import load_pipeline, load_project
from infrastructure.embedding_store import NumpyEmbeddingStoreProvider
from infrastructure.imaging.integrity import PartialContentFingerprinter
from infrastructure.mil_artifacts import DirectoryCheckpointStore
from infrastructure.mil_bags import NumpyBagSource
from infrastructure.mil_config import MILExperimentConfig
from infrastructure.research_project_service import ResearchProjectService
from infrastructure.runtime import (
    InlineJobExecutor,
    LocalEnvironmentProbe,
    SystemClock,
)
from infrastructure.supervisor import Supervisor, SupervisorConfig
from infrastructure.worker import WorkerRuntime, WorkloadHooks, WorkloadOutcome
from plugins.embedding.operations import EmbeddingOperation
from plugins.embedding.reference import ReferenceProjectionFactory
from plugins.imaging.czi import CziBackend
from plugins.imaging.openslide import OpenSlideBackend
from plugins.mil import ATTENTION_MIL, MEAN_POOLING, TorchMILFactory
from plugins.mil.batching import NumpyBatchBuilder
from plugins.models.checkpoints import CheckpointLocator
from plugins.models.fixture import TorchFixtureFactory
from plugins.models.runtime_profile import RuntimeProfileObserver
from plugins.models.uni import UniFactory
from plugins.preprocessing.detection import SaturationOtsuDetector
from plugins.preprocessing.operations import (
    PatchExtractionOperation,
    PatchPlanOperation,
    TissueDetectionOperation,
)
from plugins.synthetic import catalog
from plugins.synthetic.imaging import SyntheticSlideReader
from plugins.synthetic.models import (
    SyntheticAttentionAggregator,
    SyntheticDirectSegmenter,
    SyntheticPatchEncoder,
)
from plugins.synthetic.operations import GridPatchOperation, TissueThresholdOperation
from ports import Clock, JobExecutor, NumericalContextProvider

ROOT_ENV_VAR = "PATHOLOGY_AI_ROOT"
# In a source checkout this module sits next to `pipelines/` and `projects/`; in an
# installed wheel it sits in site-packages, where those definitions are not shipped.
_MODULE_DIR = Path(__file__).resolve().parent


class DefinitionsRootError(FileNotFoundError):
    """No directory holding `pipelines/` and `projects/` could be resolved."""


def _has_definitions(root: Path) -> bool:
    return (root / "pipelines").is_dir() and (root / "projects").is_dir()


def resolve_definitions_root(root: Path | None = None) -> Path:
    """Directory holding `pipelines/` and `projects/`.

    Resolution order: the explicit `root`, then `$PATHOLOGY_AI_ROOT`, then the source
    checkout containing this module. The current working directory is never used, and an
    explicitly configured location that lacks the definitions is an error, not a fallback.
    """
    env = os.environ.get(ROOT_ENV_VAR)
    if root is not None or env:
        source = "root argument" if root is not None else f"${ROOT_ENV_VAR}"
        candidate = Path(root if root is not None else str(env)).expanduser().resolve()
        if not _has_definitions(candidate):
            raise DefinitionsRootError(
                f"{source} {candidate} must contain pipelines/ and projects/ directories"
            )
        return candidate
    if _has_definitions(_MODULE_DIR):
        return _MODULE_DIR
    raise DefinitionsRootError(
        "pipelines/ and projects/ are not packaged with the installed framework; "
        f"pass --root PATH or set ${ROOT_ENV_VAR} to a directory containing them"
    )


@dataclass
class Platform:
    datasets: InMemoryDatasetRepository
    tasks: InMemoryTaskRegistry
    pipelines: InMemoryPipelineRegistry
    preprocessing: PreprocessingRegistry
    models: InMemoryModelRegistry
    operations: OperationRegistry
    readers: ReaderRegistry
    artifacts: InMemoryArtifactStore
    provenance: InMemoryProvenanceStore
    runner: PipelineRunner
    projects: ProjectRunner
    analysis: AnalysisService
    project_definitions: dict[str, ProjectDefinition]
    imaging: ImagingService
    preprocessing_runs: PreprocessingService
    embedding_runs: EmbeddingService
    encoders: EncoderRegistry


def build_platform(
    root: Path | None = None,
    *,
    clock: Clock | None = None,
    executor: JobExecutor | None = None,
    reader_channel_order: ChannelOrder = ChannelOrder.RGB,
    budget: ResourceBudget | None = None,
    read_limits: ReadLimits | None = None,
    checkpoints: Mapping[str, Path] | None = None,
) -> Platform:
    """`checkpoints` binds encoder names to local checkpoint files (operational configuration,
    merged over `$PATHOLOGY_AI_CHECKPOINTS`); paths never enter configs or identities."""
    datasets = InMemoryDatasetRepository()
    tasks = InMemoryTaskRegistry()
    pipelines = InMemoryPipelineRegistry()
    preprocessing = PreprocessingRegistry()
    models = InMemoryModelRegistry()
    operations = OperationRegistry()
    readers = ReaderRegistry()
    artifacts = InMemoryArtifactStore()
    provenance = InMemoryProvenanceStore()

    for contract in catalog.ALL_CONTRACTS:
        preprocessing.add(contract)
    for task in catalog.ALL_TASKS:
        tasks.add(task)
    tasks.add(WSI_PREPROCESSING_TASK)
    for model in catalog.ALL_MODELS:
        models.register_definition(model, catalog.artifact_for(model))
    models.register_plugin(SyntheticPatchEncoder(catalog.ENCODER))
    models.register_plugin(SyntheticAttentionAggregator(catalog.LUNG_AGGREGATOR))
    models.register_plugin(SyntheticAttentionAggregator(catalog.COLORECTAL_AGGREGATOR))
    models.register_plugin(SyntheticDirectSegmenter(catalog.SKIN_SEGMENTER))
    # VOLUME_SEGMENTER intentionally has no plugin: volumetric execution is out of scope.

    for ds in catalog.synthetic_datasets():
        datasets.add_definition(ds.definition)
        for image in ds.images:
            datasets.add_image(image)
        datasets.add_version(ds.version)
        for label in ds.labels:
            datasets.add_label(label)

    operations.add(TissueThresholdOperation())
    operations.add(GridPatchOperation())
    operations.add(ModelInvocationOperation())
    readers.register(SyntheticSlideReader(reader_channel_order))
    # Real-WSI preprocessing (SPEC-004): reader-neutral operations; the detector is replaceable.
    detector = SaturationOtsuDetector()
    operations.add(TissueDetectionOperation({detector.name: detector}))
    operations.add(PatchPlanOperation())
    operations.add(PatchExtractionOperation())
    # Streaming patch embedding (SPEC-005): encoders are selected by name; the NumPy reference
    # encoder is a synthetic architectural fixture. Stores are created per run (EmbeddingService).
    # Foundation-model encoders (SPEC-006) register here too. Their runtime (torch, timm) is
    # imported only when an encoder is created, and their weights come only from locally bound,
    # digest-pinned files.
    locator = CheckpointLocator.from_environment().overridden_by(dict(checkpoints or {}))
    encoders = EncoderRegistry()
    encoders.register(ReferenceProjectionFactory())
    encoders.register(TorchFixtureFactory(locator))
    encoders.register(UniFactory(locator))
    operations.add(EmbeddingOperation(encoders))

    root = resolve_definitions_root(root)
    for path in sorted((root / "pipelines").glob("*.yaml")):
        definition = load_pipeline(path)
        validate_declared_identity(definition, path.name)
        pipelines.add(definition)
    project_definitions = {
        p.namespace: p
        for p in (load_project(path) for path in sorted((root / "projects").rglob("project.yaml")))
    }

    # Real-image readers (SPEC-003). Optional backends register even when their extra is not
    # installed: resolution then reports READER_BACKEND_UNAVAILABLE instead of misreading.
    image_backends = build_image_backends()
    # The same backend instances also serve the runner, keyed by the format codes they claim.
    for backend in image_backends.backends():
        readers.register(backend)

    runner = PipelineRunner(
        operations=operations,
        readers=readers,
        models=models,
        artifacts=artifacts,
        provenance=provenance,
        clock=clock or SystemClock(),
        environment=LocalEnvironmentProbe(),
    )
    projects = ProjectRunner(
        ProjectServices(datasets, tasks, pipelines, preprocessing, runner), budget
    )
    imaging = build_imaging_service(
        backends=image_backends, artifacts=artifacts, clock=clock, limits=read_limits
    )
    return Platform(
        datasets=datasets,
        tasks=tasks,
        pipelines=pipelines,
        preprocessing=preprocessing,
        models=models,
        operations=operations,
        readers=readers,
        artifacts=artifacts,
        provenance=provenance,
        runner=runner,
        projects=projects,
        analysis=AnalysisService(projects, executor or InlineJobExecutor()),
        project_definitions=project_definitions,
        imaging=imaging,
        preprocessing_runs=PreprocessingService(imaging=imaging, runner=runner),
        embedding_runs=EmbeddingService(
            imaging=imaging, runner=runner, stores=NumpyEmbeddingStoreProvider
        ),
        encoders=encoders,
    )


def build_imaging_service(
    *,
    backends: ImageBackendRegistry | None = None,
    artifacts: InMemoryArtifactStore | None = None,
    clock: Clock | None = None,
    limits: ReadLimits | None = None,
) -> ImagingService:
    """Real-image ingestion only; needs no pipeline or project definitions."""
    return ImagingService(
        backends=backends or build_image_backends(),
        fingerprinter=PartialContentFingerprinter(),
        artifacts=artifacts or InMemoryArtifactStore(),
        clock=clock or SystemClock(),
        environment=LocalEnvironmentProbe(),
        limits=limits,
    )


def build_image_backends() -> ImageBackendRegistry:
    backends = ImageBackendRegistry()
    backends.register(CziBackend())
    backends.register(OpenSlideBackend())
    return backends


# --------------------------------------------------------------------------- MIL (SPEC-007)


@dataclass
class MILServices:
    """Dataset-level MIL workflows over finalized embedding stores (no pipeline runner)."""

    architectures: MILArchitectureRegistry
    bags: NumpyBagSource
    datasets: MILDatasetService
    training: MILTrainingService


def build_mil_architectures() -> MILArchitectureRegistry:
    """MIL architectures by name. Listing them imports no framework."""
    registry = MILArchitectureRegistry()
    registry.register(TorchMILFactory(MEAN_POOLING))
    registry.register(TorchMILFactory(ATTENTION_MIL))
    return registry


def validate_declared_identity(definition: PipelineDefinition, where: str) -> None:
    """Load-time validation of declarative identity settings (SPEC-009 Unit 003, I-9): every
    `embed.patches` stage must declare a valid `identity_version` / `numerics` combination,
    and v2 definitions must use `strict-fp32@1` on CPU or MPS (CUDA is not authorized)."""
    from domain.errors import ModelInputContractError
    from plugins.embedding.operations import EMBED_PATCHES, validate_identity_config

    for stage in definition.stages:
        if stage.operation == EMBED_PATCHES:
            try:
                validate_identity_config(stage.config_dict(), declarative=True)
            except ModelInputContractError as exc:
                raise ModelInputContractError(f"{where}, stage {stage.stage_id}: {exc}") from None


def _numerical_contexts() -> NumericalContextProvider | None:
    """The torch numerical context provider, or None when torch is not installed."""
    try:
        from plugins.models.numerics import NumericalContexts
    except ModuleNotFoundError:
        return None
    return NumericalContexts()


def build_mil(store_roots: Sequence[Path], checkpoint_root: Path) -> MILServices:
    """`store_roots` hold finalized embedding stores; `checkpoint_root` receives checkpoints.

    Both are operational locations: they never enter a dataset, split, experiment or
    checkpoint identity."""
    architectures = build_mil_architectures()
    bags = NumpyBagSource(store_roots)
    return MILServices(
        architectures=architectures,
        bags=bags,
        datasets=MILDatasetService(bags),
        training=MILTrainingService(
            bags=bags,
            batches=NumpyBatchBuilder(),
            architectures=architectures,
            checkpoints=DirectoryCheckpointStore(checkpoint_root),
            # Identity version 2 observes the real runtime; never a configured profile.
            observer=RuntimeProfileObserver(),
            # Strict numerics (SPEC-009 Unit 003): the process-wide numerical context.
            numerics=_numerical_contexts(),
        ),
    )


# --------------------------------------------------------------- orchestration (SPEC-009 Unit 004)


def mil_dataset(services: MILServices, cfg: MILExperimentConfig) -> MILDatasetManifest:
    """The dataset a `mil-experiment-config` declares (labels file, stores, policy)."""
    from infrastructure.mil_config import build_dataset

    return build_dataset(services.datasets, cfg)


def mil_split(
    services: MILServices, cfg: MILExperimentConfig, dataset: MILDatasetManifest
) -> SplitManifest:
    from infrastructure.mil_config import build_split

    return build_split(services.datasets, cfg, dataset)


class ExtractionWorkload:
    """One WSI through a declarative v2 pipeline, inside a worker process."""

    def __init__(self, root: Path | None, checkpoints: Mapping[str, Path] | None = None) -> None:
        self._root = root
        self._checkpoints = checkpoints

    def run(self, job: JobSpec, slot: Slot, hooks: WorkloadHooks) -> WorkloadOutcome:
        from domain.errors import JobSpecError
        from domain.ids import ImageId, PipelineId, Version
        from domain.modality import KNOWN_MODALITIES
        from domain.pipeline import PipelineRef
        from infrastructure.authorizations import hardware_validation_authorization
        from plugins.embedding.operations import HARDWARE_VALIDATION_EXTRA
        from ports import EmbeddingBagPayloadV2, ImageSource

        work = job.work
        assert isinstance(work, ExtractionWork)
        platform = build_platform(self._root, checkpoints=self._checkpoints)
        pid, _, version = work.pipeline.partition("@")
        pipeline = platform.pipelines.get(PipelineRef(PipelineId(pid), Version(version)))
        if pipeline_digest(pipeline) != work.pipeline_digest:
            raise JobSpecError(
                f"pipeline {work.pipeline} changed since the job was submitted; resubmit"
            )
        extras: dict[str, object] = {}
        if job.authorization is not None:
            extras[HARDWARE_VALIDATION_EXTRA] = hardware_validation_authorization(
                resolve_definitions_root(self._root), job.authorization
            )
        service = EmbeddingService(
            imaging=platform.imaging,
            runner=platform.runner,
            stores=lambda out: NumpyEmbeddingStoreProvider(out, observer=hooks),
        )
        # The reader opens only the worker's bound view of the verified bytes, never the job's
        # path (Unit 005-A, Q-V10). The path never enters an identity or provenance.
        if hooks.source_path is None:
            raise JobSpecError("orchestrated extraction reads only a bound view of its source")
        source = ImageSource(ImageId(work.image_id), hooks.source_path, KNOWN_MODALITIES["wsi"])
        outcome = service.run(
            source,
            pipeline,
            Path(work.output_root),
            scene=work.scene,
            backend=work.backend,
            overrides=[*work.overrides, ("embed", "device", slot.device)],
            extras=extras,
        )
        payload = outcome.payload
        if not isinstance(payload, EmbeddingBagPayloadV2):
            raise JobSpecError("orchestrated extraction must produce a v2 store")
        m = payload.manifest
        hooks.artifact(m.store.store_id)
        return WorkloadOutcome(
            m.store.store_id,
            work.output_root,
            {
                "content_digest": m.content_digest,
                "run_identity": m.run_identity,
                "rows": m.row_count,
                "patches_resumed": payload.metrics.patches_resumed,
                "device_kind": m.device_kind,
            },
        )

    def published(self, job: JobSpec, identity: str) -> dict[str, object] | None:
        from domain.errors import DomainError

        work = job.work
        assert isinstance(work, ExtractionWork)
        try:
            store = NumpyEmbeddingStoreProvider(Path(work.output_root)).open_existing(identity)
            try:
                body = store.finalized_manifest()
            finally:
                store.close()
        except DomainError:
            return None
        return {"content_digest": body.get("content_digest"), "rows": body.get("row_count")}


class MILTrainingWorkload:
    """One `mil-experiment-config/2` experiment, inside a worker process."""

    def __init__(self, root: Path | None) -> None:
        self._root = root

    def run(self, job: JobSpec, slot: Slot, hooks: WorkloadHooks) -> WorkloadOutcome:
        from domain.errors import JobSpecError
        from domain.execution import STRICT_FP32
        from infrastructure.authorizations import hardware_validation_authorization
        from infrastructure.job_inputs import snapshot_mil_inputs
        from infrastructure.reconciliation import mil_checkpoint_root

        work = job.work
        assert isinstance(work, MILWork)
        # Verified private copies of every bound input; only they are consumed (O-C1).
        cfg = snapshot_mil_inputs(work, Path(job.operational.locator), hooks.workspace)
        if cfg.identity_version != 2 or cfg.numerics != STRICT_FP32:
            raise JobSpecError(f"orchestrated MIL needs identity version 2 and {STRICT_FP32}")
        if cfg.training.device.partition(":")[0] != slot.kind.value:
            raise JobSpecError("the configuration's device kind is not the job's")
        authorization = (
            hardware_validation_authorization(
                resolve_definitions_root(self._root), job.authorization
            )
            if job.authorization is not None
            else None
        )
        services = build_mil([Path(r) for r in work.store_roots], mil_checkpoint_root(work))
        dataset = mil_dataset(services, cfg)
        split = mil_split(services, cfg, dataset)
        exp = services.training.experiment(
            name=cfg.name,
            dataset=dataset,
            split=split,
            architecture=cfg.architecture,
            hyperparameters=cfg.hyperparameters,
            training=cfg.training,
            accepted_key=cfg.accepted_key,
            identity_version=2,
            numerics=cfg.numerics,
            authorization=authorization,
        )
        hooks.artifact(exp.identity)
        outcome = services.training.train(
            exp, dataset, split, placement=slot.device, authorization=authorization
        )
        return WorkloadOutcome(
            exp.identity,
            work.output_root,
            {
                "dataset_digest": dataset.digest,
                "split_digest": split.digest,
                "weights_sha256": outcome.checkpoint.weights_sha256,
                "reused": outcome.reused,
            },
        )

    def published(self, job: JobSpec, identity: str) -> dict[str, object] | None:
        from domain.errors import DomainError
        from infrastructure.reconciliation import mil_checkpoint_root

        work = job.work
        assert isinstance(work, MILWork)
        try:
            found = DirectoryCheckpointStore(mil_checkpoint_root(work)).find(identity)
        except DomainError:
            return None
        return None if found is None else {"weights_sha256": found.weights_sha256}


def plan_recomputer(
    root: Path | None, image_backends: Callable[[], ImageBackendRegistry] | None = None
) -> Callable[[JobSpec], tuple[str, str]]:
    """Recompute an extraction job's plan and patch-manifest digests from its bound source and
    pipeline (review O-C3), so reconciliation can verify the identity's planning bindings
    (e.g. a different stride) without the encoder. Runs the job's own pipeline truncated before
    its embedding stage: tissue detection, planning and the pixel-free patch manifest. No model
    runtime is imported."""
    from dataclasses import replace

    from domain.errors import DuplicateRegistrationError, JobSpecError
    from domain.ids import ImageId, PipelineId, StageId, Version
    from domain.modality import KNOWN_MODALITIES
    from domain.pipeline import PipelineRef as Ref
    from domain.pipeline import PortRef
    from ports import ImageSource

    def recompute(job: JobSpec) -> tuple[str, str]:
        work = job.work
        assert isinstance(work, ExtractionWork)
        platform = build_platform(root)
        if image_backends is not None:
            backends = image_backends()
            for backend in backends.backends():
                try:
                    platform.readers.register(backend)
                except DuplicateRegistrationError:
                    pass  # a production backend build_platform already registered
            platform = replace(
                platform,
                preprocessing_runs=PreprocessingService(
                    imaging=build_imaging_service(backends=backends), runner=platform.runner
                ),
            )
        pid, _, version = work.pipeline.partition("@")
        definition = platform.pipelines.get(Ref(PipelineId(pid), Version(version)))
        if pipeline_digest(definition) != work.pipeline_digest:
            raise JobSpecError("the pipeline definition changed since submission")
        embed = {st.stage_id for st in definition.stages if st.operation.name == "embed.patches"}
        tissue = [
            st.stage_id
            for st in definition.stages
            if any(o.name == "mask" for o in st.outputs) and st.stage_id not in embed
        ]
        outputs = dict(definition.outputs)
        if len(embed) != 1 or len(tissue) != 1 or not {"plan", "manifest"} <= set(outputs):
            raise JobSpecError(f"{work.pipeline} has no recomputable planning stages")
        truncated = replace(
            definition,
            stages=tuple(st for st in definition.stages if st.stage_id not in embed),
            edges=tuple(e for e in definition.edges if e.target.stage not in embed),
            outputs=(
                ("manifest", outputs["manifest"]),
                ("mask", PortRef(StageId(str(tissue[0])), "mask")),
                ("plan", outputs["plan"]),
            ),
        )
        source = ImageSource(
            ImageId(work.image_id), Path(job.operational.locator), KNOWN_MODALITIES["wsi"]
        )
        outcome = platform.preprocessing_runs.run(
            source,
            truncated,
            scene=work.scene,
            backend=work.backend,
            overrides=[o for o in work.overrides if StageId(o[0]) not in embed],
        )
        return outcome.plan.plan_digest, outcome.manifest.manifest_digest

    return recompute


def build_worker_runtime(
    root: Path | None, checkpoints: Mapping[str, Path] | None = None
) -> WorkerRuntime:
    """The worker process's composition. Only workers import the model runtime."""
    from plugins.models.device_assignment import verify_slot

    def contamination() -> str | None:
        import sys

        module = sys.modules.get("plugins.models.numerics")
        return None if module is None else module.contamination()

    return WorkerRuntime(
        workloads={
            JobKind.EXTRACTION: ExtractionWorkload(root, checkpoints),
            JobKind.MIL_TRAINING: MILTrainingWorkload(root),
        },
        verify_device=verify_slot,
        contamination=contamination,
    )


WORKER_ENTRY = "from cli import orchestrate_worker_main as m; raise SystemExit(m())"


def default_worker_command() -> tuple[str, ...]:
    import sys

    return (sys.executable, "-c", WORKER_ENTRY, "worker")


def authorization_resolver(root: Path | None) -> Callable[[str], bool]:
    """Resolves an authorization id against the committed registry *now* (re-read each time)."""
    from domain.errors import DomainError
    from infrastructure.authorizations import hardware_validation_authorization

    definitions = resolve_definitions_root(root)

    def resolves(authorization_id: str) -> bool:
        try:
            hardware_validation_authorization(definitions, authorization_id)
        except DomainError:
            return False
        return True

    return resolves


def build_supervisor(
    run_root: Path,
    *,
    slots: tuple[Slot, ...],
    root: Path | None = None,
    launcher: tuple[str, ...] | None = None,
    reserve: StorageReserve | None = None,
    threads: int = 1,
    lease_s: float = 300.0,
    poll_s: float = 0.5,
    cancel_grace_s: float = 30.0,
    device_lock_directory: Path | None = None,
    extra_env: Mapping[str, str] | None = None,
    image_backends: Callable[[], ImageBackendRegistry] | None = None,
    device_lock_mode: str | None = None,
    storage_pool_directory: Path | None = None,
    clock: Callable[[], float] | None = None,
) -> Supervisor:
    """Own the ledger (fail fast if another supervisor does) and compose the supervisor.

    `clock` (default `time.time`) drives both the ledger's timestamps and the supervisor's
    deadlines, leases and timers. Tests inject a controllable clock (Unit 005-A, O-G3);
    production never passes one."""
    from infrastructure.gpu_inventory import (
        DeviceLockMode,
        DeviceLocks,
        device_lock_dir,
    )
    from infrastructure.gpu_inventory import device_lock_mode as configured_mode
    from infrastructure.ledger import JobLedger

    definitions = resolve_definitions_root(root)
    env = {
        ROOT_ENV_VAR: str(definitions),
        "PYTHONPATH": os.pathsep.join(
            p for p in (str(_MODULE_DIR), os.environ.get("PYTHONPATH", "")) if p
        ),
        **(extra_env or {}),
    }
    import time

    now = clock or time.time
    ledger = JobLedger.open_owner(run_root, clock=now)
    try:
        config = SupervisorConfig(
            run_root=Path(run_root),
            slots=slots,
            launcher=launcher or default_worker_command(),
            device_locks=DeviceLocks(
                device_lock_directory or device_lock_dir(),
                Path(run_root),
                DeviceLockMode(device_lock_mode) if device_lock_mode else configured_mode(),
            ),
            authorized=authorization_resolver(root),
            definitions_root=definitions,
            recompute_plan=plan_recomputer(root, image_backends),
            reserve=reserve or StorageReserve(),
            storage_pool_directory=storage_pool_directory,
            threads=threads,
            lease_s=lease_s,
            poll_s=poll_s,
            cancel_grace_s=cancel_grace_s,
            worker_cwd=_MODULE_DIR,
            extra_env=env,
            clock=now,
        )
        return Supervisor(ledger, config)
    except BaseException:
        ledger.close()
        raise


# ----------------------------------------------------------- research projects (SPEC-010 Unit 002)


def build_research_projects(root: Path | None = None) -> ResearchProjectService:
    """The research project service (`pathology-ai-project`). Platforms are built per command,
    with the project's encoder checkpoint bound by name (paths never enter an identity); MIL
    services read the project's store root and its read-only embedding cache."""
    from infrastructure.format_support import FORMAT_SUPPORT

    return ResearchProjectService(
        platform=lambda checkpoints: build_platform(root, checkpoints=checkpoints),
        mil=build_mil,
        formats=FORMAT_SUPPORT,
        backends=build_image_backends(),
    )
