"""Read-only artifact inspection for reconciliation (SPEC-009 Unit 004 spec §3.5).

Run only after an attempt's termination is confirmed (its liveness lock was acquired). It takes
no artifact lock, never breaks one and never writes, discards or replaces anything (Q-O5).

**A finalized artifact completes a job only with all four:**
1. *Identity*: the artifact identity the job's attempts reported or wrote provenance for.
2. *Integrity*: a full re-verification (every committed chunk re-hashed, the manifest
   cross-checked; or the verified checkpoint descriptor and tensors).
3. *Job association*: a provenance record written by one of the job's attempts (its worker id)
   or the identity reported in one of their progress records, and a manifest for the job's own
   input (image id) under its compute request (device kind, enforced strict numerics).
4. *Execution authorization*: for CUDA, the job's hardware-validation authorization still
   resolves in the committed registry.

Otherwise the finding is `partial` (resumable on its pinned device), `corrupt` (operator),
`unassociated` or `unauthorized` (operator), or `absent`.
"""

from __future__ import annotations

import dataclasses
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from application.mil_dataset import MILDatasetService
from domain.embedding import EmbeddingRunIdentityV2, StoreState
from domain.errors import (
    CrossDeviceContinuationError,
    DomainError,
    EmbeddingStoreCorruptError,
    EmbeddingStoreIncompleteError,
    JobInputIntegrityError,
)
from domain.execution import (
    EXECUTION_PROFILE_SCHEMA_V2,
    UNKNOWN,
    ExecutionProvenance,
    authoring_records,
    physical_device,
)
from domain.hashing import to_canonical
from domain.mil_training import ExperimentSpecV2
from domain.orchestration import DeviceClass, ExtractionWork, JobSpec, MILWork, pipeline_digest
from infrastructure import provenance_log
from infrastructure.config import load_pipeline
from infrastructure.embedding_store import NumpyEmbeddingStoreProvider
from infrastructure.imaging.integrity import PartialContentFingerprinter
from infrastructure.job_inputs import load_verified, snapshot_sources
from infrastructure.mil_artifacts import DirectoryCheckpointStore
from infrastructure.mil_bags import NumpyBagSource
from infrastructure.mil_config import build_dataset, build_split
from infrastructure.source_binding import BoundSource, SourceUnavailableError, bind_source

FINALIZED, PARTIAL, ABSENT, CORRUPT = "finalized", "partial", "absent", "corrupt"
UNASSOCIATED, UNAUTHORIZED = "unassociated", "unauthorized"
EMBEDDING_MANIFEST_V2 = "pathology-ai.embedding-manifest/2"
MIL_CHECKPOINTS = "checkpoints"


@dataclass(frozen=True, slots=True)
class ArtifactFinding:
    status: str
    identity: str | None
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)
    writer_device: str | None = None  # Q-N7: the one physical device that wrote a partial store


def mil_checkpoint_root(work: MILWork) -> Path:
    return Path(work.output_root) / MIL_CHECKPOINTS


def _provenance_identities(root: Path, workers: set[str]) -> set[str]:
    """Artifact identities for which one of `workers` wrote a provenance record."""
    found: set[str] = set()
    base = root / provenance_log.PROVENANCE
    if not base.is_dir():
        return found
    for directory in base.iterdir():
        if not directory.is_dir():
            continue
        try:
            records = provenance_log.read_all(root, directory.name)
        except DomainError:
            continue
        if any(r.placement.worker_id in workers for r in records):
            found.add(directory.name)
    return found


def _writer_device(records: Iterable[ExecutionProvenance]) -> str | None:
    """The single physical device that wrote (refused sessions are not authorship); None when
    unknown, mixed or ambiguous (fail closed)."""
    try:
        writers = authoring_records(tuple(records))
    except CrossDeviceContinuationError:
        return None
    devices = {physical_device(r.placement) for r in writers}
    if len(devices) != 1 or UNKNOWN in devices:
        return None
    return next(iter(devices))


def _associated(records: Iterable[ExecutionProvenance], workers: set[str]) -> list[str]:
    return sorted(
        f"{r.outcome.value}:{r.placement.worker_id}"
        for r in records
        if r.placement.worker_id in workers
    )


def inspect_job_artifact(
    job: JobSpec,
    *,
    reported_identity: str | None,
    attempt_ids: Iterable[str],
    authorized: Callable[[str], bool],
    definitions_root: Path | None,
    recompute_plan: Callable[[JobSpec], tuple[str, str]] | None = None,
    attempt_dirs: Iterable[Path] = (),
) -> ArtifactFinding:
    workers = set(attempt_ids)
    if isinstance(job.work, ExtractionWork):
        return _inspect_store(
            job,
            job.work,
            reported_identity,
            workers,
            authorized,
            definitions_root,
            recompute_plan,
        )
    assert isinstance(job.work, MILWork)
    return _inspect_checkpoint(
        job, job.work, reported_identity, workers, authorized, tuple(attempt_dirs)
    )


def _resolve_identity(
    root: Path, reported: str | None, workers: set[str]
) -> tuple[str | None, str]:
    from_provenance = _provenance_identities(root, workers)
    candidates = from_provenance | ({reported} if reported else set())
    if not candidates:
        return None, "no identity reported and no provenance written by the job's attempts"
    if len(candidates) > 1:
        return None, f"ambiguous identities for the job: {sorted(candidates)}"
    return next(iter(candidates)), "reported" if reported else "provenance"


def _inspect_store(
    job: JobSpec,
    work: ExtractionWork,
    reported: str | None,
    workers: set[str],
    authorized: Callable[[str], bool],
    definitions_root: Path | None,
    recompute_plan: Callable[[JobSpec], tuple[str, str]] | None,
) -> ArtifactFinding:
    root = Path(work.output_root)
    identity, how = _resolve_identity(root, reported, workers)
    if identity is None:
        status = CORRUPT if how.startswith("ambiguous") else ABSENT
        return ArtifactFinding(status, None, how)
    provider = NumpyEmbeddingStoreProvider(root)
    records = provider.provenance(identity)
    association = _associated(records, workers)
    try:
        store = provider.open_existing(identity)
    except EmbeddingStoreIncompleteError:
        return ArtifactFinding(ABSENT, identity, "no store header was written")
    except DomainError as exc:
        return ArtifactFinding(CORRUPT, identity, f"{exc.code}: {exc}")
    try:
        inspection = store.inspect()
        if inspection.corrupt:
            why = "; ".join(w for _, w in inspection.corrupt)
            return ArtifactFinding(CORRUPT, identity, why)
        if inspection.state is not StoreState.FINALIZED:
            return ArtifactFinding(
                PARTIAL,
                identity,
                f"{len(inspection.committed)} of {store.header.layout.chunk_count} chunks "
                "committed",
                {"committed": len(inspection.committed), "association": association},
                _writer_device(records),
            )
        body = store.finalized_manifest()  # re-verifies every chunk and the manifest
        header = store.header
    except EmbeddingStoreCorruptError as exc:
        return ArtifactFinding(CORRUPT, identity, str(exc))
    except DomainError as exc:
        return ArtifactFinding(CORRUPT, identity, f"{exc.code}: {exc}")
    finally:
        store.close()
    problems = _store_binding_problems(job, work, header, body, definitions_root, recompute_plan)
    return _finalized(
        job,
        identity,
        body,
        association,
        reported == identity,
        authorized,
        {
            "content_digest": body.get("content_digest"),
            "rows": body.get("row_count"),
            "scientific_binding": "verified",
        },
        problems,
    )


EMBED_OPERATION = "embed.patches"
PLAN_OPERATION = "patch.plan"


def _stage_configs(
    work: ExtractionWork, definitions_root: Path
) -> tuple[str, dict[str, dict[str, Any]]]:
    """(digest of the job's pipeline definition now, stage configs keyed by operation name
    with the job's overrides applied)."""
    for path in sorted((Path(definitions_root) / "pipelines").glob("*.yaml")):
        definition = load_pipeline(path)
        if str(definition.ref) != work.pipeline:
            continue
        configs: dict[str, dict[str, Any]] = {}
        for stage in definition.stages:
            cfg = stage.config_dict()
            for stage_id, key, value in work.overrides:
                if stage_id == str(stage.stage_id):
                    cfg[key] = value
            configs[stage.operation.name] = cfg
        return pipeline_digest(definition), configs
    raise LookupError(f"pipeline {work.pipeline} is not defined under the definitions root")


def _bind_source(
    job: JobSpec, work: ExtractionWork, workspace: Path
) -> tuple[BoundSource | None, list[str]]:
    """The job's source bound to a private view of its verified bytes (as in the worker), or
    the reason it cannot be."""
    try:
        bound = bind_source(
            Path(job.operational.locator), work.source_sha256, workspace, what=work.image_id
        )
    except SourceUnavailableError as exc:
        return None, [f"the bound source cannot be read ({exc}); the binding is unverifiable"]
    except JobInputIntegrityError as exc:
        return None, [
            f"the source no longer carries the bound bytes ({exc}); the binding is unverifiable"
        ]
    return bound, []


def _store_binding_problems(
    job: JobSpec,
    work: ExtractionWork,
    header: Any,
    body: dict[str, Any],
    definitions_root: Path | None,
    recompute_plan: Callable[[JobSpec], tuple[str, str]] | None,
) -> list[str]:
    """Everything that binds the store to the job's complete scientific configuration: identity
    re-derivation, image, scene, source bytes,
    pipeline (unchanged since submission), encoder, weights, encoder parameters, precision,
    device kind and patch geometry. The plan and patch-manifest digests are bound inside the
    re-derived identity to the verified records of the store."""
    ident = header.identity
    if not isinstance(ident, EmbeddingRunIdentityV2):
        return ["not a v2 run identity"]
    problems = []
    if ident.store_id != header.store_id or body.get("run_identity") != ident.value:
        problems.append("the run identity does not re-derive the store id")
    if ident.image_id.value != work.image_id:
        problems.append("the store is for another image")
    if ident.scene != (work.scene if work.scene is not None else 0):
        problems.append("the store is for another scene")
    if ident.device_kind != job.compute.device_kind.value:
        problems.append("the store was computed on another device kind")
    pipeline = body.get("pipeline") or {}
    pid = (pipeline.get("pipeline_id") or {}).get("value")
    ref = f"{pid}@{(pipeline.get('version') or {}).get('value')}"
    if ref != work.pipeline:
        problems.append(f"the store was produced by pipeline {ref}, not {work.pipeline}")
    if definitions_root is None:
        return [*problems, "no definitions root: the pipeline binding is unverifiable"]
    try:
        current, configs = _stage_configs(work, definitions_root)
    except (LookupError, DomainError) as exc:
        return [*problems, f"the pipeline binding is unverifiable: {exc}"]
    if current != work.pipeline_digest:
        problems.append("the pipeline definition changed since submission; unverifiable")
    embed = configs.get(EMBED_OPERATION, {})
    enc = ident.encoder
    if embed.get("encoder") != enc.component.name:
        problems.append(
            f"encoder {enc.component.name!r} is not the configured {embed.get('encoder')!r}"
        )
    if (
        "checkpoint_sha256" in embed
        and enc.weights_checksum != f"sha256:{embed['checkpoint_sha256']}"
    ):
        problems.append("the encoder weights are not the configured checkpoint")
    for key, value in enc.parameters:
        if key in embed and embed[key] != value:
            problems.append(
                f"encoder parameter {key}={value!r} is not the configured {embed[key]!r}"
            )
    if "embedding_dim" in embed and enc.output_dim != embed["embedding_dim"]:
        problems.append("the embedding dimension is not the configured one")
    precision = getattr(ident.precision, "value", ident.precision)
    if "precision" in embed and precision != embed["precision"]:
        problems.append(f"precision {precision} is not the configured {embed['precision']}")
    plan = configs.get(PLAN_OPERATION, {})
    patch_px = (body.get("resolution") or {}).get("patch_px")
    if plan.get("units") == "pixels" and patch_px != [plan.get("width"), plan.get("height")]:
        problems.append(f"patch size {patch_px} is not the configured plan size")
    # The source is bound exactly as a worker binds it (Unit 005-A): the fingerprint and the plan
    # are computed from a private view of the verified bytes, never from the job's path, and the
    # binding is re-checked afterwards. Nothing is written under the run root or the stores.
    with tempfile.TemporaryDirectory(prefix="pai-reconcile-") as workspace:
        bound, unbound = _bind_source(job, work, Path(workspace))
        if bound is None:
            return [*problems, *unbound]
        with bound:
            token = PartialContentFingerprinter().fingerprint(bound.reader_path).token
            if ident.source_integrity != token:
                problems.append(
                    "the artifact was computed from another source than the job's bound input"
                )
            if problems:
                return problems
            # The planning bindings (plan configuration such as stride, the tissue mask, the
            # patch manifest) are recomputed from the bound source and pipeline, never taken
            # from the store.
            if recompute_plan is None:
                return ["the plan binding cannot be recomputed here; unverifiable"]
            bound_job = dataclasses.replace(
                job,
                operational=dataclasses.replace(job.operational, locator=str(bound.reader_path)),
            )
            try:
                plan_digest, manifest_digest = recompute_plan(bound_job)
                bound.check()
            except JobInputIntegrityError as exc:
                return [f"the source changed during reconciliation ({exc}); unverifiable"]
            except Exception as exc:  # noqa: BLE001 - any failure leaves the binding unverified
                return [f"the plan binding cannot be recomputed: {type(exc).__name__}: {exc}"]
    if plan_digest != ident.plan_digest:
        problems.append("the store's patch plan is not the job's plan (planning configuration)")
    if manifest_digest != ident.patch_manifest_digest:
        problems.append("the store's patch manifest is not the job's")
    return problems


def _finalized(
    job: JobSpec,
    identity: str,
    body: dict[str, Any],
    association: list[str],
    reported_by_attempt: bool,
    authorized: Callable[[str], bool],
    evidence: dict[str, Any],
    binding_problems: list[str],
) -> ArtifactFinding:
    """A verified artifact completes the job only if it is bound to the job's complete
    scientific configuration (valid checksums of an unrelated artifact are not enough), was
    produced or reported by the job's own attempts, and (CUDA) is still authorized."""
    profile = body.get("execution_profile") or {}
    problems = list(binding_problems)
    if profile.get("schema_version") != EXECUTION_PROFILE_SCHEMA_V2:
        problems.append("the execution profile is not enforced (execution-profile/2)")
    if profile.get("device_kind") != job.compute.device_kind.value:
        problems.append(f"device kind {profile.get('device_kind')!r} is not the job's")
    if problems:
        return ArtifactFinding(UNASSOCIATED, identity, "; ".join(problems))
    if not association and not reported_by_attempt:
        return ArtifactFinding(
            UNASSOCIATED, identity, "no attempt of this job reported or recorded the artifact"
        )
    if job.compute.device_kind is DeviceClass.CUDA and not (
        job.authorization and authorized(job.authorization)
    ):
        return ArtifactFinding(
            UNAUTHORIZED, identity, "the job's hardware-validation authorization is not valid"
        )
    return ArtifactFinding(
        FINALIZED,
        identity,
        "verified",
        {**evidence, "association": association, "reported_by_attempt": reported_by_attempt},
    )


def _mil_binding_problems(
    job: JobSpec, work: MILWork, descriptor: Any, attempt_dirs: tuple[Path, ...]
) -> list[str]:
    """The checkpoint's experiment must be the one the job's bound inputs define: the verified
    configuration, and the dataset and split rebuilt from the verified label and split tables
    over the job's store roots (digest equality)."""
    exp = descriptor.experiment
    if not isinstance(exp, ExperimentSpecV2):
        return ["not a v2 experiment"]
    config = Path(job.operational.locator)
    cfg = None
    for directory in attempt_dirs:  # an attempt's verified private copies first
        copy, sources = snapshot_sources(directory)
        if copy is not None:
            cfg = load_verified(work, config, config_copy=copy, sources=sources)
            if cfg is not None:
                break
    if cfg is None:
        cfg = load_verified(work, config)
    if cfg is None:
        return ["the bound MIL inputs are unavailable or changed; the binding is unverifiable"]
    try:
        datasets = MILDatasetService(NumpyBagSource([Path(r) for r in work.store_roots]))
        dataset = build_dataset(datasets, cfg)
        split = build_split(datasets, cfg, dataset)
    except DomainError as exc:
        return [f"the bound dataset cannot be rebuilt: {exc.code}: {exc}"]
    problems = []
    checks = {
        "name": (exp.name, cfg.name),
        "task": (to_canonical(exp.task), to_canonical(dataset.task)),
        "architecture": (exp.model.architecture, cfg.architecture),
        "training": (to_canonical(exp.training), to_canonical(cfg.training)),
        "dataset": (exp.dataset_ref, dataset.ref),
        "dataset digest": (exp.dataset_digest, dataset.digest),
        "split digest": (exp.split_digest, split.digest),
        "compatibility policy": (exp.compatibility_policy, dataset.compatibility_policy),
        "compatibility key": (exp.compatibility_key, dataset.compatibility_key),
    }
    for what, (got, expected) in checks.items():
        if got != expected:
            problems.append(f"the checkpoint's {what} is not the job's")
    hyper = dict(exp.model.hyperparameters)
    for key, value in cfg.hyperparameters:
        if hyper.get(key) != value:
            problems.append(f"hyperparameter {key} is not the configured value")
    return problems


def _inspect_checkpoint(
    job: JobSpec,
    work: MILWork,
    reported: str | None,
    workers: set[str],
    authorized: Callable[[str], bool],
    attempt_dirs: tuple[Path, ...],
) -> ArtifactFinding:
    root = mil_checkpoint_root(work)
    identity, how = _resolve_identity(root, reported, workers)
    if identity is None:
        status = CORRUPT if how.startswith("ambiguous") else ABSENT
        return ArtifactFinding(status, None, how)
    store = DirectoryCheckpointStore(root)
    records = store.provenance(identity)
    try:
        descriptor = store.find(identity)  # verifies the descriptor and every tensor
    except DomainError as exc:
        return ArtifactFinding(CORRUPT, identity, f"{exc.code}: {exc}")
    if descriptor is None:
        # An interrupted training is never continued (N-8): nothing to pin.
        return ArtifactFinding(ABSENT, identity, "no published checkpoint")
    body = to_canonical(descriptor)
    experiment = body.get("experiment") or {}
    profile_body = {"execution_profile": experiment.get("execution_profile")}
    return _finalized(
        job,
        identity,
        profile_body,
        _associated(records, workers),
        reported == identity,
        authorized,
        {
            "weights_sha256": body.get("weights_sha256"),
            "schema": body.get("schema_version"),
            "scientific_binding": "verified",
        },
        _mil_binding_problems(job, work, descriptor, attempt_dirs),
    )
