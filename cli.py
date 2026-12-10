"""`pathology-ai-demo`: run the synthetic projects and print a JSON summary.

Composition entry point (may import every layer). Output is synthetic and
has no clinical meaning.

Pipeline and project definitions are not packaged in the wheel. From a source
checkout they are found next to this module; an installed CLI needs
`--root PATH` or `$PATHOLOGY_AI_ROOT` (see `bootstrap.resolve_definitions_root`).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from application.mil_training import EvaluationOutcome, TrainingOutcome
from application.runner import ExecutionRequest
from bootstrap import (
    ROOT_ENV_VAR,
    DefinitionsRootError,
    MILServices,
    build_imaging_service,
    build_mil,
    build_platform,
)
from domain.cohort import CohortManifest
from domain.errors import DomainError, ExecutionUnsupportedError, MILDatasetError
from domain.hashing import canonical_json, to_canonical
from domain.ids import ImageId, PipelineId, Version
from domain.metrics import ClassificationReport
from domain.mil import MILDatasetManifest, Partition, SplitManifest
from domain.mil_training import ExperimentSpec, ExperimentSpecV2, PredictionManifest
from domain.modality import KNOWN_MODALITIES
from domain.pipeline import ConfigValue, PipelineRef, ResourceBudget
from domain.reading import RegionReadRequest
from infrastructure.mil_config import MILExperimentConfig
from plugins.models.checkpoints import CHECKPOINTS_ENV, parse_bindings
from plugins.synthetic import catalog
from plugins.synthetic.mil import PLUGIN_VERSION as PLUGIN_VERSION_MIL
from ports import ImageSource
from presentation.api import analysis_v1, imaging_v1, preprocessing_v1

PREPROCESS_PIPELINE = PipelineRef(PipelineId("wsi-tissue-patch-extraction"), Version("1.0.0"))
EMBED_PIPELINE = PipelineRef(PipelineId("wsi-patch-embedding"), Version("1.0.0"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pathology-ai-demo", description="Run the synthetic projects (not medical)."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help=f"directory containing pipelines/ and projects/ (default: ${ROOT_ENV_VAR}, "
        "then the source checkout)",
    )
    args = parser.parse_args(argv)
    try:
        platform = build_platform(args.root)
    except DefinitionsRootError as exc:
        parser.exit(2, f"pathology-ai-demo: error: {exc}\n")
    summary: dict[str, object] = {"notice": "SYNTHETIC architecture demonstration; not medical"}
    projects = []
    for namespace, project in sorted(platform.project_definitions.items()):
        image_id = platform.datasets.version(project.dataset).split("test")[0]
        outcome = platform.projects.run_image(project, image_id)
        assert outcome.prediction is not None
        result = analysis_v1.analysis_result(outcome.prediction, outcome.run)
        projects.append(
            {
                "namespace": namespace,
                "project_id": project.project_id.value,
                "pipeline": str(project.pipeline),
                "image_id": image_id.value,
                "capability_status": result["prediction"]["capability_status"],
                "outputs": result["prediction"]["outputs"],
                "evidence_count": len(result["prediction"]["evidence"]),
                "fingerprint": result["provenance"]["fingerprint"],
            }
        )
    summary["projects"] = projects

    volume_request = ExecutionRequest(
        pipeline=platform.pipelines.get(
            PipelineRef(PipelineId("volume-segmentation-3d"), Version("1.0.0"))
        ),
        image=catalog.synthetic_volume("syn-ct-0001"),
        task=catalog.VOLUME_SEG_TASK,
        models={"segmenter_3d": catalog.VOLUME_SEGMENTER.ref},
        preprocessing=catalog.VOLUME_CONTRACT,
        research_use_acknowledged=True,
        budget=ResourceBudget(gpu_count=1, memory_mb=16384),
    )
    try:
        platform.runner.run(volume_request)
        summary["volumetric"] = "unexpectedly executed"
    except ExecutionUnsupportedError as exc:
        summary["volumetric"] = {"status": "EXECUTION_UNSUPPORTED", "missing": list(exc.missing)}
    json.dump(summary, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


def _region(text: str) -> RegionReadRequest:
    try:
        level, x, y, w, h = (int(v) for v in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("expected LEVEL,X,Y,WIDTH,HEIGHT") from None
    return RegionReadRequest(level, x, y, w, h)


def imaging_smoke_main(argv: Sequence[str] | None = None) -> int:
    """`pathology-ai-imaging-smoke`: ingest bounded regions of a real image (no model).

    Prints metadata and read provenance as JSON; never pixels and never the file path.
    """
    parser = argparse.ArgumentParser(
        prog="pathology-ai-imaging-smoke",
        description="Read metadata and bounded regions from a real image. No inference.",
    )
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--image-id", required=True)
    parser.add_argument(
        "--modality",
        required=True,
        choices=sorted(KNOWN_MODALITIES),
        help="declared imaging modality (never inferred from the file format)",
    )
    parser.add_argument("--scene", type=int, default=None)
    parser.add_argument("--backend", default=None, help="force a registered backend by name")
    parser.add_argument(
        "--region", type=_region, action="append", required=True, help="LEVEL,X,Y,WIDTH,HEIGHT"
    )
    args = parser.parse_args(argv)
    service = build_imaging_service()
    source = ImageSource(ImageId(args.image_id), args.file, KNOWN_MODALITIES[args.modality])
    try:
        outcome = service.ingest(source, args.region, scene=args.scene, backend=args.backend)
    except DomainError as exc:
        parser.exit(3, f"pathology-ai-imaging-smoke: {exc.code}: {exc}\n")
    reader = service.backends.get(outcome.record.reader.name).capabilities
    report = {
        "notice": outcome.record.usage,
        "image_descriptor": imaging_v1.image_descriptor(outcome.description.asset, reader),
        "reader_diagnostics": imaging_v1.reader_diagnostics(outcome.description),
        "regions": [
            {
                **imaging_v1.region_summary(region),
                "artifact_id": value.identity.artifact_id.value,
            }
            for region, value in zip(outcome.regions, outcome.values, strict=True)
        ],
        "ingestion_record_id": outcome.record.record_id,
    }
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


def _override(text: str) -> tuple[str, str, ConfigValue]:
    target, sep, raw = text.partition("=")
    stage, dot, key = target.partition(".")
    if not (sep and dot and stage and key):
        raise argparse.ArgumentTypeError("expected STAGE.KEY=VALUE")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = raw
    if not isinstance(value, str | int | float | bool):
        raise argparse.ArgumentTypeError("override values must be scalars")
    return stage, key, value


def preprocess_main(argv: Sequence[str] | None = None) -> int:
    """`pathology-ai-preprocess`: candidate tissue + patch extraction on a real WSI (no model).

    Runs `wsi-tissue-patch-extraction` through the pipeline engine and prints a JSON summary
    (never pixels, never the file path). `--manifest-out` writes the canonical manifest.
    """
    parser = argparse.ArgumentParser(
        prog="pathology-ai-preprocess",
        description="Candidate-tissue detection and patch extraction on a real WSI. No inference.",
    )
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--modality", default="wsi", choices=sorted(KNOWN_MODALITIES))
    parser.add_argument("--scene", type=int, default=None)
    parser.add_argument("--backend", default=None, help="force a registered backend by name")
    parser.add_argument("--root", type=Path, default=None, help="directory with pipelines/")
    parser.add_argument(
        "--override", type=_override, action="append", default=[], help="STAGE.KEY=VALUE"
    )
    parser.add_argument("--manifest-out", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        platform = build_platform(args.root)
    except DefinitionsRootError as exc:
        parser.exit(2, f"pathology-ai-preprocess: error: {exc}\n")
    source = ImageSource(ImageId(args.image_id), args.file, KNOWN_MODALITIES[args.modality])
    try:
        outcome = platform.preprocessing_runs.run(
            source,
            platform.pipelines.get(PREPROCESS_PIPELINE),
            scene=args.scene,
            backend=args.backend,
            overrides=args.override,
        )
    except DomainError as exc:
        parser.exit(3, f"pathology-ai-preprocess: {exc.code}: {exc}\n")
    manifest = outcome.manifest
    if args.manifest_out is not None:
        args.manifest_out.write_text(preprocessing_v1.manifest_to_json(manifest) + "\n")
    run = outcome.execution.run
    report = {
        "notice": manifest.notice,
        "pipeline": str(PREPROCESS_PIPELINE),
        "run": {"status": run.status.value, "usage_mode": run.usage_mode.value},
        "image_id": manifest.image_id.value,
        "reader": f"{manifest.reader.name} {manifest.reader.version}",
        "mask": {
            "grid": [outcome.mask.grid.width, outcome.mask.grid.height],
            "cell_level0_px": [outcome.mask.grid.cell_x, outcome.mask.grid.cell_y],
            "tissue_fraction": outcome.mask.tissue_fraction,
            "acquired_fraction": outcome.mask.acquired_fraction,
            "derived": dict(outcome.mask.derived),
        },
        "resolved": to_canonical(manifest.resolved),
        "counts": dict(manifest.counts),
        "manifest_digest": manifest.manifest_digest,
        "provenance_digest": manifest.provenance_digest,
        "plan_digest": manifest.plan_digest,
        "first_patches": [
            {"patch_id": r.patch_id, "level0": to_canonical(r.level0)} for r in manifest.patches[:3]
        ],
    }
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


def embed_main(argv: Sequence[str] | None = None) -> int:
    """`pathology-ai-embed`: streaming patch embedding of a real WSI into a durable store.

    Runs `wsi-patch-embedding` through the pipeline engine and prints a JSON summary (never pixels,
    embeddings or the input path). The store is written below `--output-dir`; an interrupted run
    resumes from verified chunks when repeated with the same arguments. `--manifest-out` writes
    the canonical embedding manifest. The reference encoder is synthetic: no medical meaning.
    """
    parser = argparse.ArgumentParser(
        prog="pathology-ai-embed",
        description="Streaming patch embedding of a real WSI into a durable store. No prediction.",
    )
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--modality", default="wsi", choices=sorted(KNOWN_MODALITIES))
    parser.add_argument("--scene", type=int, default=None)
    parser.add_argument("--backend", default=None, help="force a registered backend by name")
    parser.add_argument("--root", type=Path, default=None, help="directory with pipelines/")
    parser.add_argument(
        "--override", type=_override, action="append", default=[], help="STAGE.KEY=VALUE"
    )
    parser.add_argument("--manifest-out", type=Path, default=None)
    parser.add_argument(
        "--pipeline",
        default=f"{EMBED_PIPELINE.pipeline_id}@{EMBED_PIPELINE.version}",
        help="pipeline ID@VERSION (e.g. wsi-patch-embedding-uni@1.0.0)",
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help=f"bind an encoder to a local checkpoint file (also ${CHECKPOINTS_ENV}); "
        "weights are never downloaded",
    )
    args = parser.parse_args(argv)
    pid, _, version = str(args.pipeline).partition("@")
    try:
        pipeline_ref = PipelineRef(PipelineId(pid), Version(version or "1.0.0"))
        platform = build_platform(args.root, checkpoints=parse_bindings(args.checkpoint))
    except DefinitionsRootError as exc:
        parser.exit(2, f"pathology-ai-embed: error: {exc}\n")
    except DomainError as exc:
        parser.exit(2, f"pathology-ai-embed: error: {exc.code}: {exc}\n")
    source = ImageSource(ImageId(args.image_id), args.file, KNOWN_MODALITIES[args.modality])
    try:
        outcome = platform.embedding_runs.run(
            source,
            platform.pipelines.get(pipeline_ref),
            args.output_dir,
            scene=args.scene,
            backend=args.backend,
            overrides=args.override,
        )
    except DomainError as exc:
        parser.exit(3, f"pathology-ai-embed: {exc.code}: {exc}\n")
    m, metrics = outcome.manifest, outcome.payload.metrics
    if args.manifest_out is not None:
        args.manifest_out.write_text(canonical_json(m) + "\n")
    run = outcome.execution.run
    report = {
        "notice": m.notice,
        "pipeline": str(pipeline_ref),
        "run": {"status": run.status.value, "usage_mode": run.usage_mode.value},
        "image_id": m.image_id.value,
        "reader": f"{m.reader.name} {m.reader.version}",
        "patch_counts": dict(outcome.patch_manifest.counts),
        "plan_digest": m.plan_digest,
        "patch_manifest_digest": m.patch_manifest_digest,
        "encoder": to_canonical(m.encoder),
        "transforms": list(m.transforms.names),
        "resolution": to_canonical(m.resolution),
        "embeddings": {
            "rows": m.row_count,
            "dim": m.embedding_dim,
            "dtype": m.embedding_dtype,
            "store_format": m.store.format,
            "store_id": m.store.store_id,
            "chunks": m.store.chunk_count,
            "chunk_rows": m.store.chunk_rows,
        },
        "run_identity": m.run_identity,
        "content_digest": m.content_digest,
        "embedding_identity": m.embedding_identity,
        "manifest_digest": m.manifest_digest,
        "limitations": list(m.limitations),
        "metrics": to_canonical(metrics),
        "first_rows": [
            {"row": r.row, "patch_id": r.patch_id, "level0": to_canonical(r.level0)}
            for r in m.records[:3]
        ],
    }
    json.dump(report, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


# --------------------------------------------------------------------------- MIL (SPEC-007)

MIL_NOTICE = (
    "research use only: slide-level MIL results are technical evidence; metrics on synthetic "
    "data are not clinical or biomarker performance"
)


def synthetic_experiment_yaml(kind: str, labels: str = "labels.csv") -> str:
    """The example experiment configuration of a synthetic cohort (kept in sync with the
    checked-in `projects/experiments/mil-synthetic-*.yaml`)."""
    if kind == "binary":
        task = (
            "  id: synthetic-binary-target\n"
            '  version: "1"\n'
            "  type: binary_classification\n"
            "  classes: [class-a, class-b]\n"
            "  positive_class: class-b\n"
        )
        model = (
            "  architecture: attention-mil\n"
            "  hyperparameters: {attention_dim: 16, dropout: 0.0, gated: true, hidden_dim: 32}\n"
        )
    else:
        task = (
            "  id: synthetic-multiclass-target\n"
            '  version: "1"\n'
            "  type: multiclass_classification\n"
            "  classes: [class-a, class-b, class-c]\n"
        )
        model = "  architecture: mean-pooling\n  hyperparameters: {dropout: 0.0}\n"
    return (
        "# SYNTHETIC example: generated classes with an injected signal; no clinical meaning.\n"
        "schema: pathology-ai.mil-experiment-config/1\n"
        f"name: synthetic-{kind}\n"
        f"task:\n{task}"
        "dataset:\n"
        f"  id: synthetic-{kind}\n"
        '  version: "1"\n'
        f"  labels: {labels}\n"
        "  label_source: synthetic-generator\n"
        f'  label_source_version: "{PLUGIN_VERSION_MIL}"\n'
        "  compatibility_policy: exact@1\n"
        "split:\n"
        "  strategy: group-stratified@1\n"
        "  seed: 7\n"
        "  fractions: {train: 0.6, validation: 0.2, test: 0.2}\n"
        f"model:\n{model}"
        "training:\n"
        "  seed: 13\n"
        "  epochs: 40\n"
        "  batch_slides: 4\n"
        "  optimizer: {name: adam, learning_rate: 0.005, weight_decay: 0.0001}\n"
        "  gradient_clip_norm: 5.0\n"
        "  class_weighting: false\n"
        "  early_stopping: {metric: validation_loss, mode: min, patience: 8, min_delta: 0.0}\n"
        "  device: cpu\n"
        "  bags:\n"
        "    train: {max_instances: 48, seed: 13, max_batch_bytes: 67108864}\n"
        "    eval: {max_instances: null, seed: 0, max_batch_bytes: 67108864}\n"
    )


def _mil_synthetic(args: argparse.Namespace) -> dict[str, object]:
    from infrastructure.embedding_store import NumpyEmbeddingStoreProvider
    from infrastructure.mil_config import write_labels
    from plugins.synthetic.mil import synthetic_cohort, write_bag

    out = Path(args.out)
    binary = args.task == "binary"
    classes = ("class-a", "class-b") if binary else ("class-a", "class-b", "class-c")
    cohort = synthetic_cohort(
        classes, binary=binary, groups_per_class=args.groups_per_class, seed=args.seed
    )
    provider = NumpyEmbeddingStoreProvider(out / "stores")
    rows = []
    for slide in cohort:
        store_id = write_bag(provider, slide.slide_id, slide.rows)
        rows.append(
            {
                "slide_id": slide.slide_id,
                "store_id": store_id,
                "label": slide.label,
                "group_id": slide.group_id,
                "status": "eligible",
            }
        )
    write_labels(out / "labels.csv", rows)
    (out / "experiment.yaml").write_text(synthetic_experiment_yaml(args.task), encoding="utf-8")
    return {
        "notice": "SYNTHETIC cohort: seeded noise with an injected class signal",
        "slides": len(cohort),
        "groups": len({s.group_id for s in cohort}),
        "stores": str(out / "stores"),
        "labels": str(out / "labels.csv"),
        "config": str(out / "experiment.yaml"),
    }


def _mil_dataset(services: MILServices, cfg: MILExperimentConfig) -> MILDatasetManifest:
    from bootstrap import mil_dataset

    return mil_dataset(services, cfg)


def _mil_split(
    services: MILServices, cfg: MILExperimentConfig, dataset: MILDatasetManifest
) -> SplitManifest:
    from bootstrap import mil_split

    return mil_split(services, cfg, dataset)


def _report_json(report: ClassificationReport) -> object:
    return to_canonical(report)


def _dataset_summary(d: MILDatasetManifest) -> dict[str, object]:
    return {
        "ref": d.ref,
        "digest": d.digest,
        "slides": len(d.records),
        "status_counts": d.counts(),
        "compatibility_policy": d.compatibility_policy,
        "compatibility_key": d.compatibility_key,
        "feature_dim": d.feature_dim,
    }


def _split_summary(s: SplitManifest) -> dict[str, object]:
    return {
        "split_id": s.split_id,
        "digest": s.digest,
        "strategy": s.strategy,
        "partitions": {
            p.partition.value: {
                "slides": len(p.slide_ids),
                "groups": p.group_count,
                "classes": dict(p.class_counts),
            }
            for p in s.partitions
        },
        "group_overlap": list(s.group_overlap),
    }


def _training_summary(outcome: TrainingOutcome) -> dict[str, object]:
    c = outcome.checkpoint
    h = c.history
    return {
        "experiment_identity": c.experiment_identity,
        "checkpoint_id": c.checkpoint_id,
        "checkpoint_digest": c.digest,
        "weights_sha256": c.weights_sha256,
        "reused": outcome.reused,
        "model": c.experiment.model.ref,
        "parameters": c.parameter_count,
        "runtime": dict(c.experiment.runtime)
        if isinstance(c.experiment, ExperimentSpec)
        else {"execution_profile": c.experiment.execution_profile.ref},
        "epochs_run": len(h.epochs),
        "best_epoch": h.best_epoch,
        "selection_metric": h.selection_metric,
        "best_value": h.best_value,
        "stopped_early": h.stopped_early,
        "measurements": None
        if outcome.measurements is None
        else to_canonical(outcome.measurements),
    } | _v2_summary(outcome)


def _v2_summary(outcome: TrainingOutcome) -> dict[str, object]:
    """v2 only (SPEC-009): execution profile, numerics status and placement (provenance)."""
    exp = outcome.checkpoint.experiment
    if isinstance(exp, ExperimentSpec):
        return {}
    p = exp.execution_profile
    return {
        "execution_profile": {
            "ref": p.ref,
            "schema": p.schema_version,
            "numerics": {"policy": p.numerics.policy, "status": p.numerics.status.value},
        },
        "placement": None if outcome.placement is None else to_canonical(outcome.placement),
    }


def mil_main(argv: Sequence[str] | None = None) -> int:
    """`pathology-ai-mil`: labelled datasets, group-aware splits, MIL training, evaluation and
    slide-level prediction over finalized embedding stores. Prints JSON summaries."""
    parser = argparse.ArgumentParser(
        prog="pathology-ai-mil",
        description="MIL slide-level classification over finalized embedding bags. Research use.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def stores(p: argparse.ArgumentParser) -> None:
        p.add_argument("--store-root", type=Path, action="append", required=True)

    syn = sub.add_parser("synthetic", help="write a SYNTHETIC labelled cohort of stores")
    syn.add_argument("--out", type=Path, required=True)
    syn.add_argument("--task", choices=("binary", "multiclass"), default="binary")
    syn.add_argument("--groups-per-class", type=int, default=30)
    syn.add_argument("--seed", type=int, default=0)

    ds = sub.add_parser("dataset", help="build and write a dataset manifest")
    ds.add_argument("--config", type=Path, required=True)
    ds.add_argument("--out", type=Path, required=True)
    stores(ds)

    sp = sub.add_parser("split", help="generate or import, then write, a split manifest")
    sp.add_argument("--config", type=Path, required=True)
    sp.add_argument("--dataset", type=Path, required=True)
    sp.add_argument("--out", type=Path, required=True)

    tr = sub.add_parser("train", help="train and persist the validation-selected checkpoint")
    tr.add_argument("--config", type=Path, required=True)
    tr.add_argument("--dataset", type=Path, required=True)
    tr.add_argument("--split", type=Path, required=True)
    tr.add_argument("--checkpoints", type=Path, required=True)
    stores(tr)

    ev = sub.add_parser("evaluate", help="metrics and predictions on one partition")
    ev.add_argument("--checkpoints", type=Path, required=True)
    ev.add_argument("--experiment", required=True)
    ev.add_argument("--dataset", type=Path, required=True)
    ev.add_argument("--split", type=Path, required=True)
    ev.add_argument("--partition", choices=[p.value for p in Partition], required=True)
    ev.add_argument("--out", type=Path, required=True)
    stores(ev)

    pr = sub.add_parser("predict", help="slide-level inference on compatible bags")
    pr.add_argument("--checkpoints", type=Path, required=True)
    pr.add_argument("--experiment", required=True)
    pr.add_argument("--slides", type=Path, required=True, help="CSV with slide_id,store_id")
    pr.add_argument("--out", type=Path, required=True)
    stores(pr)

    run = sub.add_parser("run", help="dataset, split, train, then evaluate validation and test")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    stores(run)

    args = parser.parse_args(argv)
    try:
        report = _mil_command(args)
    except DomainError as exc:
        parser.exit(3, f"pathology-ai-mil: {exc.code}: {exc}\n")
    json.dump({"notice": MIL_NOTICE, **report}, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


def _mil_command(args: argparse.Namespace) -> dict[str, object]:
    from infrastructure.mil_artifacts import read_dataset, read_split, write_once
    from infrastructure.mil_config import load_experiment_config

    if args.command == "synthetic":
        return _mil_synthetic(args)
    checkpoints = getattr(args, "checkpoints", None) or Path(getattr(args, "out", "."))
    services = build_mil(getattr(args, "store_root", None) or [Path(".")], checkpoints)
    if args.command == "dataset":
        cfg = load_experiment_config(args.config)
        dataset = _mil_dataset(services, cfg)
        write_once(args.out, dataset)
        return {"dataset": _dataset_summary(dataset)}
    if args.command == "split":
        cfg = load_experiment_config(args.config)
        dataset = read_dataset(args.dataset)
        split = _mil_split(services, cfg, dataset)
        write_once(args.out, split)
        return {"split": _split_summary(split)}
    if args.command == "train":
        cfg = load_experiment_config(args.config)
        dataset, split = read_dataset(args.dataset), read_split(args.split)
        exp = _mil_experiment(services, cfg, dataset, split)
        return {"training": _training_summary(services.training.train(exp, dataset, split))}
    if args.command == "evaluate":
        dataset, split = read_dataset(args.dataset), read_split(args.split)
        outcome = services.training.evaluate(
            args.experiment, dataset, split, Partition(args.partition)
        )
        write_once(args.out, outcome.predictions)
        return _evaluation_summary(outcome)
    if args.command == "predict":
        slides = _slide_table(args.slides)
        manifest = services.training.predict(args.experiment, slides)
        write_once(args.out, manifest)
        return {
            "predictions": len(manifest.predictions),
            "content_digest": manifest.content_digest,
            "classes": list(manifest.classes),
            "counts": _predicted_counts(manifest),
        }
    # run
    cfg = load_experiment_config(args.config)
    out = Path(args.out)
    services = build_mil(args.store_root, out / "checkpoints")
    dataset = _mil_dataset(services, cfg)
    write_once(out / "dataset.json", dataset)
    split = _mil_split(services, cfg, dataset)
    write_once(out / "split.json", split)
    exp = _mil_experiment(services, cfg, dataset, split)
    training = services.training.train(exp, dataset, split)
    result: dict[str, object] = {
        "dataset": _dataset_summary(dataset),
        "split": _split_summary(split),
        "training": _training_summary(training),
    }
    for partition in (Partition.VALIDATION, Partition.TEST):
        if not split.members(partition):
            continue
        outcome = services.training.evaluate(exp.identity, dataset, split, partition)
        write_once(out / f"predictions-{partition.value}.json", outcome.predictions)
        result[partition.value] = _evaluation_summary(outcome)
    return result


def _mil_experiment(
    services: MILServices,
    cfg: MILExperimentConfig,
    dataset: MILDatasetManifest,
    split: SplitManifest,
) -> ExperimentSpec | ExperimentSpecV2:
    return services.training.experiment(
        name=cfg.name,
        dataset=dataset,
        split=split,
        architecture=cfg.architecture,
        hyperparameters=cfg.hyperparameters,
        training=cfg.training,
        accepted_key=cfg.accepted_key,
        identity_version=cfg.identity_version,
        numerics=cfg.numerics,
    )


def _predicted_counts(manifest: PredictionManifest) -> dict[str, int]:
    counts = dict.fromkeys(manifest.classes, 0)
    for p in manifest.predictions:
        counts[p.predicted_class] += 1
    return counts


def _evaluation_summary(outcome: EvaluationOutcome) -> dict[str, object]:
    m = outcome.predictions
    return {
        "partition": None if m.partition is None else m.partition.value,
        "slides": len(m.predictions),
        "loss": outcome.loss,
        "metrics": _report_json(outcome.report),
        "predictions_digest": m.content_digest,
        "checkpoint_id": m.checkpoint_id,
        "measurements": to_canonical(outcome.measurements),
    }


def _slide_table(path: Path) -> list[tuple[str, str]]:
    import csv

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not {"slide_id", "store_id"} <= set(reader.fieldnames or ()):
            raise MILDatasetError(f"{path.name} needs slide_id and store_id columns")
        return [(row["slide_id"].strip(), row["store_id"].strip()) for row in reader]


# --------------------------------------------------------------------------- cohorts (SPEC-008)

COHORT_NOTICE = (
    "Cohort reconciliation only: no image was read, no model was run. Eligibility is "
    "provisional while image integrity gates are open. No clinical claim is made."
)
INVENTORY_NOTICE = (
    "Image inventory: files were read and hashed, never modified, decoded or uploaded. A scoped "
    "inventory never closes cohort-wide integrity gates. No model was run."
)
PILOT_NOTICE = (
    "Pilot selection only: no image was read or downloaded, no model was run. Pending decisions "
    "gate any pilot execution."
)


def _root_binding(text: str) -> tuple[str, Path]:
    name, sep, path = text.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, Path(path).expanduser()


def _cohort_summary(manifest: CohortManifest) -> dict[str, object]:
    from collections import Counter

    from application.cohort_service import split_assignment

    records = manifest.records
    status = Counter(r.status.value for r in records)
    reasons = Counter(f"{r.status.value}:{r.reason_code}" for r in records if r.reason_code)
    provisional = sum(r.provisional for r in records)
    assignment = split_assignment(manifest, allow_provisional=True)
    return {
        "cohort": manifest.ref,
        "manifest_id": manifest.manifest_id,
        "manifest_digest": manifest.digest,
        "records": len(records),
        "groups": len({r.group_id for r in records}),
        "status": dict(sorted(status.items())),
        "reasons": dict(sorted(reasons.items())),
        "provisional": provisional,
        "split": {
            "strategy": manifest.split.strategy,
            "test_role": manifest.split.test_role,
            "assignment_digest": manifest.split.assignment_digest,
            "slides": len(assignment),
            "partitions": to_canonical(manifest.split.partitions),
        },
        "sources": [
            {"source": s.source_id, "file": s.file_name, "sha256": s.sha256, "rows": s.rows}
            for s in manifest.sources
        ],
        "pending_decisions": [
            d.decision_id for d in manifest.decisions if d.status.value == "pending"
        ],
    }


def cohort_main(argv: Sequence[str] | None = None) -> int:
    """`pathology-ai-cohort`: reconcile declared label sources into a versioned, write-once
    cohort manifest, or verify an existing one. Prints JSON summaries."""
    parser = argparse.ArgumentParser(
        prog="pathology-ai-cohort",
        description="Cohort label reconciliation and manifests (SPEC-008). Research use.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    rec = sub.add_parser("reconcile", help="read sources, reconcile, write the manifest once")
    rec.add_argument("--config", type=Path, required=True)
    rec.add_argument(
        "--source-root", type=_root_binding, action="append", default=[], metavar="NAME=PATH"
    )
    rec.add_argument("--resolutions", type=Path, help="owner-approved conflict resolutions")
    rec.add_argument("--out", type=Path, help="directory for manifest, split and reconciliation")
    ver = sub.add_parser("verify", help="re-read a manifest and re-derive every summary")
    ver.add_argument("--manifest", type=Path, required=True)
    inv = sub.add_parser(
        "inventory", help="hash image files under named roots (read-only) and map them to slides"
    )
    inv.add_argument("--manifest", type=Path, required=True)
    inv.add_argument("--root", type=_root_binding, action="append", default=[], metavar="NAME=PATH")
    inv.add_argument(
        "--listing",
        type=_root_binding,
        action="append",
        default=[],
        metavar="NAME=FILE",
        help="saved object-store listing (list-objects-v2 JSON); metadata only, never hashed",
    )
    inv.add_argument("--pattern", action="append", required=True, help="file name glob")
    inv.add_argument("--out", type=Path, help="directory; writes <inventory id>/ once")
    pil = sub.add_parser("pilot", help="deterministic pilot selection from approved partitions")
    pil.add_argument("--manifest", type=Path, required=True)
    pil.add_argument("--criteria", type=Path, required=True)
    pil.add_argument("--inventory", type=Path, help="inventory taken against the same manifest")
    pil.add_argument("--out", type=Path, help="directory; writes <selection id>/ once")
    args = parser.parse_args(argv)
    try:
        report = _cohort_command(args)
    except DomainError as exc:
        parser.exit(3, f"pathology-ai-cohort: {exc.code}: {exc}\n")
    notice = {"inventory": INVENTORY_NOTICE, "pilot": PILOT_NOTICE}.get(args.command, COHORT_NOTICE)
    json.dump({"notice": notice, **report}, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


def _cohort_command(args: argparse.Namespace) -> dict[str, object]:
    from application.cohort_service import CohortService
    from infrastructure.cohort_sources import (
        CsvCohortSourceReader,
        load_cohort_config,
        load_resolutions,
        read_manifest,
        write_cohort_outputs,
    )

    if args.command == "verify":
        return _cohort_summary(read_manifest(args.manifest))
    if args.command == "inventory":
        return _inventory_command(args, read_manifest(args.manifest))
    if args.command == "pilot":
        return _pilot_command(args, read_manifest(args.manifest))
    config = load_cohort_config(args.config)
    reader = CsvCohortSourceReader(config, dict(args.source_root))
    resolutions = load_resolutions(args.resolutions) if args.resolutions else ()
    manifest = CohortService(reader).reconcile(config.definition, resolutions=resolutions)
    summary = _cohort_summary(manifest)
    if args.out is not None:
        summary["written"] = write_cohort_outputs(args.out, manifest)
    return summary


def _inventory_command(args: argparse.Namespace, manifest: CohortManifest) -> dict[str, object]:
    from application.wsi_inventory_service import WSIInventoryService, scoped_summary
    from infrastructure.wsi_inventory import (
        LocalWSIObjectSource,
        ObjectListingSource,
        write_inventory,
    )
    from ports import WSIObjectSource

    def progress(uri: str, size: int) -> None:
        sys.stderr.write(f"hashing {uri} ({size / 1e9:.2f} GB)\n")

    sources: list[WSIObjectSource] = []
    if args.root:
        sources.append(LocalWSIObjectSource(dict(args.root), args.pattern, progress=progress))
    for name, listing in args.listing:
        sources.append(
            ObjectListingSource(
                name, "remote object listing (metadata only)", listing, args.pattern
            )
        )
    inventory = WSIInventoryService(sources).inventory(manifest)
    summary = scoped_summary(inventory, manifest)
    summary["skipped_symlinks"] = sum(getattr(s, "skipped_links", 0) for s in sources)
    if args.out is not None:
        summary["written"] = str(write_inventory(args.out, inventory))
    return summary


def _pilot_command(args: argparse.Namespace, manifest: CohortManifest) -> dict[str, object]:
    from domain.pilot import select_pilot
    from infrastructure.wsi_inventory import load_pilot_criteria, read_inventory, write_pilot

    inventory = read_inventory(args.inventory) if args.inventory else None
    selection = select_pilot(manifest, load_pilot_criteria(args.criteria), inventory)
    summary: dict[str, object] = {
        "selection_id": selection.selection_id,
        "selection_digest": selection.digest,
        **to_canonical(selection),
    }
    if args.out is not None:
        summary["written"] = str(write_pilot(args.out, selection))
    return summary


# --------------------------------------------------------------- datasets (SPEC-010 Unit 001)

DATASET_NOTICE = (
    "Dataset onboarding only: facts and their binding to a task. No model was run and no image "
    "was decoded. Labels become classes only through the declared binding; nothing is inferred."
)


def _load_dataset_any(path: Path) -> object:
    """A dataset directory (`dataset.yaml` + table) or a written `dataset-manifest.json`."""
    from infrastructure.dataset_sources import (
        DESCRIPTOR_FILE,
        MANIFEST_FILE,
        load_dataset,
        read_dataset_manifest,
    )

    if path.is_dir() and (path / DESCRIPTOR_FILE).exists():
        return load_dataset(path)
    if path.is_dir():
        return read_dataset_manifest(path / MANIFEST_FILE)
    return read_dataset_manifest(path)


def _bound_summary(bound: object) -> dict[str, object]:
    from collections import Counter

    from domain.task_binding import BoundDataset

    assert isinstance(bound, BoundDataset)
    eligible = bound.eligible()
    return {
        "bound_id": bound.bound_id,
        "bound_digest": bound.digest,
        "dataset": bound.dataset_ref,
        "dataset_digest": bound.dataset_digest,
        "task": f"{bound.binding.task.task_id}@{bound.binding.task.version}",
        "task_type": bound.binding.task.task_type.value,
        "classes": list(bound.binding.task.classes),
        "label_field": bound.binding.label_field,
        "records": len(bound.records),
        "eligible": len(eligible),
        "patients": len({r.patient_id for r in eligible}),
        "excluded": dict(
            sorted(Counter(r.reason for r in bound.records if r.reason is not None).items())
        ),
        "classes_eligible": {
            c: sum(r.label == c for r in eligible) for c in bound.binding.task.classes
        },
        "partitions": dict(
            sorted(Counter(r.partition.value for r in eligible if r.partition).items())
        ),
        "derivation": dict(bound.derivation),
        "label_source": bound.dataset_ref,
        "label_source_version": bound.bound_id,
        "limitations": list(bound.limitations),
    }


def dataset_main(argv: Sequence[str] | None = None) -> int:
    """`pathology-ai-dataset`: validate a task-agnostic dataset manifest, bind it to a task and
    generate the slide list, label table and split table the existing stages consume."""
    parser = argparse.ArgumentParser(
        prog="pathology-ai-dataset",
        description="Dataset onboarding (SPEC-010). Research use.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    root_arg = {"type": _root_binding, "action": "append", "default": [], "metavar": "NAME=PATH"}
    val = sub.add_parser("validate", help="validate a dataset; optionally check its files")
    val.add_argument("--dataset", type=Path, required=True)
    val.add_argument("--root", **root_arg)  # type: ignore[arg-type]
    val.add_argument("--check-files", action="store_true", help="existence and content format")
    val.add_argument("--verify-checksums", action="store_true", help="full-file SHA-256")
    val.add_argument("--out", type=Path, help="directory; writes dataset-manifest.json once")
    des = sub.add_parser("describe", help="counts by patient, partition, tissue, label value")
    des.add_argument("--dataset", type=Path, required=True)
    bnd = sub.add_parser("bind", help="bind a dataset to a task and split request")
    bnd.add_argument("--dataset", type=Path, required=True)
    bnd.add_argument("--binding", type=Path, required=True)
    bnd.add_argument("--out", type=Path, help="directory; writes the bound dataset and split once")
    coh = sub.add_parser("from-cohort", help="read-only projection of a cohort/1 manifest")
    coh.add_argument("--manifest", type=Path, required=True)
    coh.add_argument("--root", required=True, help="root name the image files live under")
    coh.add_argument("--format", required=True, help="declared image format code")
    coh.add_argument("--license", required=True, help="licence of the images and labels")
    coh.add_argument("--access-terms", required=True, help="data access / use terms")
    coh.add_argument("--out", type=Path, help="directory; writes dataset-manifest.json once")
    sl = sub.add_parser("slide-list", help="extraction slide list of the eligible slides")
    sl.add_argument("--dataset", type=Path, required=True)
    sl.add_argument("--bound", type=Path, required=True)
    sl.add_argument("--root", **root_arg)  # type: ignore[arg-type]
    sl.add_argument("--out", type=Path, required=True)
    lt = sub.add_parser("label-table", help="SPEC-007 label table over finalized stores")
    lt.add_argument("--bound", type=Path, required=True)
    lt.add_argument("--stores", type=Path, required=True, help="CSV with image_id,store_id")
    lt.add_argument("--out", type=Path, required=True)
    st = sub.add_parser("split-table", help="SPEC-007 split table (imported or hybrid splits)")
    st.add_argument("--bound", type=Path, required=True)
    st.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = _dataset_command(args)
    except DomainError as exc:
        parser.exit(3, f"pathology-ai-dataset: {exc.code}: {exc}\n")
    json.dump({"notice": DATASET_NOTICE, **report}, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


def _dataset_command(args: argparse.Namespace) -> dict[str, object]:
    from collections import Counter

    from application.dataset_service import DatasetService
    from bootstrap import build_image_backends
    from domain.dataset_contract import DatasetManifest, from_cohort
    from domain.mil import GENERATED_STRATEGY
    from infrastructure.cohort_sources import read_manifest
    from infrastructure.dataset_sources import (
        load_binding,
        load_store_map,
        read_bound,
        write_bound,
        write_dataset_manifest,
        write_table_once,
    )
    from infrastructure.format_support import FORMAT_SUPPORT, require_known
    from infrastructure.mil_config import LABEL_COLUMNS
    from infrastructure.wsi_inventory import sha256_file

    service = DatasetService(FORMAT_SUPPORT)
    if args.command == "from-cohort":
        projected = from_cohort(
            read_manifest(args.manifest),
            root=args.root,
            image_format=require_known(args.format),
            license=args.license,
            access_terms=args.access_terms,
        )
        summary = service.describe(projected)
        if args.out is not None:
            summary["written"] = str(write_dataset_manifest(args.out, projected))
        return summary
    if args.command in ("label-table", "split-table"):
        bound = read_bound(args.bound)
        if args.command == "label-table":
            rows = DatasetService.label_table(bound, load_store_map(args.stores))
            sha = write_table_once(args.out, LABEL_COLUMNS, rows)
            return {
                "bound_id": bound.bound_id,
                "rows": len(rows),
                "written": str(args.out),
                "sha256": sha,
                "label_source": bound.dataset_ref,
                "label_source_version": bound.bound_id,
            }
        rows = DatasetService.split_table(bound)
        sha = write_table_once(args.out, ("slide_id", "partition"), rows)
        return {
            "bound_id": bound.bound_id,
            "rows": len(rows),
            "written": str(args.out),
            "sha256": sha,
        }

    dataset = _load_dataset_any(args.dataset)
    assert isinstance(dataset, DatasetManifest)
    if args.command == "describe":
        return service.describe(dataset)
    if args.command == "validate":
        summary = service.describe(dataset)
        if args.check_files or args.verify_checksums:
            checker = DatasetService(
                FORMAT_SUPPORT, build_image_backends(), lambda p: sha256_file(p)[0]
            )
            checks = checker.check_files(
                dataset, dict(args.root), verify_checksums=args.verify_checksums
            )
            summary["files"] = {
                "checked": len(checks),
                "checksums": dict(sorted(Counter(c.checksum for c in checks).items())),
                "detected_formats": dict(
                    sorted(Counter(c.detected_format or "<none>" for c in checks).items())
                ),
                # Evidence per content variant (e.g. "real-fixture validated (F-SVS-02)" or
                # "synthetic only"): a supported format code does not certify every variant.
                "variants": dict(sorted(Counter(c.variant or "<none>" for c in checks).items())),
            }
        if args.out is not None:
            summary["written"] = str(write_dataset_manifest(args.out, dataset))
        return summary
    if args.command == "bind":
        binding, split = load_binding(args.binding)
        bound = DatasetService.bind(dataset, binding, split)
        summary = _bound_summary(bound)
        if args.out is not None:
            written = {
                "dataset": str(write_dataset_manifest(args.out, dataset)),
                "bound": str(write_bound(args.out, bound)),
            }
            if split.strategy != GENERATED_STRATEGY:
                table = args.out / "split.csv"
                rows = DatasetService.split_table(bound)
                write_table_once(table, ("slide_id", "partition"), rows)
                written["split"] = str(table)
            summary["written"] = written
        return summary
    bound = read_bound(args.bound)
    rows = service.slide_list(dataset, bound, dict(args.root))
    sha = write_table_once(args.out, ("image_id", "source", "sha256"), rows)
    return {"bound_id": bound.bound_id, "rows": len(rows), "written": str(args.out), "sha256": sha}


# ----------------------------------------------------------- research projects (SPEC-010 Unit 002)

PROJECT_NOTICE = (
    "Research project (SPEC-010): research use only. Execution is identity version 1 on CPU; "
    "no GPU is acquired. Metrics are slide-level. Isolation is application-level within one "
    "researcher instance, not operating-system security."
)
# Exit codes of `pathology-ai-project` (the SPEC-011 Makefile wraps them unchanged).
PROJECT_EXIT_OK = 0
PROJECT_EXIT_USAGE = 2  # bad arguments, or no pipeline definitions found
PROJECT_EXIT_REFUSED = 3  # invalid contract or input, isolation, integrity or provenance refusal
PROJECT_EXIT_PREREQUISITE = 4  # an earlier stage has not run; it is never run implicitly
PROJECT_EXIT_BUSY = 5  # another command of the project (or a store / experiment) is in progress


def project_main(argv: Sequence[str] | None = None) -> int:
    """`pathology-ai-project`: one declarative research project drives validation, planning,
    extraction, training, evaluation and reporting through the existing stages. JSON on stdout;
    `pathology-ai-project: <CODE>: <message>` on stderr with exit code 3, 4 or 5 otherwise."""
    from bootstrap import build_research_projects
    from domain.errors import (
        EmbeddingStoreBusyError,
        ExperimentBusyError,
        ProjectBusyError,
        ProjectPrerequisiteError,
    )

    parser = argparse.ArgumentParser(
        prog="pathology-ai-project",
        description="Research projects (SPEC-010): validate, plan, extract, train, evaluate, "
        "report. Research use.",
    )
    parser.add_argument("--root", type=Path, default=None, help="directory with pipelines/")
    sub = parser.add_subparsers(dest="command", required=True)
    help_text = {
        "init": "write a template, or claim and lay out the artifact root (never overwrites)",
        "validate": "check the project, dataset, binding, pipeline and inputs (writes nothing)",
        "plan": "stages done, reusable, missing or blocked (writes nothing, runs nothing)",
        "extract": "patch embedding of every eligible slide (reuses finalized stores)",
        "train": "MIL training (reuses a published checkpoint; never evaluates)",
        "evaluate": "slide-level predictions and metrics (never trains)",
        "report": "report facts from the records (never evaluates)",
    }
    for name, text in help_text.items():
        cmd = sub.add_parser(name, help=text)
        cmd.add_argument(
            "--project", type=Path, required=True, help="project directory or research-project.yaml"
        )
        if name == "validate":
            cmd.add_argument("--check-files", action="store_true", help="existence and format")
            cmd.add_argument("--verify-checksums", action="store_true", help="full-file SHA-256")
    args = parser.parse_args(argv)
    try:
        service = build_research_projects(args.root)
        command = getattr(service, args.command)
        if args.command == "validate":
            report = command(
                args.project, check_files=args.check_files, verify_checksums=args.verify_checksums
            )
        else:
            report = command(args.project)
    except DefinitionsRootError as exc:
        parser.exit(PROJECT_EXIT_USAGE, f"pathology-ai-project: error: {exc}\n")
    except DomainError as exc:
        code = (
            PROJECT_EXIT_PREREQUISITE
            if isinstance(exc, ProjectPrerequisiteError)
            else PROJECT_EXIT_BUSY
            if isinstance(exc, ProjectBusyError | EmbeddingStoreBusyError | ExperimentBusyError)
            else PROJECT_EXIT_REFUSED
        )
        parser.exit(code, f"pathology-ai-project: {exc.code}: {exc}\n")
    json.dump({"notice": PROJECT_NOTICE, "command": args.command, **report}, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return PROJECT_EXIT_OK


# --------------------------------------------------------------- orchestration (SPEC-009 Unit 004)

_UNITS = {"": 1, "B": 1, "KIB": 2**10, "MIB": 2**20, "GIB": 2**30, "TIB": 2**40}


def _bytes(text: str) -> int:
    t = text.strip().upper()
    number = t.rstrip("KMGTIB")
    unit = t[len(number) :]
    if unit not in _UNITS or not number:
        raise argparse.ArgumentTypeError(f"invalid size {text!r} (e.g. 512MiB, 50GiB)")
    return int(float(number) * _UNITS[unit])


def _orchestrate_submit(args: argparse.Namespace) -> dict[str, object]:
    import csv

    from bootstrap import resolve_definitions_root
    from domain.errors import JobSpecError
    from domain.execution import STRICT_FP32
    from domain.orchestration import (
        ComputeRequest,
        DeviceClass,
        ExtractionWork,
        JobKind,
        JobSpec,
        MILWork,
        Operational,
        ResourceRequest,
        RetryPolicy,
        estimate_extraction_bytes,
        parse_slide_rows,
        pipeline_digest,
    )
    from infrastructure.ledger import open_reader
    from plugins.embedding.operations import EMBED_PATCHES

    retry = RetryPolicy(max_crash_retries=args.max_retries)
    compute = ComputeRequest(DeviceClass(args.device), accelerator_model=args.accelerator_model)
    common = {"authorization": args.authorization, "generation": args.generation}
    jobs: list[JobSpec] = []
    batch_doc: dict[str, object] | None = None
    if args.slides is not None:
        if args.pipeline is None or args.output is None:
            raise JobSpecError("--slides needs --pipeline and --output")
        pid, _, version = str(args.pipeline).partition("@")
        platform = build_platform(args.root)
        pipeline = platform.pipelines.get(PipelineRef(PipelineId(pid), Version(version)))
        embed = [st for st in pipeline.stages if st.operation == EMBED_PATCHES]
        if len(embed) != 1:
            raise JobSpecError(f"{args.pipeline} has no single embed.patches stage")
        cfg = embed[0].config_dict()
        if cfg.get("identity_version") != 2 or cfg.get("numerics") != STRICT_FP32:
            raise JobSpecError(
                f"{args.pipeline} must declare identity_version 2 and numerics {STRICT_FP32}"
            )
        with open(args.slides, newline="", encoding="utf-8") as f:
            batch = parse_slide_rows(list(csv.DictReader(f)))
        output = str(Path(args.output).resolve())
        for e in batch.entries:
            source = Path(e.source)
            if not source.is_absolute():
                source = (Path(args.slides).parent / source).resolve()
            if not source.is_file():
                raise JobSpecError(f"{e.image_id}: the source is not a readable file")
            if args.disk_estimate is not None:
                disk = args.disk_estimate
            else:
                if args.embedding_dim is None:
                    raise JobSpecError("give --disk-estimate or --embedding-dim")
                rows = e.max_patches or args.max_patches or int(cfg.get("max_patches", 0))
                disk = estimate_extraction_bytes(
                    rows, args.embedding_dim, int(cfg.get("batch_size", 8))
                )
            jobs.append(
                JobSpec(
                    kind=JobKind.EXTRACTION,
                    work=ExtractionWork(
                        pipeline=str(args.pipeline),
                        pipeline_digest=pipeline_digest(pipeline),
                        overrides=tuple(args.override),
                        image_id=e.image_id,
                        source_sha256=e.sha256,
                        scene=e.scene,
                        output_root=output,
                        backend=args.backend,
                    ),
                    compute=compute,
                    resources=ResourceRequest(disk_bytes=disk, wall_time_s=args.wall_time),
                    requires=(),
                    operational=Operational(
                        locator=str(source),
                        retry=retry,
                        priority=args.priority,
                        submitted_by=args.submitted_by,
                        note=args.note,
                        batch=batch.digest,
                    ),
                    **common,
                )
            )
        batch_doc = {
            "digest": batch.digest,
            "entries": [
                {
                    "image_id": e.image_id,
                    "source": e.source,
                    "sha256": e.sha256,
                    "scene": e.scene,
                    "max_patches": e.max_patches,
                }
                for e in batch.entries
            ],
        }
    elif args.mil is not None:
        from infrastructure.job_inputs import bind_mil_inputs
        from infrastructure.mil_config import load_experiment_config

        if args.output is None or not args.store_root:
            raise JobSpecError("--mil needs --output and at least one --store-root")
        config = Path(args.mil).resolve()
        mil_cfg = load_experiment_config(config)
        if mil_cfg.identity_version != 2 or mil_cfg.numerics != STRICT_FP32:
            raise JobSpecError(f"--mil needs identity_version 2 and numerics {STRICT_FP32}")
        if mil_cfg.training.device.partition(":")[0] != args.device:
            raise JobSpecError("--device must be the configuration's device kind")
        config_sha256, bound_inputs = bind_mil_inputs(config)
        requires = list(args.requires)
        if args.requires_batch:
            reader = open_reader(args.run)
            try:
                for digest_ in args.requires_batch:
                    requires += reader.batch_jobs(digest_)
            finally:
                reader.close()
        jobs.append(
            JobSpec(
                kind=JobKind.MIL_TRAINING,
                work=MILWork(
                    config_sha256=config_sha256,
                    inputs=bound_inputs,
                    store_roots=tuple(str(Path(r).resolve()) for r in args.store_root),
                    output_root=str(Path(args.output).resolve()),
                ),
                compute=compute,
                resources=ResourceRequest(
                    disk_bytes=args.disk_estimate or 256 * 2**20, wall_time_s=args.wall_time
                ),
                requires=tuple(sorted(set(requires))),
                operational=Operational(
                    locator=str(config),
                    retry=retry,
                    priority=args.priority,
                    submitted_by=args.submitted_by,
                    note=args.note,
                ),
                **common,
            )
        )
    else:
        raise JobSpecError("give --slides (extraction) or --mil (training)")
    resolve_definitions_root(args.root)
    request: dict[str, object] = {"kind": "submit", "jobs": [j.document() for j in jobs]}
    if batch_doc is not None:
        request["batch"] = batch_doc
    return _deliver_and_apply(args.run, request) | {"job_ids": [j.job_id for j in jobs]}


def _deliver_and_apply(run: Path, request: dict[str, object]) -> dict[str, object]:
    """Ledger writes go through the inbox; applied now if no supervisor owns the ledger."""
    from domain.errors import LedgerBusyError
    from infrastructure.ledger import JobLedger
    from infrastructure.supervisor import deliver, ingest_inbox

    Path(run).mkdir(parents=True, exist_ok=True)
    path = deliver(run, request)
    try:
        ledger = JobLedger.open_owner(run)
    except LedgerBusyError:
        return {
            "delivered": path.name,
            "applied": False,
            "note": "a supervisor owns the ledger and applies the request",
        }
    try:
        applied = ingest_inbox(ledger, run)
    finally:
        ledger.close()
    mine = [r for r in applied if r.get("request") == path.name]
    return {"delivered": path.name, "applied": True, "results": mine}


def _orchestrate_slots(args: argparse.Namespace) -> tuple[Any, Path | None, str | None]:
    """Slots and device-lock namespace for `run` / `reconcile`.

    Operator-managed (no `$PATHOLOGY_AI_INSTANCE_ROOT`): SPEC-009 behaviour, unchanged.
    Independent instance (SPEC-010 Unit 010-004, F-10-1): only explicitly granted GPUs
    (`CUDA_VISIBLE_DEVICES` and the instance grant file; zero without either), `--gpus` is
    `none`, `all` (= the grant) or a count, and locks live in the instance's private namespace.
    """
    import os

    from domain.errors import InstancePreflightError
    from infrastructure.gpu_grant import (
        GRANT_FILE,
        effective_grant,
        ensure_lock_namespace,
        select_gpus,
    )
    from infrastructure.gpu_inventory import build_slots, query_gpus, restrict_to_visible
    from infrastructure.instance import instance_root, preflight

    root = instance_root()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if root is None:
        devices = restrict_to_visible(query_gpus(), visible)
        slots = build_slots(devices, gpus=args.gpus, cpu_slots=args.cpu_slots, mps=args.mps)
        return slots, args.device_lock_dir, args.device_lock_mode
    if args.device_lock_mode == "shared" or os.environ.get("PATHOLOGY_AI_DEVICE_LOCK_MODE") not in (
        None,
        "private",
    ):
        raise InstancePreflightError(
            "an independent instance uses the private lock mode; the shared mode belongs to "
            "operator-managed hosts (SPEC-009)"
        )
    locks = ensure_lock_namespace(root)
    if args.device_lock_dir is not None and Path(args.device_lock_dir).resolve() != locks:
        raise InstancePreflightError(
            f"--device-lock-dir must be the instance's private namespace {locks} (or omitted)"
        )
    preflight(
        artifact_root=Path(args.run), read_roots={}, ephemeral_ack=False, estimate_bytes=None,
        instance=root,
    ).require()  # fmt: skip
    grant = effective_grant(query_gpus(), visible, root / GRANT_FILE)
    chosen = select_gpus(grant, args.gpus)
    slots = build_slots(chosen, gpus="all", cpu_slots=args.cpu_slots, mps=args.mps)
    return slots, locks, "private"


def _orchestrate_run(args: argparse.Namespace) -> dict[str, object]:

    from bootstrap import build_supervisor
    from domain.orchestration import StorageReserve
    from infrastructure.orchestration_status import report
    from infrastructure.supervisor import ingest_inbox

    slots, lock_dir, lock_mode = _orchestrate_slots(args)
    if not slots:
        raise ExecutionUnsupportedError("no execution slots: give --gpus, --cpu-slots or --mps")
    supervisor = build_supervisor(
        args.run,
        slots=slots,
        root=args.root,
        reserve=StorageReserve(args.reserve, args.reserve_fraction),
        threads=args.threads,
        lease_s=args.lease,
        poll_s=args.poll,
        cancel_grace_s=args.grace,
        device_lock_directory=lock_dir,
        device_lock_mode=lock_mode,
    )
    try:
        if args.command == "reconcile":
            ingest_inbox(supervisor.ledger, args.run)
            supervisor.reconcile()
        else:
            supervisor.run(until_idle=not args.follow, max_seconds=args.max_seconds)
        return report(supervisor.ledger)
    finally:
        supervisor.ledger.close()


def _orchestrate_read(args: argparse.Namespace) -> object:
    from infrastructure.ledger import open_reader
    from infrastructure.orchestration_status import inspect, report, report_markdown, status

    reader = open_reader(args.run)
    try:
        if args.command == "status":
            return status(reader)
        if args.command == "inspect":
            return inspect(reader, args.job)
        r = report(reader)
        if args.out is not None:
            Path(args.out).write_text(report_markdown(r), encoding="utf-8")
        return r
    finally:
        reader.close()


def orchestrate_main(argv: Sequence[str] | None = None) -> int:
    """`pathology-ai-orchestrate`: multi-worker orchestration on one host (SPEC-009 Unit 004).

    ENGINEERING VALIDATION ONLY on CPU/MPS (Q-O8). CUDA jobs need a hardware-validation
    authorization from the committed registry; production scientific CUDA is not authorized.
    """
    parser = argparse.ArgumentParser(
        prog="pathology-ai-orchestrate",
        description="Single-host multi-worker orchestration of extraction and MIL jobs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def run_arg(p: argparse.ArgumentParser) -> None:
        p.add_argument("--run", type=Path, required=True, help="the run root (ledger)")

    s = sub.add_parser("submit", help="submit extraction jobs (slide list) or a MIL job")
    run_arg(s)
    s.add_argument("--root", type=Path, default=None, help="directory with pipelines/")
    s.add_argument(
        "--slides", type=Path, default=None, help="CSV: image_id,source,sha256[,scene,max_patches]"
    )
    s.add_argument("--pipeline", default=None, help="ID@VERSION (identity version 2)")
    s.add_argument("--override", type=_override, action="append", default=[])
    s.add_argument("--backend", default=None)
    s.add_argument("--mil", type=Path, default=None, help="mil-experiment-config/2 file")
    s.add_argument("--store-root", type=Path, action="append", default=[])
    s.add_argument("--requires", action="append", default=[], metavar="JOB")
    s.add_argument("--requires-batch", action="append", default=[], metavar="DIGEST")
    s.add_argument("--output", type=Path, default=None)
    s.add_argument("--device", choices=("cpu", "mps", "cuda"), required=True)
    s.add_argument("--accelerator-model", default=None)
    s.add_argument("--authorization", default=None)
    s.add_argument("--disk-estimate", type=_bytes, default=None)
    s.add_argument("--embedding-dim", type=int, default=None)
    s.add_argument("--max-patches", type=int, default=None)
    s.add_argument("--max-retries", type=int, default=2)
    s.add_argument("--wall-time", type=float, default=None, help="seconds per attempt (O-C2)")
    s.add_argument("--priority", type=int, default=0)
    s.add_argument("--generation", type=int, default=0)
    s.add_argument("--submitted-by", default=None)
    s.add_argument("--note", default=None)

    for name in ("run", "reconcile"):
        r = sub.add_parser(
            name,
            help="supervise until idle"
            if name == "run"
            else "reconcile attempts and artifacts; dispatch nothing",
        )
        run_arg(r)
        r.add_argument("--root", type=Path, default=None)
        r.add_argument(
            "--gpus",
            default="all",
            help="all, none, or GPU UUIDs (comma-separated); with $PATHOLOGY_AI_INSTANCE_ROOT: "
            "none, all (= the instance's explicit grant) or a count",
        )
        r.add_argument("--cpu-slots", type=int, default=0)
        r.add_argument("--mps", action="store_true")
        r.add_argument("--reserve", type=_bytes, default=10 * 2**30)
        r.add_argument("--reserve-fraction", type=float, default=0.05)
        r.add_argument("--threads", type=int, default=1)
        r.add_argument("--lease", type=float, default=300.0)
        r.add_argument("--poll", type=float, default=0.5)
        r.add_argument("--grace", type=float, default=30.0)
        r.add_argument("--follow", action="store_true", help="keep supervising when idle")
        r.add_argument("--max-seconds", type=float, default=None)
        r.add_argument("--device-lock-dir", type=Path, default=None)
        r.add_argument(
            "--device-lock-mode",
            choices=("private", "shared"),
            default=None,
            help="private (one OS user) or shared (multi-user server; the namespace must be "
            "provisioned); default $PATHOLOGY_AI_DEVICE_LOCK_MODE or private",
        )

    st = sub.add_parser("status", help="jobs, slots, progress")
    run_arg(st)
    ins = sub.add_parser("inspect", help="one job: spec, attempts, events")
    run_arg(ins)
    ins.add_argument("job")
    rep = sub.add_parser("report", help="run summary (JSON; Markdown with --out)")
    run_arg(rep)
    rep.add_argument("--out", type=Path, default=None)
    can = sub.add_parser("cancel", help="cancel a job, or every queued job")
    run_arg(can)
    can.add_argument("job", nargs="?")
    can.add_argument("--all-queued", action="store_true")
    rel = sub.add_parser("release", help="operator decision: queue a BLOCKED job again")
    run_arg(rel)
    rel.add_argument("job")
    rel.add_argument("--note", default=None)
    unq = sub.add_parser("unquarantine", help="operator decision: return a slot to service")
    run_arg(unq)
    unq.add_argument("slot")
    unq.add_argument("--note", default=None)

    args = parser.parse_args(argv)
    try:
        result: object
        if args.command == "submit":
            result = _orchestrate_submit(args)
        elif args.command in ("run", "reconcile"):
            result = _orchestrate_run(args)
        elif args.command in ("status", "inspect", "report"):
            result = _orchestrate_read(args)
        elif args.command == "cancel":
            if args.all_queued == (args.job is not None):
                parser.exit(2, "pathology-ai-orchestrate: give a job or --all-queued\n")
            targets = [args.job] if args.job else _queued(args.run)
            result = [
                _deliver_and_apply(args.run, {"kind": "cancel", "job_id": j}) for j in targets
            ]
        elif args.command == "release":
            result = _deliver_and_apply(
                args.run, {"kind": "release", "job_id": args.job, "note": args.note}
            )
        else:
            result = _deliver_and_apply(
                args.run, {"kind": "unquarantine", "slot": args.slot, "note": args.note}
            )
    except DefinitionsRootError as exc:
        parser.exit(2, f"pathology-ai-orchestrate: error: {exc}\n")
    except DomainError as exc:
        parser.exit(3, f"pathology-ai-orchestrate: {exc.code}: {exc}\n")
    json.dump(result, sys.stdout, indent=2, sort_keys=True, default=str)
    sys.stdout.write("\n")
    return 0


def _queued(run: Path) -> list[str]:
    from domain.orchestration import JobState
    from infrastructure.ledger import open_reader

    reader = open_reader(run)
    try:
        return [
            j.job_id for j in reader.jobs((JobState.QUEUED, JobState.WAITING, JobState.RETRY_WAIT))
        ]
    finally:
        reader.close()


def orchestrate_worker_main(argv: Sequence[str] | None = None) -> int:
    """Internal: the worker process (`worker <attempt directory>`), executed by a supervisor."""
    from bootstrap import build_worker_runtime
    from infrastructure.worker import run_worker

    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2 or args[0] != "worker":
        print("usage: worker ATTEMPT_DIR (started by pathology-ai-orchestrate)", file=sys.stderr)
        return 2
    return run_worker(Path(args[1]), build_worker_runtime(None))


if __name__ == "__main__":
    raise SystemExit(main())
