"""Helpers for the SPEC-009 Unit 004 orchestration tests (synthetic data and devices only).

- Synthetic slide *files* that a freshly executed worker process can open by path: a magic line
  plus JSON parameters; pixels are generated deterministically (no WSI, no download).
- A fixture v2 pipeline (`wsi-patch-embedding-fixture@2.0.0`): the torch fixture encoder with
  random weights stands in for a foundation model, under `strict-fp32@1`.
- Workers are launched through `tests.orchestration_worker`, the real worker entry point plus the
  synthetic backend, simulated GPU devices and once-only fault injection (`faults.json`).
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from domain.execution import STRICT_FP32
from domain.ids import ImageId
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
    Slot,
    StorageReserve,
    cuda_slot,
    host_slot,
)
from domain.provenance import ComponentVersion
from ports import ImageSource, SourceProbe
from tests.embedding_support import TrackingImage
from tests.preprocessing_support import ArrayReader, slide_rgb

REPO_ROOT = Path(__file__).resolve().parents[1]
MAGIC = b"PAI-SYNTHETIC-SLIDE/1\n"
FIXTURE_PIPELINE = "wsi-patch-embedding-fixture@2.0.0"
BACKEND = "synthetic-file"
FAST_RETRY = RetryPolicy(
    max_crash_retries=2,
    busy_backoff_initial_s=0.2,
    busy_backoff_max_s=0.5,
    busy_max_wait_s=30.0,
    retry_backoff_initial_s=0.1,
    retry_backoff_max_s=0.2,
)
NO_RESERVE = StorageReserve(absolute_bytes=0, fraction=0.0)
WORKER_COMMAND = (sys.executable, "-m", "tests.orchestration_worker", "worker")


# --------------------------------------------------------------------------- synthetic slides


def write_slide(path: Path, image_id: str, *, size: int = 1024, seed: int = 7) -> str:
    """A synthetic slide file; returns its SHA-256 (the input integrity binding)."""
    body = MAGIC + json.dumps({"image_id": image_id, "size": size, "seed": seed}).encode()
    path.write_bytes(body)
    return hashlib.sha256(body).hexdigest()


def slide_image(path: Path, image_id: str) -> TrackingImage:
    params = json.loads(path.read_bytes()[len(MAGIC) :])
    size = int(params["size"])
    rgb, acquired = slide_rgb(size, size, tissue=((0, 0, size, size - 64),), unacquired=())
    noise = np.random.default_rng(int(params["seed"])).integers(-12, 13, size=rgb.shape)
    rgb = np.clip(rgb.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return TrackingImage(image_id, rgb, acquired=acquired)


class SyntheticFileBackend(ArrayReader):
    """An image backend for synthetic slide files (probe by content, never by extension)."""

    @property
    def name(self) -> str:
        return BACKEND

    @property
    def backend_component(self) -> ComponentVersion:
        return ComponentVersion("backend", BACKEND, "1")

    def available(self) -> bool:
        return True

    def probe(self, path: Path) -> SourceProbe:
        with open(path, "rb") as f:
            head = f.read(len(MAGIC))
        if head == MAGIC:
            return SourceProbe(True, "test-array", "synthetic slide file")
        return SourceProbe(False, None, "not a synthetic slide file")

    def open(self, source: ImageSource, *, scene: Any, limits: Any, integrity: Any) -> Any:
        """Like the production readers, the asset's checksum is the fingerprinter's token."""
        import dataclasses

        image = slide_image(source.path, ImageId(source.image_id.value).value)
        if integrity is not None:
            d = image._description
            asset = dataclasses.replace(d.asset, source_checksum=integrity.token)
            image._description = dataclasses.replace(d, asset=asset)
        return image


def synthetic_backends() -> Any:
    """The production backends plus the synthetic slide-file backend."""
    from bootstrap import build_image_backends

    registry = build_image_backends()
    registry.register(SyntheticFileBackend())
    return registry


# --------------------------------------------------------------------------- definitions


def fixture_checkpoint(directory: Path) -> tuple[Path, str]:
    from plugins.models.fixture import write_fixture_checkpoint

    path = directory / "fixture.pt"
    if not path.exists():
        return path, write_fixture_checkpoint(path)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def definitions_root(directory: Path, checkpoint_sha256: str) -> Path:
    """`pipelines/` with the fixture v2 pipeline, `projects/` with an empty authorization
    registry (CUDA jobs therefore block until a test writes an entry)."""
    root = directory / "definitions"
    (root / "pipelines").mkdir(parents=True, exist_ok=True)
    (root / "projects" / "spec009").mkdir(parents=True, exist_ok=True)
    doc = yaml.safe_load((REPO_ROOT / "pipelines/wsi-patch-embedding.v1.yaml").read_text())
    doc["pipeline_id"], doc["version"] = "wsi-patch-embedding-fixture", "2.0.0"
    doc["description"] = "SYNTHETIC: torch fixture encoder under strict-fp32@1 (tests only)."
    for stage in doc["stages"]:
        if stage["id"] == "plan":
            stage["config"].update(level=0, target_spacing_um=0.0, stride_x=128, stride_y=128)
        if stage["id"] == "embed":
            stage["config"].update(
                encoder="torch-fixture",
                checkpoint_sha256=checkpoint_sha256,
                input_px=256,
                embedding_dim=32,
                batch_size=8,
                identity_version=2,
                numerics=STRICT_FP32,
            )
    (root / "pipelines" / "wsi-patch-embedding-fixture.v2.yaml").write_text(
        yaml.safe_dump(doc, sort_keys=False)
    )
    registry = root / "projects/spec009/hardware-validation-authorizations.yaml"
    if not registry.exists():
        registry.write_text(
            "schema: pathology-ai.hardware-validation-authorizations/1\nauthorizations: []\n"
        )
    return root


def pipeline_digest_for(root: Path) -> str:
    from bootstrap import build_platform
    from domain.ids import PipelineId, Version
    from domain.orchestration import pipeline_digest
    from domain.pipeline import PipelineRef

    pid, _, version = FIXTURE_PIPELINE.partition("@")
    platform = build_platform(root)
    return pipeline_digest(platform.pipelines.get(PipelineRef(PipelineId(pid), Version(version))))


def extraction_job(
    *,
    image_id: str,
    source: Path,
    sha256: str,
    output: Path,
    pipeline_digest: str,
    device: DeviceClass = DeviceClass.CPU,
    retry: RetryPolicy = FAST_RETRY,
    disk_bytes: int = 4 * 2**20,
    authorization: str | None = None,
    accelerator_model: str | None = None,
    generation: int = 0,
    priority: int = 0,
    wall_time_s: float | None = None,
    overrides: tuple[tuple[str, str, Any], ...] = (),
) -> JobSpec:
    return JobSpec(
        kind=JobKind.EXTRACTION,
        work=ExtractionWork(
            pipeline=FIXTURE_PIPELINE,
            pipeline_digest=pipeline_digest,
            overrides=overrides,
            image_id=image_id,
            source_sha256=sha256,
            scene=None,
            output_root=str(output),
            backend=BACKEND,
        ),
        compute=ComputeRequest(device, accelerator_model=accelerator_model),
        resources=ResourceRequest(disk_bytes=disk_bytes, wall_time_s=wall_time_s),
        authorization=authorization,
        requires=(),
        operational=Operational(locator=str(source), retry=retry, priority=priority),
        generation=generation,
    )


def mil_job(
    *,
    config: Path,
    store_roots: Sequence[Path],
    output: Path,
    requires: Sequence[str],
    device: DeviceClass = DeviceClass.CPU,
    retry: RetryPolicy = FAST_RETRY,
    inputs: tuple[tuple[str, str], ...] | None = None,
    authorization: str | None = None,
) -> JobSpec:
    """Inputs are bound from the files unless given (placeholders bind a dummy label table)."""
    from infrastructure.job_inputs import bind_mil_inputs

    if inputs is None:
        try:
            config_sha, inputs = bind_mil_inputs(config)
        except Exception:  # an unparsable placeholder configuration: bind its bytes only
            config_sha = hashlib.sha256(config.read_bytes()).hexdigest()
            inputs = (("labels", "0" * 64),)
    else:
        config_sha = hashlib.sha256(config.read_bytes()).hexdigest()
    return JobSpec(
        kind=JobKind.MIL_TRAINING,
        work=MILWork(
            config_sha256=config_sha,
            inputs=inputs,
            store_roots=tuple(str(r) for r in store_roots),
            output_root=str(output),
        ),
        compute=ComputeRequest(device),
        resources=ResourceRequest(disk_bytes=2**20),
        authorization=authorization,
        requires=tuple(sorted(requires)),
        operational=Operational(locator=str(config), retry=retry),
    )


def mil_config(
    directory: Path, stores: Mapping[str, str], *, device: str = "cpu", flip: bool = False
) -> Path:
    """A `mil-experiment-config/2` (strict-fp32@1) over `stores` with an external split (two
    training slides, the rest validation), training on `device`; `flip` swaps the labels."""
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "slide_id",
                "store_id",
                "label",
                "group_id",
                "cohort",
                "site",
                "status",
                "status_reason",
            ]
        )
        for i, (slide, store) in enumerate(sorted(stores.items())):
            label = ("negative", "positive")[(i + int(flip)) % 2]
            w.writerow([slide, store, label, slide, "synthetic", "site-1", "eligible", ""])
    with open(directory / "split.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slide_id", "partition"])
        for i, slide in enumerate(sorted(stores)):
            w.writerow([slide, "train" if i < 2 else "validation"])
    text = (REPO_ROOT / "projects/examples/spec009/mil-v2-cpu.yaml").read_text()
    text = text.replace(
        "  strategy: group-stratified@1\n  seed: 7\n"
        "  fractions: {train: 0.6, validation: 0.2, test: 0.2}\n",
        "  strategy: external@1\n  file: split.csv\n",
    ).replace("  device: cpu\n", f"  device: {device}\n")
    config = directory / "mil.yaml"
    config.write_text(text)
    return config


def write_faults(run: Path, faults: Mapping[str, Sequence[str]]) -> None:
    """`{image id or "mil" or "*": [fault, …]}`; each fault fires once, in order."""
    run.mkdir(parents=True, exist_ok=True)
    (run / "faults.json").write_text(json.dumps(faults))


def slide_csv(path: Path, rows: Sequence[Mapping[str, str]]) -> Path:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


# --------------------------------------------------------------------------- devices

HOST = "test-host"
GPU_UUIDS = (
    "GPU-00000000-0000-4000-8000-000000000001",
    "GPU-00000000-0000-4000-8000-000000000002",
    "GPU-00000000-0000-4000-8000-000000000003",
)


def cpu_slots(n: int, hostname: str | None = None) -> tuple[Slot, ...]:
    import socket

    host = hostname or socket.gethostname()
    return tuple(host_slot(DeviceClass.CPU, i, host) for i in range(n))


def gpu_slots(models: Sequence[str]) -> tuple[Slot, ...]:
    return tuple(cuda_slot(GPU_UUIDS[i], m) for i, m in enumerate(models))


def child_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env.update(extra or {})
    return env


# --------------------------------------------------------------------------- harness


class Harness:
    """One run root, one store root, the fixture definitions and the test worker launcher."""

    def __init__(self, tmp: Path, defs: tuple[Path, Path, str], name: str = "run") -> None:
        self.tmp = tmp
        self.ckpt, self.root, self.pipeline_digest = defs
        self.run = tmp / name
        self.stores = tmp / "stores"
        self.locks = tmp / "device-locks"
        self.env = {
            "PATHOLOGY_AI_CHECKPOINTS": f"torch-fixture={self.ckpt}",
            "PYTHONPATH": str(REPO_ROOT),
        }

    def supervisor(
        self,
        slots: tuple[Slot, ...] | None = None,
        *,
        reserve: StorageReserve = NO_RESERVE,
        grace: float = 5.0,
        lease: float = 300.0,
        threads: int = 1,
        pool_directory: Path | None = None,
        clock: Any = None,
    ) -> Any:
        from bootstrap import build_supervisor

        return build_supervisor(
            self.run,
            slots=slots if slots is not None else cpu_slots(1),
            root=self.root,
            launcher=WORKER_COMMAND,
            reserve=reserve,
            threads=threads,
            lease_s=lease,
            poll_s=0.1,
            cancel_grace_s=grace,
            device_lock_directory=self.locks,
            extra_env=self.env,
            image_backends=synthetic_backends,
            storage_pool_directory=pool_directory,
            clock=clock,
        )

    def attempt_dir(self, ledger: Any, job_id: str) -> Path:
        (attempt,) = ledger.attempts(job_id)[-1:]
        return Path(attempt.attempt_dir)

    def slide(self, image_id: str, seed: int = 7) -> tuple[Path, str]:
        path = self.tmp / f"{image_id}.slide"
        return path, write_slide(path, image_id, seed=seed)

    def job(self, image_id: str, seed: int = 7, **kw: Any) -> JobSpec:
        path, sha = self.slide(image_id, seed)
        kw.setdefault("output", self.stores)
        return extraction_job(
            image_id=image_id, source=path, sha256=sha, pipeline_digest=self.pipeline_digest, **kw
        )

    def faults(self, faults: Mapping[str, Sequence[str]]) -> None:
        write_faults(self.run, faults)

    def authorize(self, authorization_id: str | None) -> None:
        """Write (or empty, with None) the definitions root's authorization registry."""
        registry = self.root / "projects/spec009/hardware-validation-authorizations.yaml"
        entries = (
            []
            if authorization_id is None
            else [
                {
                    "id": authorization_id,
                    "purpose": "engineering-hardware-validation",
                    "device_kinds": ["cuda"],
                    "approved_by": "test reviewer",
                    "approved_on": "2026-12-03",
                    "reference": "SPEC-009 Unit 004 tests (synthetic devices)",
                }
            ]
        )
        registry.write_text(
            yaml.safe_dump(
                {
                    "schema": "pathology-ai.hardware-validation-authorizations/1",
                    "authorizations": entries,
                }
            )
        )


class SteppedClock:
    """A controllable clock (Unit 005-A, O-G3): real time plus an offset that only the test
    advances. Deadlines, grace periods and leases are crossed by `advance`, never by sleeping."""

    def __init__(self) -> None:
        self.offset = 0.0

    def __call__(self) -> float:
        import time

        return time.time() + self.offset

    def advance(self, seconds: float) -> None:
        self.offset += seconds


def wait_for(path: Path, timeout: float = 240.0) -> None:
    """Block until `path` exists (a worker barrier was reached), or fail."""
    import time

    deadline = time.time() + timeout
    while not path.exists():
        if time.time() > deadline:
            raise AssertionError(f"{path.name} never appeared")
        time.sleep(0.02)


def drive(supervisor: Any, until: Any, timeout: float = 240.0, interval: float = 0.1) -> None:
    """Step the supervisor until `until()` holds (or fail after `timeout` seconds)."""
    import time

    deadline = time.time() + timeout
    while not until():
        if time.time() > deadline:
            from infrastructure.orchestration_status import status

            raise AssertionError(json.dumps(status(supervisor.ledger), default=str)[:6000])
        supervisor.step()
        time.sleep(interval)


def store_state(root: Path, store_id: str) -> tuple[str, int]:
    """(state, committed chunks) of a store, read-only."""
    from infrastructure.embedding_store import NumpyEmbeddingStoreProvider

    store = NumpyEmbeddingStoreProvider(root).open_existing(store_id)
    try:
        ins = store.inspect()
        return ins.state.value, len(ins.committed)
    finally:
        store.close()
