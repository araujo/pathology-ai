"""Hardware-validation scenarios: `python -m tests.hardware_scenarios NAME JSON` (Unit 005-A).

Each scenario is one workload in one fresh interpreter, as a production worker (Q-O2): the parent
test (`tests/hardware_support.scenario`) sets `CUDA_VISIBLE_DEVICES` to the GPU UUID(s), and
`CUBLAS_WORKSPACE_CONFIG` and `NVIDIA_TF32_OVERRIDE=0` before CUDA starts. The last stdout line is
a JSON result; nothing else is printed there. Every scenario also runs on `cpu` (and `mps`), which
is how `tests/unit/test_hardware_scenarios_local.py` proves that the bodies execute.

On CUDA, v2 execution needs the reviewed authorization named by
`PATHOLOGY_AI_HW_VALIDATION_AUTHORIZATION` (resolved here against the committed registry).
Scenarios write only under the `out` directory the parent gives them: stores, checkpoints and
`.npy` arrays stay on the validation host; the result carries digests and measurements only.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _authorization(device: str) -> Any:
    if not device.startswith("cuda"):
        return None
    from infrastructure.authorizations import hardware_validation_authorization

    return hardware_validation_authorization(
        REPO_ROOT, os.environ["PATHOLOGY_AI_HW_VALIDATION_AUTHORIZATION"]
    )


def tiles(n: int, seed: int, px: int = 224) -> np.ndarray[Any, Any]:
    """Synthetic RGB uint8 tiles: random texture, flat regions and gradients, so that low-order
    mantissa bits matter (TF32 effects become visible) without any real image."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 256, (n, px, px, 3), dtype=np.uint8)
    q = px // 4
    x[:, :q, :q] = rng.integers(0, 256, (n, 1, 1, 3), dtype=np.uint8)  # flat patch
    ramp = np.linspace(0, 255, px, dtype=np.float32)
    x[:, -q:, :, 0] = ramp.astype(np.uint8)[None, None, :]  # gradient
    return x


def normalized(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    f = (x.astype(np.float32) / 255.0 - MEAN) / STD
    return np.ascontiguousarray(f.transpose(0, 3, 1, 2))


def _encoder(a: dict[str, Any], device: str) -> Any:
    from plugins.models.checkpoints import CheckpointLocator
    from plugins.models.fixture import TorchFixtureFactory

    if a["encoder"] == "uni":
        from plugins.models.uni import UniFactory

        return UniFactory(CheckpointLocator({"uni": Path(a["checkpoint"])})).create(
            {
                "profile": "uni-official@1",
                "model_spacing_um": 0.5,
                "model_spacing_tolerance": 0.1,
                "device": device,
                "batch_size": int(a.get("batch", 32)),
            }
        )
    factory = TorchFixtureFactory(CheckpointLocator({"torch-fixture": Path(a["checkpoint"])}))
    return factory.create({"checkpoint_sha256": a["sha"], "device": device})


def _batches(x: np.ndarray[Any, Any], size: int) -> Iterator[tuple[int, np.ndarray[Any, Any]]]:
    for start in range(0, len(x), size):
        yield start, x[start : start + size]


def _encode_all(enc: Any, x: np.ndarray[Any, Any], batch: int) -> np.ndarray[Any, Any]:
    from domain.embedding import Precision
    from ports import EncodeContext

    device = str(dict(enc.runtime_report().resources)["device"])
    rows = []
    for i, (start, b) in enumerate(_batches(x, batch)):
        ids = tuple(f"t{start + j}" for j in range(len(b)))
        rows.append(enc.encode_batch(b, EncodeContext(i, start, ids, Precision.FP32, device)))
    return np.concatenate(rows)


def _set_tf32(enabled: bool) -> None:
    import torch

    value = "tf32" if enabled else "ieee"
    backends: Any = torch.backends
    backends.cuda.matmul.fp32_precision = value
    backends.cudnn.conv.fp32_precision = value
    backends.cudnn.benchmark = enabled


# --------------------------------------------------------------------------- encoder level


def encode(a: dict[str, Any]) -> dict[str, Any]:
    """B01, B05, B08, B12: one encoder over synthetic tiles. `mode`: `strict` (inside the
    numerical context) or `default-tf32` (measurement only: TF32 and cudnn benchmark allowed; never
    an artifact)."""
    import torch

    from plugins.models.numerics import NumericalContext

    device = a["device"]
    enc = _encoder(a, device)
    spec = enc.input_spec
    x = normalized(tiles(int(a["tiles"]), int(a["seed"]), spec.width))
    batch = int(a.get("batch", 32))
    settings: dict[str, str] = {}
    start = time.perf_counter()
    if a.get("mode", "strict") == "strict":
        with NumericalContext(device) as ctx:
            att = ctx.attestation()
            enc.verify_numerics()
            out = _encode_all(enc, x, batch)
            ctx.check()
            settings = dict(att.numerics.settings)
            status = att.numerics.status.value
    else:
        if device.startswith("cuda"):
            _set_tf32(True)
        out = _encode_all(enc, x, batch)
        status = "measurement-only"
    seconds = time.perf_counter() - start
    np.save(Path(a["out"]), out)
    resources = dict(enc.runtime_report().resources)
    enc.close()
    peak_rss = _peak_rss_mib()
    return {
        "shape": list(out.shape),
        "dtype": str(out.dtype),
        "finite": bool(np.isfinite(out).all()),
        "sha256": hashlib.sha256(out.tobytes()).hexdigest(),
        "numerics_status": status,
        "settings": settings,
        "device_peak_bytes": int(resources.get("device_peak_bytes", 0) or 0),
        "seconds": seconds,
        "tiles_per_second": len(x) / seconds if seconds else None,
        "host_peak_rss_mib": peak_rss,
        "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "torch_cuda": torch.version.cuda,
    }


def _peak_rss_mib() -> float | None:
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1024 if sys.platform.startswith("linux") else peak / 2**20


# --------------------------------------------------------------------------- extraction


def extract(a: dict[str, Any]) -> dict[str, Any]:
    """B04 stores, B06, B11, V04: a strict v2 extraction of a synthetic slide (or the fixture
    WSI) into `out`. `kill_after_commit`: SIGKILL this process after that many chunk commits."""
    from bootstrap import build_platform
    from domain.ids import PipelineId, Version
    from domain.pipeline import PipelineRef
    from infrastructure.embedding_store import NumpyEmbeddingStoreProvider
    from infrastructure.runtime import FixedClock
    from plugins.embedding.operations import HARDWARE_VALIDATION_EXTRA
    from ports import EMBEDDING_STORE_EXTRA, EmbeddingBagPayloadV2
    from tests.embedding_support import (
        EMBED_PIPELINE,
        ensure_reader,
        stride,
        tissue_slide,
        with_embed_config,
    )

    device = a["device"]
    kill = a.get("kill_after_commit")
    if kill:
        _kill_after_commits(int(kill))
    out = Path(a["out"])
    if a["encoder"] == "uni":
        platform = build_platform(
            REPO_ROOT, clock=FixedClock(), checkpoints={"uni": a["checkpoint"]}
        )
        pipeline = platform.pipelines.get(
            PipelineRef(PipelineId("wsi-patch-embedding-uni"), Version("2.0.0"))
        )
        overrides: list[tuple[str, str, Any]] = [("embed", "device", device)]
        size = int(a.get("size", 4096))
    else:
        platform = build_platform(
            REPO_ROOT, clock=FixedClock(), checkpoints={"torch-fixture": Path(a["checkpoint"])}
        )
        pipeline = with_embed_config(
            platform.pipelines.get(EMBED_PIPELINE),
            encoder="torch-fixture",
            checkpoint_sha256=a["sha"],
            input_px=256,
            embedding_dim=32,
            batch_size=8,
            identity_version=2,
            numerics="strict-fp32@1",
            device=device,
        )
        overrides = list(stride(256))
        size = int(a.get("size", 1024))
    from application.embedding_service import WSI_EMBEDDING_TASK
    from application.runner import ExecutionRequest

    image = tissue_slide(str(a.get("image_id", "hw-slide")), size=size)
    ensure_reader(platform, image)
    start = time.perf_counter()
    outcome = platform.runner.run(
        ExecutionRequest(
            pipeline=pipeline,
            image=image.describe().asset,
            task=WSI_EMBEDDING_TASK,
            models={},
            preprocessing=None,
            research_use_acknowledged=True,
            source=image,
            config_overrides=tuple(overrides),
            extras={
                EMBEDDING_STORE_EXTRA: NumpyEmbeddingStoreProvider(out),
                HARDWARE_VALIDATION_EXTRA: _authorization(device),
            },
        )
    )
    seconds = time.perf_counter() - start
    payload = outcome.outputs["embeddings"].payload
    assert isinstance(payload, EmbeddingBagPayloadV2)
    m = payload.manifest
    store = NumpyEmbeddingStoreProvider(out).open_existing(m.store.store_id)
    try:
        rows = np.asarray(store.read_rows(0, min(m.row_count, 64)))
    finally:
        store.close()
    return {
        "store_id": m.store.store_id,
        "content_digest": m.content_digest,
        "rows": m.row_count,
        "dim": int(rows.shape[1]),
        "dtype": str(rows.dtype),
        "finite": bool(np.isfinite(rows).all()),
        "device_kind": m.device_kind,
        "profile_digest": m.execution_profile.digest,
        "numerics_status": m.execution_profile.numerics.status.value,
        "patches_resumed": payload.metrics.patches_resumed,
        "seconds": seconds,
        "patches_per_second": m.row_count / seconds if seconds else None,
        "host_peak_rss_mib": _peak_rss_mib(),
    }


def _kill_after_commits(n: int) -> None:
    import infrastructure.embedding_store as es

    real = es.NumpyEmbeddingStore.commit_chunk
    count = {"n": 0}

    def commit(self: Any, index: int) -> Any:
        c = real(self, index)
        count["n"] += 1
        if count["n"] == n:
            os.kill(os.getpid(), signal.SIGKILL)
        return c

    es.NumpyEmbeddingStore.commit_chunk = commit  # type: ignore[method-assign]


# --------------------------------------------------------------------------- MIL


def train(a: dict[str, Any]) -> dict[str, Any]:
    """B07, B08: a strict v2 MIL training on a synthetic cohort; weights and score digests."""
    from application.mil_dataset import MILDatasetService
    from application.mil_training import MILTrainingService
    from bootstrap import build_mil_architectures
    from domain.hashing import to_canonical
    from domain.ids import DatasetId, Version
    from domain.mil import EXACT_V2, Partition
    from infrastructure.embedding_store import NumpyEmbeddingStoreProvider
    from infrastructure.mil_artifacts import DirectoryCheckpointStore
    from infrastructure.mil_bags import NumpyBagSource
    from plugins.mil import ATTENTION_MIL
    from plugins.mil.batching import NumpyBatchBuilder
    from plugins.models import numerics as N
    from plugins.models.runtime_profile import RuntimeProfileObserver
    from tests.execution_support import make_profile, write_bag_v2
    from tests.mil_support import ATTENTION_HP, BINARY, Cohort, cohort, split_of, training_config

    device = a["device"]
    root = Path(a["out"])
    c = cohort(root / "v1", BINARY, groups_per_class=4, seed=int(a.get("seed", 1)))
    provider = NumpyEmbeddingStoreProvider(root / "v2")
    stores = {
        s.slide_id: write_bag_v2(provider, s.slide_id, s.rows, make_profile("cpu", ()))
        for s in c.slides
    }
    labels = Cohort(c.task, c.slides, stores, root / "v2").labels()
    d = MILDatasetService(NumpyBagSource([root / "v2"])).build(
        dataset_id=DatasetId("hw-strict-v2"),
        version=Version("1"),
        task=BINARY,
        policy=EXACT_V2,
        labels=labels,
        stores=stores,
    )
    s = split_of(d)
    svc = MILTrainingService(
        bags=NumpyBagSource([root / "v2"]),
        batches=NumpyBatchBuilder(),
        architectures=build_mil_architectures(),
        checkpoints=DirectoryCheckpointStore(root / "checkpoints"),
        observer=RuntimeProfileObserver(),
        numerics=N.NumericalContexts(),
    )
    auth = _authorization(device)
    exp = svc.experiment(
        name="hw-strict",
        dataset=d,
        split=s,
        architecture=ATTENTION_MIL,
        hyperparameters=ATTENTION_HP + (("dropout", 0.25),),
        training=training_config(epochs=int(a.get("epochs", 3)), device=device.split(":")[0]),
        identity_version=2,
        numerics="strict-fp32@1",
        authorization=auth,
    )
    start = time.perf_counter()
    out = svc.train(exp, d, s, placement=device, authorization=auth)
    seconds = time.perf_counter() - start
    ev = svc.evaluate(exp.identity, d, s, Partition.VALIDATION)
    scores = json.dumps(to_canonical(ev.predictions), sort_keys=True).encode()
    return {
        "experiment": exp.identity,
        "weights_sha256": out.checkpoint.weights_sha256,
        "scores_sha256": hashlib.sha256(scores).hexdigest(),
        "reused": out.reused,
        "seconds": seconds,
        "numerics_status": exp.execution_profile.numerics.status.value,
    }


def rng(a: dict[str, Any]) -> dict[str, Any]:
    """B09 (H5): R1–R4 on the device. Solo, interleaved and disturbed v2 models train to the same
    weights; the process CPU and device generators are restored; another visible GPU's generator
    is never touched."""
    import torch

    from bootstrap import build_mil_architectures
    from domain.mil import BagSelection
    from domain.mil_training import LossKind
    from plugins.mil import ATTENTION_MIL
    from plugins.models.numerics import NumericalContext
    from ports import MILBatch
    from tests.mil_support import ATTENTION_HP, BINARY, training_config

    device = a["device"]
    kind = device.split(":")[0]
    x = np.random.default_rng(0).standard_normal((4, 12, 16)).astype(np.float32)
    batch = MILBatch(
        tuple(f"s{i}" for i in range(4)),
        x,
        np.ones((4, 12), bool),
        tuple(BagSelection(f"s{i}", 12, tuple(range(12)), "all", 0, None) for i in range(4)),
        (0, 1, 0, 1),
        0,
    )

    def model() -> Any:
        f = build_mil_architectures().resolve(ATTENTION_MIL)
        spec = f.descriptor.spec(16, BINARY, ATTENTION_HP + (("dropout", 0.5),))
        return f.create(
            spec,
            loss=LossKind.BCE_WITH_LOGITS,
            seed=13,
            training=training_config(device=kind),
            device=device,
            isolated_rng=True,
        )

    def weights(m: Any) -> str:
        return hashlib.sha256(b"".join(t.data for t in m.state())).hexdigest()

    def states() -> tuple[Any, ...]:
        cpu = torch.get_rng_state().clone()
        dev = torch.cuda.get_rng_state(device).clone() if kind == "cuda" else None
        other = torch.cuda.get_rng_state(1).clone() if kind == "cuda" and _gpus() > 1 else None
        return cpu, dev, other

    def same(p: tuple[Any, ...], q: tuple[Any, ...]) -> bool:
        return all(
            (u is None and v is None) or torch.equal(u, v) for u, v in zip(p, q, strict=True)
        )

    with NumericalContext(device):
        solo = model()
        for _ in range(5):
            solo.train_batch(batch)
        first, second = model(), model()
        for _ in range(5):  # R1/R3: interleaved models, unrelated draws between steps
            first.train_batch(batch)
            torch.rand(3)
            if kind == "cuda":
                torch.rand(3, device=device)
            second.train_batch(batch)
        torch.manual_seed(1234)  # R2: the process generators are owned by the caller here
        if kind == "cuda":
            torch.cuda.manual_seed_all(5678)
        before = states()
        m = model()
        m.train_batch(batch)
        m.evaluate_batch(batch)
        m.predict(batch)
        after = states()
    return {
        "solo": weights(solo),
        "interleaved": weights(first),
        "disturbed": weights(second),
        "external_states_restored": same(before[:2], after[:2]),
        # R4: a model on cuda:0 never reseeds or advances another visible GPU's generator.
        "unrelated_device_untouched": before[2] is None or bool(torch.equal(before[2], after[2])),
        "other_device_present": before[2] is not None,
    }


def _gpus() -> int:
    import torch

    return int(torch.cuda.device_count()) if torch.cuda.is_available() else 0


# --------------------------------------------------------------------------- policy behaviour


def preflight(a: dict[str, Any]) -> dict[str, Any]:
    """B10 (H6) and the contaminated-worker refusal. Cases: `ok`, `missing`/`invalid` (the parent
    sets the environment), `changed` (verified, then changed between contexts),
    `nondeterministic` (an op without a deterministic kernel), `contaminated` (a failed restore,
    then any new context)."""
    import torch

    from domain.errors import DomainError
    from plugins.models import numerics as N

    device, case = a["device"], a["case"]

    def code(fn: Callable[[], Any]) -> str | None:
        try:
            fn()
        except DomainError as exc:
            return exc.code
        return None

    def enter() -> None:
        with N.NumericalContext(device):
            pass

    if case in ("ok", "missing", "invalid"):
        return {"error": code(enter)}
    if case == "changed":
        first = code(enter)
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
        return {"first": first, "error": code(enter)}
    if case == "nondeterministic":

        def run() -> None:
            with N.NumericalContext(device), N.deterministic_operations():
                t = torch.randn(1, 1, 8, 8, device=device, requires_grad=True)
                loss: Any = torch.nn.functional.adaptive_avg_pool2d(t, 3).sum()
                loss.backward()

        return {"error": code(run)}
    if case == "contaminated":
        real = N._write
        calls = {"n": 0}

        def failing(settings: Any, values: Any) -> None:
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("injected: cannot restore")
            real(settings, values)

        N._write = failing
        first = code(enter)
        N._write = real
        return {"first": first, "error": code(enter), "contamination": N.contamination()}
    raise ValueError(case)


def profile(a: dict[str, Any]) -> dict[str, Any]:
    """B02–B04, V02: the observed profile, and the enforced settings read back in a context."""
    import torch

    from domain.errors import DomainError, NumericalPolicyViolationError
    from domain.execution import require_qualified
    from plugins.models.numerics import NumericalContext
    from plugins.models.runtime_profile import RuntimeProfileObserver

    device = a["device"]
    p, where = RuntimeProfileObserver().observe(device, ("torch",))
    try:
        require_qualified(p)
        refused = None
    except DomainError as exc:
        refused = exc.code
    with NumericalContext(device) as ctx:
        enforced = dict(ctx.attestation().numerics.settings)
        status = ctx.attestation().numerics.status.value
        sticky = None
        if a.get("conflict"):  # an external setter changes a controlled setting
            torch.backends.cudnn.benchmark = True
            for _ in range(2):
                try:
                    ctx.check()
                except NumericalPolicyViolationError as exc:
                    sticky = exc.code
            torch.backends.cudnn.benchmark = False
    return {
        "complete": p.complete,
        "missing": list(p.missing),
        "digest": p.digest,
        "model": p.accelerator_model,
        "fields": {
            k: getattr(p, k, None)
            for k in ("compute_capability", "cuda_runtime", "cudnn", "cublas", "nvidia_driver")
        },
        "uuid": where.physical_uuid,
        "observed_refused": refused,
        "enforced_status": status,
        "enforced": enforced,
        "sticky_violation": sticky,
    }


def tf32(a: dict[str, Any]) -> dict[str, Any]:
    """V03: matmul and convolution probes against an FP64 reference, strict vs TF32 allowed."""
    import torch

    from plugins.models.numerics import NumericalContext

    device = a["device"]
    g = np.random.default_rng(3)
    a64 = g.standard_normal((256, 256)) * (1 + 2.0**-12 * g.standard_normal((256, 256)))
    b64 = g.standard_normal((256, 256))
    img = g.standard_normal((4, 8, 32, 32))
    ker = g.standard_normal((8, 8, 3, 3))
    ref_mm = a64 @ b64
    ref_conv = torch.nn.functional.conv2d(
        torch.from_numpy(img), torch.from_numpy(ker), padding=1
    ).numpy()

    def rel(x: Any, r: Any) -> float:
        return float(np.linalg.norm(x - r) / np.linalg.norm(r))

    def errors() -> tuple[float, float]:
        ta = torch.tensor(a64, dtype=torch.float32, device=device)
        tb = torch.tensor(b64, dtype=torch.float32, device=device)
        mm = (ta @ tb).double().cpu().numpy()
        conv = (
            torch.nn.functional.conv2d(
                torch.tensor(img, dtype=torch.float32, device=device),
                torch.tensor(ker, dtype=torch.float32, device=device),
                padding=1,
            )
            .double()
            .cpu()
            .numpy()
        )
        return rel(mm, ref_mm), rel(conv, ref_conv)

    with NumericalContext(device) as ctx:
        strict = errors()
        settings = dict(ctx.attestation().numerics.settings)
    allowed: tuple[float, float] | None = None
    if device.startswith("cuda"):
        _set_tf32(True)
        allowed = errors()
        _set_tf32(False)
    return {
        "strict_matmul_rel": strict[0],
        "strict_conv_rel": strict[1],
        "tf32_matmul_rel": None if allowed is None else allowed[0],
        "tf32_conv_rel": None if allowed is None else allowed[1],
        "settings": settings,
        "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "capability": (
            ".".join(map(str, torch.cuda.get_device_capability(0)))
            if device.startswith("cuda")
            else None
        ),
    }


def assignment(a: dict[str, Any]) -> dict[str, Any]:
    """V01: the worker-side slot verification against what this process can see."""
    from domain.errors import DomainError
    from domain.orchestration import cuda_slot
    from plugins.models.device_assignment import verify_slot

    try:
        placement = verify_slot(cuda_slot(a["uuid"], a["model"]))
    except DomainError as exc:
        return {"error": exc.code, "detail": str(exc)[:300]}
    return {"error": None, "physical_device": placement["physical_device"]}


def v1_cuda(a: dict[str, Any]) -> dict[str, Any]:
    """B01 / Q-N6: new v1 CUDA extraction stays refused before any work (as on any host)."""
    from bootstrap import build_platform
    from domain.errors import DomainError
    from infrastructure.runtime import FixedClock
    from tests.embedding_support import EMBED_PIPELINE, run_embedding, stride, tissue_slide
    from tests.embedding_support import with_embed_config as config

    platform = build_platform(
        REPO_ROOT, clock=FixedClock(), checkpoints={"torch-fixture": Path(a["checkpoint"])}
    )
    pipeline = config(
        platform.pipelines.get(EMBED_PIPELINE),
        encoder="torch-fixture",
        checkpoint_sha256=a["sha"],
        input_px=256,
        embedding_dim=32,
        batch_size=8,
        identity_version=1,
        numerics="observed",
        device=a["device"],
    )
    image = tissue_slide()
    out = Path(a["out"])
    try:
        run_embedding(platform, image, out, stride(256), pipeline)
    except DomainError as exc:
        written = sorted(p.name for p in out.glob("*")) if out.exists() else []
        return {"error": exc.code, "patch_reads": image.patch_reads, "written": written}
    return {"error": None}


SCENARIOS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "encode": encode,
    "extract": extract,
    "train": train,
    "rng": rng,
    "preflight": preflight,
    "profile": profile,
    "tf32": tf32,
    "assignment": assignment,
    "v1-cuda": v1_cuda,
}


def main(argv: list[str]) -> int:
    result = SCENARIOS[argv[0]](json.loads(argv[1]))
    print(json.dumps(result, sort_keys=True, default=str), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
