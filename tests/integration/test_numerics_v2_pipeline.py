"""SPEC-009 Unit 003: strict-fp32@1 extraction end to end (E1–E4, Q-N1, Q-N6, Q-N7).

The torch fixture encoder (a small convolutional network with random weights) stands in for UNI.
Extraction runs on CPU, and on MPS if available, with the real runtime observer and the real
numerical context. CUDA paths are exercised only up to their refusals.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch", reason="optional extra pathology-ai[embedding]")

from bootstrap import Platform, build_platform  # noqa: E402
from domain.embedding import StoreState  # noqa: E402
from domain.errors import (  # noqa: E402
    CrossDeviceContinuationError,
    DeviceUnavailableError,
    ExecutionProfileUnqualifiedError,
    LegacyExecutionRefusedError,
    NumericalContextRestoreError,
    NumericalPolicyError,
    NumericalPolicyViolationError,
    ProcessContaminatedError,
)
from domain.execution import (  # noqa: E402
    ENGINEERING_HARDWARE_VALIDATION,
    HardwareValidationAuthorization,
    NumericsStatus,
    ProfileSource,
    ProvenanceOutcome,
)
from domain.foundation import DeviceKind  # noqa: E402
from infrastructure.embedding_store import NumpyEmbeddingStoreProvider  # noqa: E402
from infrastructure.runtime import FixedClock  # noqa: E402
from plugins.embedding.operations import HARDWARE_VALIDATION_EXTRA  # noqa: E402
from plugins.models import numerics as N  # noqa: E402
from plugins.models.fixture import write_fixture_checkpoint  # noqa: E402
from plugins.models.torch_runtime import TorchEncoder  # noqa: E402
from ports import EMBEDDING_STORE_EXTRA, EmbeddingBagPayloadV2  # noqa: E402
from tests.conftest import REPO_ROOT  # noqa: E402
from tests.embedding_support import (  # noqa: E402
    EMBED_PIPELINE,
    embedding_operation,
    run_embedding,
    stride,
    tissue_slide,
    with_embed_config,
)
from tests.execution_support import FakeObserver  # noqa: E402

MPS = torch.backends.mps.is_available()
DEVICES = ["cpu"] + (["mps"] if MPS else [])
SMALL = stride(256)  # 16 patches, 2 chunks of 8


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    path = tmp_path_factory.mktemp("fx") / "fixture.pt"
    return path, write_fixture_checkpoint(path)


@pytest.fixture(autouse=True)
def _clean_process(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(N, "_contaminated", None)
    before = N._read(N._settings(DeviceKind.CPU))
    yield
    assert N._read(N._settings(DeviceKind.CPU)) == before and N._active is None


def _platform(ckpt: tuple[Path, str], observer: Any = None) -> Platform:
    p = build_platform(REPO_ROOT, clock=FixedClock(), checkpoints={"torch-fixture": ckpt[0]})
    if observer is not None:
        embedding_operation(p)._observer = observer
    return p


def _run(
    p: Platform,
    ckpt: tuple[Path, str],
    out: Path,
    image: Any = None,
    authorization: Any = None,
    **extra: Any,
) -> Any:
    cfg = {
        "encoder": "torch-fixture",
        "checkpoint_sha256": ckpt[1],
        "input_px": 256,
        "embedding_dim": 32,
        "batch_size": 8,
        "identity_version": 2,
        "numerics": "strict-fp32@1",
        **extra,
    }
    pipeline = with_embed_config(p.pipelines.get(EMBED_PIPELINE), **cfg)
    if authorization is None:
        return run_embedding(p, image or tissue_slide(), out, SMALL, pipeline)
    from application.embedding_service import WSI_EMBEDDING_TASK
    from application.runner import ExecutionRequest
    from tests.embedding_support import ensure_reader

    image = image or tissue_slide()
    ensure_reader(p, image)
    return p.runner.run(
        ExecutionRequest(
            pipeline=pipeline,
            image=image.describe().asset,
            task=WSI_EMBEDDING_TASK,
            models={},
            preprocessing=None,
            research_use_acknowledged=True,
            source=image,
            config_overrides=SMALL,
            extras={
                EMBEDDING_STORE_EXTRA: NumpyEmbeddingStoreProvider(out),
                HARDWARE_VALIDATION_EXTRA: authorization,
            },
        )
    )


def _payload(outcome: Any) -> EmbeddingBagPayloadV2:
    payload = outcome.outputs["embeddings"].payload
    assert isinstance(payload, EmbeddingBagPayloadV2)
    return payload


# --------------------------------------------------------------------------- E3 / E1


@pytest.mark.parametrize("device", DEVICES)
def test_strict_extraction_binds_an_enforced_runtime_profile(
    ckpt: tuple[Path, str], tmp_path: Path, device: str
) -> None:
    m = _payload(_run(_platform(ckpt), ckpt, tmp_path, device=device)).manifest
    p = m.execution_profile
    assert p.schema_version.endswith("execution-profile/2") and p.source is ProfileSource.RUNTIME
    assert p.numerics.status is NumericsStatus.ENFORCED and p.numerics.policy == "strict-fp32@1"
    assert dict(p.numerics.settings)["sdpa_math"] == "true"
    assert m.status is StoreState.FINALIZED
    assert any("numerics-enforced" in n and "until G9-NUMERICS" in n for n in m.limitations)
    records = NumpyEmbeddingStoreProvider(tmp_path).provenance(m.store.store_id)
    assert [r.outcome for r in records] == [ProvenanceOutcome.STARTED, ProvenanceOutcome.CREATED]


def test_observed_and_enforced_runs_never_share_an_identity(
    ckpt: tuple[Path, str], tmp_path: Path
) -> None:
    enforced = _payload(_run(_platform(ckpt), ckpt, tmp_path / "e")).manifest
    observed = _payload(_run(_platform(ckpt), ckpt, tmp_path / "o", numerics="observed")).manifest
    assert observed.execution_profile.schema_version.endswith("execution-profile/1")
    assert enforced.store.store_id != observed.store.store_id
    again = _payload(_run(_platform(ckpt), ckpt, tmp_path / "e")).manifest  # reuse
    assert again.store.store_id == enforced.store.store_id


# --------------------------------------------------------------------------- E4 violation, resume


def test_a_violation_publishes_nothing_and_a_fresh_context_resumes(
    ckpt: tuple[Path, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean = _payload(_run(_platform(ckpt), ckpt, tmp_path / "clean")).manifest
    real = TorchEncoder.encode_batch
    calls = {"n": 0}

    def tampering(self: Any, batch: Any, context: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 2:  # a non-participating change during the second batch
            torch.backends.cudnn.conv.fp32_precision = "tf32"
        return real(self, batch, context)

    monkeypatch.setattr(TorchEncoder, "encode_batch", tampering)
    with pytest.raises(NumericalPolicyViolationError):
        _run(_platform(ckpt), ckpt, tmp_path / "run")
    assert N.contamination() is None  # before publication: failed, not contaminated
    monkeypatch.undo()
    store = NumpyEmbeddingStoreProvider(tmp_path / "run").open_existing(clean.store.store_id)
    ins = store.inspect()
    assert ins.state is StoreState.INTERRUPTED and ins.committed_indices == {0}  # chunk 1 refused
    records = NumpyEmbeddingStoreProvider(tmp_path / "run").provenance(clean.store.store_id)
    assert [(r.outcome, r.error_code) for r in records] == [
        (ProvenanceOutcome.STARTED, None),
        (ProvenanceOutcome.FAILED, "NUMERICAL_POLICY_VIOLATION"),
    ]
    resumed = _payload(_run(_platform(ckpt), ckpt, tmp_path / "run")).manifest
    assert (resumed.store.store_id, resumed.content_digest) == (
        clean.store.store_id,
        clean.content_digest,
    )


def test_a_non_torch_encoder_cannot_claim_strict_numerics(tmp_path: Path) -> None:
    p = build_platform(REPO_ROOT, clock=FixedClock())
    image = tissue_slide()
    pipeline = with_embed_config(
        p.pipelines.get(EMBED_PIPELINE), identity_version=2, numerics="strict-fp32@1"
    )
    with pytest.raises(NumericalPolicyError, match="torch encoder"):
        run_embedding(p, image, tmp_path, SMALL, pipeline)
    assert image.patch_reads == 0 and not any(tmp_path.iterdir())


def test_restore_failure_after_publication_contaminates_the_process(
    ckpt: tuple[Path, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_write = N._write
    calls = {"n": 0}

    def failing_restore(settings: Any, values: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("cannot restore")
        real_write(settings, values)

    monkeypatch.setattr(N, "_write", failing_restore)
    with pytest.raises(NumericalContextRestoreError):
        _run(_platform(ckpt), ckpt, tmp_path)
    (store_dir,) = [d for d in tmp_path.iterdir() if d.name.startswith("pai-emb-")]
    store = NumpyEmbeddingStoreProvider(tmp_path).open_existing(store_dir.name)
    assert store.inspect().state is StoreState.FINALIZED  # validated before release: intact
    records = NumpyEmbeddingStoreProvider(tmp_path).provenance(store_dir.name)
    assert [r.outcome for r in records] == [
        ProvenanceOutcome.STARTED,
        ProvenanceOutcome.CONTAMINATED,
    ]
    assert records[-1].error_code == "NUMERICAL_CONTEXT_RESTORE"
    with pytest.raises(ProcessContaminatedError):  # no further workload, not even v1
        run_embedding(
            build_platform(REPO_ROOT, clock=FixedClock()), tissue_slide(), tmp_path / "v1", SMALL
        )
    monkeypatch.setattr(N, "_write", real_write)
    real_write(N._settings(DeviceKind.CPU), _defaults())


def _defaults() -> dict[str, str]:
    from tests.unit.test_numerical_context import _baseline

    return _baseline()


# --------------------------------------------------------------------------- CUDA gates


def test_new_v1_cuda_extraction_is_refused(ckpt: tuple[Path, str], tmp_path: Path) -> None:
    image = tissue_slide()
    with pytest.raises(LegacyExecutionRefusedError, match="CUDA"):
        _run(
            _platform(ckpt),
            ckpt,
            tmp_path,
            image,
            identity_version=1,
            numerics="observed",
            device="cuda",
        )
    assert image.patch_reads == 0 and not any(tmp_path.iterdir())


def test_cuda_v2_needs_a_reviewed_authorization(ckpt: tuple[Path, str], tmp_path: Path) -> None:
    image = tissue_slide()
    with pytest.raises(ExecutionProfileUnqualifiedError, match="authorization"):
        _run(_platform(ckpt), ckpt, tmp_path, image, device="cuda:0")
    auth = HardwareValidationAuthorization(
        "hwval-test", ENGINEERING_HARDWARE_VALIDATION, ("cuda",), "reviewer", "2026-12-01", "test"
    )
    # Authorized engineering validation passes the gate and reaches the hardware preflight.
    with pytest.raises(DeviceUnavailableError):
        _run(_platform(ckpt), ckpt, tmp_path, image, authorization=auth, device="cuda:0")
    assert image.patch_reads == 0 and not any(tmp_path.iterdir())


# --------------------------------------------------------------------------- Q-N7 continuation


def test_cross_device_continuation_of_a_partial_store_is_refused(tmp_path: Path) -> None:
    p_a = build_platform(REPO_ROOT, clock=FixedClock())
    embedding_operation(p_a)._observer = FakeObserver(hostname="node-a")
    pipeline = with_embed_config(p_a.pipelines.get(EMBED_PIPELINE), identity_version=2)
    from domain.errors import CorruptImageError

    with pytest.raises(CorruptImageError):
        run_embedding(
            p_a,
            tissue_slide(fail_on_patch=20),
            tmp_path,
            stride(64) + (("embed", "batch_size", 8),),
            pipeline,
        )
    p_b = build_platform(REPO_ROOT, clock=FixedClock())
    embedding_operation(p_b)._observer = FakeObserver(hostname="node-b")
    with pytest.raises(CrossDeviceContinuationError, match="node-a"):
        run_embedding(
            p_b, tissue_slide(), tmp_path, stride(64) + (("embed", "batch_size", 8),), pipeline
        )
    # The same physical device may continue.
    run_embedding(
        p_a, tissue_slide(), tmp_path, stride(64) + (("embed", "batch_size", 8),), pipeline
    )


def test_continuation_without_provenance_is_unverifiable(tmp_path: Path) -> None:
    import shutil

    p = build_platform(REPO_ROOT, clock=FixedClock())
    embedding_operation(p)._observer = FakeObserver()
    pipeline = with_embed_config(p.pipelines.get(EMBED_PIPELINE), identity_version=2)
    from domain.errors import CorruptImageError

    over = stride(64) + (("embed", "batch_size", 8),)
    with pytest.raises(CorruptImageError):
        run_embedding(p, tissue_slide(fail_on_patch=20), tmp_path, over, pipeline)
    shutil.rmtree(tmp_path / ".provenance")
    with pytest.raises(CrossDeviceContinuationError, match="unknown"):
        run_embedding(p, tissue_slide(), tmp_path, over, pipeline)


# --------------------------------------------------------------------------- publication lifecycle


def test_a_violation_after_publication_keeps_the_store_and_contaminates_the_worker(
    ckpt: tuple[Path, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from infrastructure.embedding_store import NumpyEmbeddingStore

    real = NumpyEmbeddingStore.finalize

    def finalize_then_interfere(self: Any, manifest: Any) -> None:
        real(self, manifest)
        torch.backends.cudnn.conv.fp32_precision = "tf32"  # after the validated publication

    monkeypatch.setattr(NumpyEmbeddingStore, "finalize", finalize_then_interfere)
    with pytest.raises(NumericalPolicyViolationError):
        _run(_platform(ckpt), ckpt, tmp_path)
    monkeypatch.setattr(NumpyEmbeddingStore, "finalize", real)  # not undo(): see MIL test
    (store_dir,) = [d for d in tmp_path.iterdir() if d.name.startswith("pai-emb-")]
    reader = NumpyEmbeddingStoreProvider(tmp_path).open_existing(store_dir.name)
    assert reader.inspect().state is StoreState.FINALIZED  # validated before publication
    records = NumpyEmbeddingStoreProvider(tmp_path).provenance(store_dir.name)
    assert [(r.outcome, r.error_code) for r in records] == [
        (ProvenanceOutcome.STARTED, None),
        (ProvenanceOutcome.CONTAMINATED, "NUMERICAL_POLICY_VIOLATION"),
    ]
    with pytest.raises(ProcessContaminatedError):
        run_embedding(
            build_platform(REPO_ROOT, clock=FixedClock()), tissue_slide(), tmp_path / "v1", SMALL
        )


def test_a_violation_before_publication_never_contaminates(
    ckpt: tuple[Path, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = TorchEncoder.encode_batch

    def tampering(self: Any, batch: Any, context: Any) -> Any:
        torch.backends.cudnn.conv.fp32_precision = "tf32"
        return real(self, batch, context)

    monkeypatch.setattr(TorchEncoder, "encode_batch", tampering)
    with pytest.raises(NumericalPolicyViolationError):
        _run(_platform(ckpt), ckpt, tmp_path)
    assert N.contamination() is None
    (store_dir,) = [d for d in tmp_path.iterdir() if d.name.startswith("pai-emb-")]
    reader = NumpyEmbeddingStoreProvider(tmp_path).open_existing(store_dir.name)
    assert reader.inspect().state is not StoreState.FINALIZED  # nothing compliant published
