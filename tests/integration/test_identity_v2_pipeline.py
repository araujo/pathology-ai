"""SPEC-009 Unit 002: the v2 embedding path end to end (synthetic slides).

v2 is selected only through an in-memory pipeline definition. No shipped pipeline declares
`identity_version`, so production pipelines stay on v1 (review decision Q-A3).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from bootstrap import Platform, build_platform
from domain.embedding import EMBEDDING_STORE_SCHEMA, EMBEDDING_STORE_SCHEMA_V2
from domain.errors import (
    CorruptImageError,
    ExecutionProfileIncompleteError,
    ExecutionProfileUnqualifiedError,
)
from domain.execution import UNKNOWN, ProfileSource, ProvenanceOutcome
from infrastructure.embedding_store import HEADER, MANIFEST, NumpyEmbeddingStoreProvider
from infrastructure.mil_bags import NumpyBagSource
from infrastructure.runtime import FixedClock
from ports import EmbeddingBagPayload, EmbeddingBagPayloadV2
from tests.conftest import REPO_ROOT
from tests.embedding_support import (
    EMBED_PIPELINE,
    embedding_operation,
    run_embedding,
    stride,
    tissue_slide,
    with_embed_config,
)
from tests.execution_support import FakeObserver
from tests.identity_goldens import GOLDENS_V2
from tests.storage_goldens import GOLDENS

OVERRIDES = stride(64) + (("embed", "batch_size", 8),)
V1_GOLDEN = json.loads(GOLDENS.read_text())["pipeline_store"]
V2_GOLDEN = json.loads(GOLDENS_V2.read_text())["pipeline_v2"]


def _platform(observer: Any = None) -> Platform:
    platform = build_platform(REPO_ROOT, clock=FixedClock())
    if observer is not None:
        embedding_operation(platform)._observer = observer
    return platform


def _run(platform: Platform, out: Path, image: Any = None, **config: Any) -> Any:
    pipeline = with_embed_config(
        platform.pipelines.get(EMBED_PIPELINE), **{"identity_version": 2, **config}
    )
    return run_embedding(platform, image or tissue_slide(), out, OVERRIDES, pipeline)


def _payload(outcome: Any) -> EmbeddingBagPayloadV2:
    payload = outcome.outputs["embeddings"].payload
    assert isinstance(payload, EmbeddingBagPayloadV2)
    return payload


def test_v2_run_writes_a_v2_store_with_unchanged_embeddings(tmp_path: Path) -> None:
    observer = FakeObserver()
    p = _payload(_run(_platform(observer), tmp_path))
    m = p.manifest
    assert m.store.schema_version == EMBEDDING_STORE_SCHEMA_V2
    assert (m.store.store_id, m.content_digest) == (
        V2_GOLDEN["store_id"],
        V2_GOLDEN["content_digest"],
    )
    assert m.content_digest == V1_GOLDEN["content_digest"]  # same bytes, new identity
    assert m.store.store_id != V1_GOLDEN["store_id"]
    assert observer.calls == [("cpu", ())]  # the reference encoder executes numpy only
    assert any("engineering validation only" in n for n in m.limitations)
    assert any("synthetic execution profile" in n for n in m.limitations)
    (record,) = NumpyEmbeddingStoreProvider(tmp_path).provenance(m.store.store_id)
    assert record.outcome is ProvenanceOutcome.CREATED and record.artifact_digest == m.run_identity
    assert record.profile_ref == m.execution_profile.ref
    assert dict(p.metrics.encoder_resources)["placement.hostname"] == "synthetic-host"


def test_default_is_unchanged_v1(tmp_path: Path) -> None:
    out = run_embedding(_platform(FakeObserver()), tissue_slide(), tmp_path, OVERRIDES)
    payload = out.outputs["embeddings"].payload
    assert isinstance(payload, EmbeddingBagPayload)
    assert payload.manifest.store.schema_version == EMBEDDING_STORE_SCHEMA
    assert payload.manifest.store.store_id == V1_GOLDEN["store_id"]
    assert not (tmp_path / ".provenance").exists()


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "cuda:1"])
def test_cuda_v2_is_refused_before_the_encoder_or_any_patch(
    tmp_path: Path, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    observer = FakeObserver()
    platform = _platform(observer)
    created: list[str] = []
    op = embedding_operation(platform)
    for name, factory in list(op._encoders.items()):
        real = factory.create

        def tracked(cfg: Any, _real: Any = real, _name: str = name) -> Any:
            created.append(_name)
            return _real(cfg)

        monkeypatch.setattr(factory, "create", tracked)
    image = tissue_slide()
    with pytest.raises(ExecutionProfileUnqualifiedError, match="Unit 003"):
        _run(platform, tmp_path, image, device=device)
    assert image.patch_reads == 0 and created == [] and observer.calls == []
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("field", ["accelerator_model", "isa", "os_family"])
def test_incomplete_profiles_are_refused_before_any_patch(tmp_path: Path, field: str) -> None:
    image = tissue_slide()
    with pytest.raises(ExecutionProfileIncompleteError, match=field):
        _run(_platform(FakeObserver({field: UNKNOWN})), tmp_path, image)
    assert image.patch_reads == 0 and not any(tmp_path.iterdir())


def test_every_execution_of_one_identity_keeps_its_own_provenance(tmp_path: Path) -> None:
    with pytest.raises(CorruptImageError):
        _run(_platform(FakeObserver(worker_id="w1")), tmp_path, tissue_slide(fail_on_patch=20))
    _run(_platform(FakeObserver(worker_id="w2")), tmp_path)
    m = _payload(_run(_platform(FakeObserver(worker_id="w3")), tmp_path)).manifest
    records = NumpyEmbeddingStoreProvider(tmp_path).provenance(m.store.store_id)
    assert [(r.outcome, r.placement.worker_id) for r in records] == [
        (ProvenanceOutcome.FAILED, "w1"),
        (ProvenanceOutcome.RESUMED, "w2"),
        (ProvenanceOutcome.REUSED, "w3"),
    ]
    assert records[0].error_code == "CORRUPT_IMAGE" or records[0].error_code
    assert m.content_digest == V1_GOLDEN["content_digest"]


def test_operational_provenance_never_reaches_digested_documents(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    pa = _payload(_run(_platform(FakeObserver(hostname="node-a", worker_id="1", pid=11)), a))
    pb = _payload(_run(_platform(FakeObserver(hostname="node-b", worker_id="2", pid=22)), b))
    sid = pa.manifest.store.store_id
    assert pb.manifest.store.store_id == sid
    for name in (HEADER, MANIFEST):
        assert (a / sid / name).read_bytes() == (b / sid / name).read_bytes()
        text = (a / sid / name).read_text()
        assert "node-a" not in text and "synthetic-host" not in text and '"pid"' not in text
    ia, ib = NumpyBagSource([a]).describe(sid), NumpyBagSource([b]).describe(sid)
    assert (ia.manifest_digest, ia.embedding_identity, ia.run) == (
        ib.manifest_digest,
        ib.embedding_identity,
        ib.run,
    )
    (ra,), (rb,) = (NumpyEmbeddingStoreProvider(r).provenance(sid) for r in (a, b))
    assert (ra.placement.hostname, rb.placement.hostname) == ("node-a", "node-b")


def test_the_real_observer_supports_cpu_engineering_runs(tmp_path: Path) -> None:
    """The production observer on this host: a runtime-observed, complete CPU profile."""
    m = _payload(_run(_platform(), tmp_path)).manifest
    profile = m.execution_profile
    assert profile.source is ProfileSource.RUNTIME and profile.complete
    assert dict(profile.frameworks)["numpy"]  # numpy is always bound (Q-A8)
    assert profile.blas and profile.thread_config  # CPU BLAS and thread configuration
    assert m.content_digest == V1_GOLDEN["content_digest"]
    assert not any("synthetic execution profile" in n for n in m.limitations)
    assert any("engineering validation only" in n for n in m.limitations)
