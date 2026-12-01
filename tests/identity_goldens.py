"""Golden v2 identities for SPEC-009 Unit 002 (`tests/fixtures/spec009/goldens-v2.json`).

These goldens are captured with Unit 002 itself, using synthetic profiles only: there are no v2
artifacts from before Unit 002. They pin the canonical form, so later units must reproduce them
or introduce a new version. The v1 goldens (`tests/storage_goldens.py`, captured at `73fd6fc`)
are separate and unchanged.

    python -m tests.identity_goldens <empty tmp dir> [out.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

GOLDENS_V2 = Path(__file__).parent / "fixtures" / "spec009" / "goldens-v2.json"


def compute_goldens_v2(tmp: Path) -> dict[str, Any]:
    from domain.hashing import canonical_json
    from domain.mil import EmbeddingCompatibilityV2
    from domain.mil_training import CheckpointDescriptorV2, ExperimentSpecV2, index_tensors
    from infrastructure.embedding_store import NumpyEmbeddingStoreProvider
    from infrastructure.mil_bags import NumpyBagSource
    from tests.contract.test_mil_checkpoints import TENSORS, _descriptor, _experiment
    from tests.embedding_support import (
        EMBED_PIPELINE,
        embedding_operation,
        run_embedding,
        stride,
        tissue_slide,
        with_embed_config,
    )
    from tests.execution_support import FakeObserver, make_profile, write_bag_v2
    from tests.storage_goldens import REPO, _tree

    profiles = {
        k: {"canonical": canonical_json(p), "digest": p.digest, "ref": p.ref}
        for k, p in ((k, make_profile(k)) for k in ("cpu", "mps", "cuda"))
    }
    cpu = make_profile("cpu", ())
    rows = (np.arange(80, dtype=np.float32).reshape(10, 8) / 7).astype(np.float32)
    root = tmp / "bag"
    store_id = write_bag_v2(NumpyEmbeddingStoreProvider(root), "golden-v2", rows, cpu)
    info = NumpyBagSource([root]).describe(store_id)
    assert info.run.schema_version.endswith("/2")
    bag_v2 = {
        "store_id": store_id,
        "run_identity": info.run.value,
        "manifest_digest": info.manifest_digest,
        "content_digest": info.content_digest,
        "exact2_key": EmbeddingCompatibilityV2.of(info.run).key,  # type: ignore[arg-type]
        "files": _tree(root / store_id),
    }

    from bootstrap import build_platform
    from infrastructure.runtime import FixedClock

    platform = build_platform(REPO, clock=FixedClock())
    embedding_operation(platform)._observer = FakeObserver()
    # No shipped pipeline declares `identity_version`: v2 is selected only in-memory (tests).
    v2 = with_embed_config(platform.pipelines.get(EMBED_PIPELINE), identity_version=2)
    overrides = stride(64) + (("embed", "batch_size", 8),)
    out = run_embedding(platform, tissue_slide(), tmp / "pipeline", overrides, v2)
    payload = out.outputs["embeddings"].payload
    m = payload.manifest  # type: ignore[attr-defined]
    pipeline_v2 = {
        "store_id": m.store.store_id,
        "run_identity": m.run_identity,
        "content_digest": m.content_digest,
        "manifest_digest": m.manifest_digest,
        "files": _tree(tmp / "pipeline" / m.store.store_id),
    }

    v1 = _experiment()
    exp = ExperimentSpecV2(
        name=v1.name,
        task=v1.task,
        model=v1.model,
        training=v1.training,
        dataset_ref=v1.dataset_ref,
        dataset_digest=v1.dataset_digest,
        split_digest=v1.split_digest,
        compatibility_policy="exact@2",
        compatibility_key=v1.compatibility_key,
        loss=v1.loss,
        execution_profile=make_profile("cpu"),
    )
    d1 = _descriptor()
    entries, sha, size = index_tensors([(t.name, t.dtype, t.shape, t.data) for t in TENSORS])
    d2 = CheckpointDescriptorV2(
        experiment=exp,
        experiment_identity=exp.identity,
        tensors=entries,
        weights_sha256=sha,
        weights_bytes=size,
        history=d1.history,
        parameter_count=d1.parameter_count,
        limitations=d1.limitations,
    )
    return {
        "profiles": profiles,
        "bag_v2": bag_v2,
        "pipeline_v2": pipeline_v2,
        "experiment_v2": {"identity": exp.identity, "canonical": canonical_json(exp)},
        "checkpoint_v2": {"checkpoint_id": d2.checkpoint_id, "digest": d2.digest},
    }


if __name__ == "__main__":
    values = compute_goldens_v2(Path(sys.argv[1]))
    text = json.dumps(values, indent=1, sort_keys=True) + "\n"
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
