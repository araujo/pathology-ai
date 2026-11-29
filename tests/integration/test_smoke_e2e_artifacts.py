"""Opt-in, read-only verification of the SPEC-008 smoke E2E artifacts (ADR-009C D5).

Set `PATHOLOGY_AI_SMOKE_E2E_ROOT` to the run directory (for example
`~/pathology-ai-data/smoke_e2e/smoke-20261111T130922Z`). Optionally set
`PATHOLOGY_AI_SMOKE_E2E_LISTING` to a `shasum -a 256` listing of that tree, captured before any
change. The test:
- verifies every embedding store as finalized;
- loads and verifies both checkpoints;
- re-reads the MIL documents;
- requires the tree's listing to be identical before and after, so that nothing is created,
  `.locks/` included.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from domain.embedding import StoreState
from infrastructure.embedding_store import NumpyEmbeddingStoreProvider
from infrastructure.mil_artifacts import DirectoryCheckpointStore, read_dataset, read_split
from infrastructure.mil_bags import NumpyBagSource

ROOT = os.environ.get("PATHOLOGY_AI_SMOKE_E2E_ROOT")
pytestmark = pytest.mark.skipif(not ROOT, reason="set PATHOLOGY_AI_SMOKE_E2E_ROOT to verify")


def _listing(root: Path) -> dict[str, str]:
    return {
        f"./{p.relative_to(root)}": hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _entries(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def test_smoke_artifacts_verify_read_only() -> None:
    root = Path(str(ROOT)).expanduser()
    before_entries, before = _entries(root), _listing(root)
    pinned = os.environ.get("PATHOLOGY_AI_SMOKE_E2E_LISTING")
    if pinned:
        recorded = {}
        for line in Path(pinned).read_text(encoding="utf-8").splitlines():
            sha, name = line.split(maxsplit=1)
            recorded[name] = sha
        assert before == recorded

    stores = root / "stores"
    ids = sorted(p.name for p in stores.iterdir() if p.name.startswith("pai-emb-"))
    assert len(ids) == 5
    provider = NumpyEmbeddingStoreProvider(stores)
    bags = NumpyBagSource([stores])
    for store_id in ids:
        store = provider.open_existing(store_id)
        assert store.inspect().state is StoreState.FINALIZED
        store.close()
        info = bags.describe(store_id)
        assert bags.read(store_id, (0,)).shape == (1, info.dim)
    bags.close()

    loaded = []
    for name in ("checkpoints", "checkpoints-repeat"):
        (identity,) = [p.name for p in (root / name).iterdir() if p.name.startswith("pai-milexp")]
        descriptor, _ = DirectoryCheckpointStore(root / name).load(identity)
        loaded.append((identity, descriptor.checkpoint_id, descriptor.weights_sha256))
    assert loaded[0] == loaded[1]  # the repeat reproduced the checkpoint bit for bit

    read_dataset(root / "mil" / "dataset.json")
    read_split(root / "mil" / "split.json")

    assert _entries(root) == before_entries and _listing(root) == before
