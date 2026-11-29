"""Golden storage digests for SPEC-009 Unit 001 (format preservation, ADR-009C D6).

`compute_goldens` writes fixed synthetic artifacts through the public storage APIs only and
returns every identity, digest and file SHA-256 they produce. It was run at baseline
`73fd6fc` (before any Unit 001 change) to create `tests/fixtures/spec009/goldens-v1.json`;
`test_storage_format_preservation.py` re-runs it and requires the same values. Nothing here
may depend on Unit 001 code, so that the comparison stays meaningful.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

GOLDENS = Path(__file__).parent / "fixtures" / "spec009" / "goldens-v1.json"
REPO = Path(__file__).resolve().parents[1]
COHORT = REPO / "projects" / "cohorts" / "surgen-msi"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tree(directory: Path) -> dict[str, str]:
    """SHA-256 of every regular file below `directory`, by relative path."""
    return {
        str(p.relative_to(directory)): _sha(p) for p in sorted(directory.rglob("*")) if p.is_file()
    }


def _contract_store(root: Path) -> dict[str, Any]:
    from domain.embedding import RecoveryPolicy
    from infrastructure.embedding_store import NumpyEmbeddingStoreProvider
    from tests.contract.test_embedding_store import fill, make_header, manifest_for

    h = make_header(rows=10, chunk_rows=4)
    store = NumpyEmbeddingStoreProvider(root).open(h, recovery=RecoveryPolicy.RESUME_VERIFIED)
    fill(store)
    manifest = manifest_for(store)
    store.finalize(manifest)
    v = store.verify()
    store.close()
    return {
        "store_id": h.store_id,
        "run_identity": h.identity.value,
        "header_digest": h.digest,
        "content_digest": v.content_digest,
        "chunks_digest": v.chunks_digest,
        "manifest_digest": manifest.manifest_digest,
        "files": _tree(root / h.store_id),
    }


def _pipeline_store(root: Path) -> dict[str, Any]:
    from bootstrap import build_platform
    from infrastructure.runtime import FixedClock
    from tests.embedding_support import bag, run_embedding, stride, tissue_slide

    platform = build_platform(REPO, clock=FixedClock())
    overrides = stride(64) + (("embed", "batch_size", 8),)
    m = bag(run_embedding(platform, tissue_slide(), root, overrides)).manifest
    return {
        "store_id": m.store.store_id,
        "run_identity": m.run_identity,
        "content_digest": m.content_digest,
        "manifest_digest": m.manifest_digest,
        "files": _tree(root / m.store.store_id),
    }


def _mil(root: Path) -> dict[str, Any]:
    from domain.mil import Partition
    from infrastructure.mil_artifacts import write_once
    from tests.integration.test_mil_training import _experiment, _service
    from tests.mil_support import BINARY, cohort, split_of

    c = cohort(root / "stores", BINARY, groups_per_class=10, seed=1)
    d = c.dataset()
    s = split_of(d)
    svc = _service(c.source(), root / "checkpoints")
    exp = _experiment(svc, d, s, epochs=5)
    out = svc.train(exp, d, s)
    ev = svc.evaluate(exp.identity, d, s, Partition.TEST)
    docs = root / "docs"
    write_once(docs / "dataset.json", d)
    write_once(docs / "split.json", s)
    write_once(docs / "predictions-test.json", ev.predictions)
    return {
        "stores": dict(sorted(c.stores.items())),
        "dataset_digest": d.digest,
        "compatibility_key": d.compatibility_key,
        "split_digest": s.digest,
        "experiment_identity": exp.identity,
        "checkpoint_id": out.checkpoint.checkpoint_id,
        "descriptor_digest": out.checkpoint.digest,
        "weights_sha256": out.checkpoint.weights_sha256,
        "predictions_digest": ev.predictions.content_digest,
        "checkpoint_files": _tree(root / "checkpoints" / exp.identity),
        "documents": _tree(docs),
    }


def _spec008_documents(root: Path) -> dict[str, Any]:
    """SPEC-008 documents rewritten through the write-once paths; bytes must equal the pins."""
    from infrastructure.cohort_sources import read_manifest, write_cohort_outputs
    from infrastructure.wsi_inventory import (
        read_inventory,
        read_pilot,
        write_inventory,
        write_pilot,
    )

    v1 = COHORT / "manifests" / "v1"
    inventory = next((COHORT / "inventories").glob("pai-wsi-inventory-*/wsi-inventory.json"))
    pilot = next((COHORT / "pilots").glob("pai-pilot-*/pilot-selection.json"))
    written = write_cohort_outputs(root / "cohort", read_manifest(v1 / "cohort-manifest.json"))
    inv = write_inventory(root / "inventory", read_inventory(inventory))
    pil = write_pilot(root / "pilot", read_pilot(pilot))
    return {
        "cohort_outputs": dict(sorted(written.items())),
        "pinned_cohort_outputs": {n: _sha(v1 / n) for n in sorted(written)},
        "inventory": _sha(inv),
        "pinned_inventory": _sha(inventory),
        "pilot_selection": _sha(pil),
        "pinned_pilot_selection": _sha(pilot),
    }


def compute_goldens(tmp: Path) -> dict[str, Any]:
    return {
        "contract_store": _contract_store(tmp / "contract"),
        "pipeline_store": _pipeline_store(tmp / "pipeline"),
        "mil": _mil(tmp / "mil"),
        "spec008_documents": _spec008_documents(tmp / "spec008"),
    }


if __name__ == "__main__":  # capture: python -m tests.storage_goldens <empty tmp dir> [out]
    values = compute_goldens(Path(sys.argv[1]))
    text = json.dumps(values, indent=1, sort_keys=True) + "\n"
    if len(sys.argv) > 2:
        Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
        Path(sys.argv[2]).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
