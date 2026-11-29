"""SPEC-009 Unit 001: SIGKILL recovery (no Python cleanup runs in the killed process).

Promotes readiness probe P6. A worker is killed at a precise point:
- mid-extraction;
- between a chunk's write and its commit;
- during finalization;
- while a checkpoint is staged.

Checks after each kill:
- the lock is free at once;
- nothing incomplete is visible;
- the resume reproduces the uninterrupted golden result.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from domain.embedding import EmbeddingStoreHeader, RecoveryPolicy, StoreState
from domain.errors import EmbeddingStoreBusyError
from infrastructure.durable import TEMPORARY
from infrastructure.embedding_store import (
    HEADER,
    NumpyEmbeddingStoreProvider,
    _read_document,
    header_from_body,
)
from infrastructure.mil_artifacts import STAGING, DirectoryCheckpointStore
from tests.contract.test_embedding_store import make_header
from tests.storage_goldens import GOLDENS
from tests.storage_support import REPO_ROOT, Holder, child_env

pytestmark = pytest.mark.hardkill
PIPELINE = json.loads(GOLDENS.read_text(encoding="utf-8"))["pipeline_store"]
CHUNKS = 22  # 169 patches in batches of 8

_EMBED = """
import json, os, sys, time
from pathlib import Path
import infrastructure.embedding_store as es
mode, at = sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else -1
real_commit, real_replace = es.NumpyEmbeddingStore.commit_chunk, es.replace_atomically
def commit(self, i):
    if mode == "before-commit" and i == at:
        print("WRITTEN", i, flush=True); time.sleep(600)
    c = real_commit(self, i)
    if mode == "slow":
        print("COMMITTED", i, flush=True); time.sleep(0.05)
    return c
def replace(path, data):
    if mode == "finalize" and path.name == "manifest.json":
        tmp = path.with_name(f".manifest.json.{os.getpid()}.0123456789abcdef.tmp")
        tmp.write_bytes(data[: len(data) // 2])  # a torn temporary, then death
        print("FINALIZING", flush=True); time.sleep(600)
    return real_replace(path, data)
es.NumpyEmbeddingStore.commit_chunk = commit
es.replace_atomically = replace
from bootstrap import build_platform
from infrastructure.runtime import FixedClock
from tests.embedding_support import bag, run_embedding, stride, tissue_slide
img = tissue_slide()
p = build_platform(Path(sys.argv[1]), clock=FixedClock())
m = bag(run_embedding(p, img, Path(sys.argv[2]), stride(64) + (("embed", "batch_size", 8),)))
print(json.dumps({"store": m.manifest.store.store_id, "content": m.manifest.content_digest,
                  "run": m.manifest.run_identity, "reads": img.patch_reads,
                  "resumed": m.metrics.patches_resumed}), flush=True)
"""


def _start(root: Path, mode: str, at: int = -1) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", _EMBED, str(REPO_ROOT), str(root), mode, str(at)],
        cwd=REPO_ROOT,
        env=child_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _kill_on(proc: subprocess.Popen[str], line_prefix: str, count: int = 1) -> None:
    assert proc.stdout is not None
    seen = 0
    while seen < count:
        line = proc.stdout.readline()
        assert line, proc.stderr.read() if proc.stderr else "worker exited"
        if line.startswith(line_prefix):
            seen += 1
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=30)
    assert proc.returncode == -signal.SIGKILL
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            stream.close()


def _resume(root: Path) -> dict[str, object]:
    proc = _start(root, "fast")
    out, err = proc.communicate(timeout=300)
    assert proc.returncode == 0, err[-3000:]
    result: dict[str, object] = json.loads(out.strip().splitlines()[-1])
    assert {k: result[k] for k in ("store", "content", "run")} == {
        "store": PIPELINE["store_id"],
        "content": PIPELINE["content_digest"],
        "run": PIPELINE["run_identity"],
    }
    return result


def _temporaries(root: Path) -> list[str]:
    return sorted(
        str(p.relative_to(root))
        for p in root.rglob(".*.tmp")
        if TEMPORARY.fullmatch(p.name) and f"{os.sep}.locks{os.sep}" not in str(p)
    )


@pytest.mark.parametrize("after", [3, 7, 11])
def test_sigkill_mid_extraction_resumes_identically(tmp_path: Path, after: int) -> None:
    proc = _start(tmp_path, "slow")
    _kill_on(proc, "COMMITTED", count=after)
    store = NumpyEmbeddingStoreProvider(tmp_path).open(  # the lock is free at once
        _header_of(tmp_path), recovery=RecoveryPolicy.RESUME_VERIFIED
    )
    ins = store.inspect()
    store.close()
    assert ins.state is StoreState.INTERRUPTED and ins.corrupt == ()
    assert len(ins.committed) >= after
    result = _resume(tmp_path)
    assert result["resumed"] == min(len(ins.committed) * 8, 169)
    assert _temporaries(tmp_path) == []


def test_sigkill_between_write_and_commit_recomputes_that_chunk(tmp_path: Path) -> None:
    proc = _start(tmp_path, "before-commit", at=5)
    _kill_on(proc, "WRITTEN")
    reader = NumpyEmbeddingStoreProvider(tmp_path).open_existing(PIPELINE["store_id"])
    ins = reader.inspect()
    assert ins.committed_indices == set(range(5)) and ins.corrupt == ()
    result = _resume(tmp_path)
    assert result["resumed"] == 40 and result["reads"] == 169 - 40


def test_sigkill_during_finalize_finishes_without_reads(tmp_path: Path) -> None:
    proc = _start(tmp_path, "finalize")
    _kill_on(proc, "FINALIZING")
    assert _temporaries(tmp_path)  # the torn manifest temporary is still there
    reader = NumpyEmbeddingStoreProvider(tmp_path).open_existing(PIPELINE["store_id"])
    ins = reader.inspect()
    assert ins.state is StoreState.INTERRUPTED and not ins.missing
    result = _resume(tmp_path)
    assert result["reads"] == 0
    assert _temporaries(tmp_path) == []  # removed by the next lock holder


def test_a_waiting_writer_acquires_promptly_after_sigkill(tmp_path: Path) -> None:
    h = make_header(seed="k")
    provider = NumpyEmbeddingStoreProvider(tmp_path)
    with Holder("store", tmp_path, "k") as holder:
        with pytest.raises(EmbeddingStoreBusyError):
            provider.open(h, recovery=RecoveryPolicy.RESUME_VERIFIED)
        holder.kill()
        start = time.monotonic()
        while True:
            try:
                provider.open(h, recovery=RecoveryPolicy.RESUME_VERIFIED).close()
                break
            except EmbeddingStoreBusyError:
                assert time.monotonic() - start < 1.0
                time.sleep(0.01)


_TRAIN = """
import pickle, sys, time
from pathlib import Path
import infrastructure.mil_artifacts as ma
from tests.integration.test_mil_training import _experiment, _service
from tests.mil_support import split_of
real = ma.os.rename
def rename(src, dst):
    if Path(src).parent.name == ma.STAGING:
        print("STAGED", flush=True); time.sleep(600)
    real(src, dst)
ma.os.rename = rename
c = pickle.loads(bytes.fromhex(sys.argv[2]))
d, s = c.dataset(), split_of(c.dataset())
svc = _service(c.source(), Path(sys.argv[1]))
svc.train(_experiment(svc, d, s, epochs=2), d, s)
"""


def test_sigkill_while_a_checkpoint_is_staged(tmp_path: Path) -> None:
    import pickle

    from tests.integration.test_mil_training import _experiment, _service
    from tests.mil_support import BINARY, cohort, split_of

    c = cohort(tmp_path / "stores", BINARY, groups_per_class=4, seed=1)
    d, s = c.dataset(), split_of(c.dataset())
    reference = _service(c.source(), tmp_path / "ref")
    exp = _experiment(reference, d, s, epochs=2)
    expected = reference.train(exp, d, s).checkpoint.weights_sha256
    ck = tmp_path / "ck"
    proc = subprocess.Popen(
        [sys.executable, "-c", _TRAIN, str(ck), pickle.dumps(c).hex()],
        cwd=REPO_ROOT,
        env=child_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    _kill_on(proc, "STAGED")
    assert not (ck / exp.identity).exists()  # nothing was published
    assert list((ck / STAGING).iterdir())  # the private staging copy remains
    store = DirectoryCheckpointStore(ck)
    assert store.find(exp.identity) is None
    svc = _service(c.source(), ck)  # the claim is free at once
    out = svc.train(exp, d, s)
    assert out.reused is False and out.checkpoint.weights_sha256 == expected
    assert not list((ck / STAGING).iterdir())  # cleaned by the new claim holder


def _header_of(root: Path) -> EmbeddingStoreHeader:
    return header_from_body(_read_document(root / PIPELINE["store_id"] / HEADER))
