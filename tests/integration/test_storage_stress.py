"""SPEC-009 Unit 001: repeated multiprocess races on one store, experiment and document.

Every trial starts its workers as separate interpreters. Each worker imports everything,
signals that it is ready, and waits; once all are ready, one go file releases them together.
A trial passes when:
- exactly the expected winners exist;
- every other worker got a typed busy or conflict outcome;
- no untyped exception was raised;
- the final artifact verifies.

`PATHOLOGY_AI_STRESS_TRIALS` sets the trial count (default 3; the G9-STORAGE evidence uses 100).
"""

from __future__ import annotations

import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import pytest

from domain.embedding import RecoveryPolicy, StoreState
from infrastructure.durable import abandoned_temporaries
from infrastructure.embedding_store import NumpyEmbeddingStoreProvider
from infrastructure.mil_artifacts import DirectoryCheckpointStore
from tests.contract.test_embedding_store import fill, make_header, manifest_for
from tests.storage_support import REPO_ROOT, child_env

pytestmark = pytest.mark.stress
TRIALS = int(os.environ.get("PATHOLOGY_AI_STRESS_TRIALS", "3"))

_PRELUDE = """
import json, os, sys, time
from pathlib import Path
go = Path(sys.argv[1])
"""
_WAIT = """
Path(f"{go}.ready.{os.getpid()}").write_bytes(b"")
while not go.exists():
    time.sleep(0.001)
"""
_REPORT = """
def report(outcome):
    print(json.dumps(outcome), flush=True)
"""

_STORE = (
    _PRELUDE
    + """
from domain.embedding import RecoveryPolicy, StoreState
from domain.errors import EmbeddingStoreBusyError
from infrastructure.embedding_store import NumpyEmbeddingStoreProvider
from tests.contract.test_embedding_store import fill, make_header, manifest_for
"""
    + _WAIT
    + _REPORT
    + """
h = make_header(rows=64, chunk_rows=4, seed=sys.argv[3])
try:
    store = NumpyEmbeddingStoreProvider(Path(sys.argv[2])).open(
        h, recovery=RecoveryPolicy.RESUME_VERIFIED)
except EmbeddingStoreBusyError:
    report("busy"); sys.exit(0)
except Exception as exc:
    report("error:" + type(exc).__name__ + ":" + str(exc)); sys.exit(0)
try:
    ins = store.inspect()
    if ins.state is StoreState.FINALIZED:
        report("reused")
    else:
        fill(store, list(ins.missing))
        store.finalize(manifest_for(store))
        report("wrote")
except Exception as exc:
    report("error:" + type(exc).__name__ + ":" + str(exc))
finally:
    store.close()
"""
)

_TRAIN = (
    _PRELUDE
    + """
import pickle
from domain.errors import ExperimentBusyError
from tests.integration.test_mil_training import _experiment, _service
from tests.mil_support import split_of
"""
    + _WAIT
    + _REPORT
    + """
c = pickle.loads(bytes.fromhex(sys.argv[3]))
d, s = c.dataset(), split_of(c.dataset())
svc = _service(c.source(), Path(sys.argv[2]))
exp = _experiment(svc, d, s, epochs=2)
try:
    out = svc.train(exp, d, s)
    report(["reused" if out.reused else "trained", out.checkpoint.weights_sha256])
except ExperimentBusyError:
    report(["busy", None])
except Exception as exc:
    report(["error:" + type(exc).__name__ + ":" + str(exc), None])
"""
)

_DOC = (
    _PRELUDE
    + """
from domain.errors import ExperimentConflictError
from infrastructure.mil_artifacts import write_once
"""
    + _WAIT
    + _REPORT
    + """
try:
    write_once(Path(sys.argv[2]), json.loads(sys.argv[3]))
    report("ok")
except ExperimentConflictError:
    report("conflict")
except Exception as exc:
    report("error:" + type(exc).__name__ + ":" + str(exc))
"""
)


def _race(script: str, go: Path, args_per_worker: list[list[str]]) -> list[object]:
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(go), *args],
            cwd=REPO_ROOT,
            env=child_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for args in args_per_worker
    ]
    deadline = time.monotonic() + 120
    while len(list(go.parent.glob(f"{go.name}.ready.*"))) < len(procs):
        assert time.monotonic() < deadline, "workers did not reach the start barrier"
        assert all(p.poll() is None for p in procs), [p.communicate() for p in procs]
        time.sleep(0.01)
    go.write_bytes(b"")  # every worker has imported everything and is waiting
    out: list[object] = []
    for p in procs:
        stdout, stderr = p.communicate(timeout=300)
        assert p.returncode == 0, stderr[-3000:]
        out.append(json.loads(stdout.strip().splitlines()[-1]))
    return out


@pytest.fixture(scope="module")
def reference(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Content digest of the race store written by one uncontended writer."""
    root = tmp_path_factory.mktemp("ref")
    store = NumpyEmbeddingStoreProvider(root).open(
        make_header(rows=64, chunk_rows=4, seed="s"), recovery=RecoveryPolicy.RESUME_VERIFIED
    )
    fill(store)
    store.finalize(manifest_for(store))
    digest = store.verify().content_digest
    store.close()
    return digest


@pytest.mark.parametrize("workers", [2, 4, 8])
def test_concurrent_writers_on_one_store(tmp_path: Path, reference: str, workers: int) -> None:
    """P4-D, repeated: one store, N writers released together."""
    for trial in range(TRIALS):
        root, go = tmp_path / f"t{trial}", tmp_path / f"go{trial}"
        outcomes = _race(_STORE, go, [[str(root), "s"]] * workers)
        assert not [o for o in outcomes if str(o).startswith("error")], outcomes
        assert set(outcomes) <= {"wrote", "busy", "reused"}
        assert outcomes.count("wrote") == 1, outcomes  # exactly one creator
        h = make_header(rows=64, chunk_rows=4, seed="s")
        store = NumpyEmbeddingStoreProvider(root).open_existing(h.store_id)
        assert store.inspect().state is StoreState.FINALIZED
        assert store.verify().content_digest == reference
        assert abandoned_temporaries(root) == []


@pytest.mark.parametrize("workers", [2, 3])
def test_concurrent_duplicate_trainings(tmp_path: Path, workers: int) -> None:
    """P7-b, repeated: one experiment, N trainers released together."""
    from tests.mil_support import BINARY, cohort

    c = cohort(tmp_path / "stores", BINARY, groups_per_class=4, seed=1)
    blob = pickle.dumps(c).hex()
    weights: set[str] = set()
    for trial in range(TRIALS):
        ck, go = tmp_path / f"ck{trial}", tmp_path / f"go{trial}"
        outcomes = _race(_TRAIN, go, [[str(ck), blob]] * workers)
        kinds = [o[0] for o in outcomes]  # type: ignore[index]
        assert not [k for k in kinds if str(k).startswith("error")], outcomes
        assert kinds.count("trained") == 1, outcomes
        assert set(kinds) <= {"trained", "busy", "reused"}
        published = DirectoryCheckpointStore(ck)
        (identity,) = [p.name for p in ck.iterdir() if p.name.startswith("pai-milexp-")]
        descriptor = published.find(identity)
        assert descriptor is not None
        weights.add(descriptor.weights_sha256)
        assert not list((ck / ".staging").iterdir())
    assert len(weights) == 1  # CPU training is bit-reproducible across trials


def test_concurrent_write_once_documents(tmp_path: Path) -> None:
    for trial in range(TRIALS):
        same, different = tmp_path / f"same{trial}.json", tmp_path / f"diff{trial}.json"
        ok = _race(_DOC, tmp_path / f"go-s{trial}", [[str(same), '{"v": 1}']] * 4)
        assert ok == ["ok"] * 4
        mixed = _race(
            _DOC,
            tmp_path / f"go-d{trial}",
            [[str(different), json.dumps({"v": i})] for i in range(4)],
        )
        assert mixed.count("ok") == 1 and mixed.count("conflict") == 3, mixed
    assert abandoned_temporaries(tmp_path) == []
