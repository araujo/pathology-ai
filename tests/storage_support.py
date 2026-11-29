"""Helpers for the SPEC-009 Unit 001 storage concurrency tests (synthetic fixtures only).

`Holder` runs a lock holder in a separate interpreter. The child is started by `exec`, so it
shares nothing with the test process. It acquires an embedding-store writer lock or an
experiment claim, prints `LOCKED`, and holds the lock until told to release or until it is
killed with SIGKILL.
"""

from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import TracebackType

REPO_ROOT = Path(__file__).resolve().parents[1]

_HOLD = """
import sys
from pathlib import Path
kind, root, name = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
if kind == "store":
    from domain.embedding import RecoveryPolicy
    from infrastructure.embedding_store import NumpyEmbeddingStoreProvider
    from tests.contract.test_embedding_store import make_header
    header = make_header(seed=name)
    held = NumpyEmbeddingStoreProvider(root).open(header, recovery=RecoveryPolicy.RESUME_VERIFIED)
    release = held.close
else:
    from infrastructure.mil_artifacts import DirectoryCheckpointStore
    ctx = DirectoryCheckpointStore(root).claim(name)
    ctx.__enter__()
    release = lambda: ctx.__exit__(None, None, None)
print("LOCKED", flush=True)
sys.stdin.readline()
release()
print("RELEASED", flush=True)
"""


def child_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    return env


def run_child(script: str, *args: str, timeout: float = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", script, *args],
        cwd=REPO_ROOT,
        env=child_env(),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


class Holder:
    """A lock held by another process: `kind` is `store` (seed = name) or `claim` (identity)."""

    def __init__(self, kind: str, root: Path, name: str) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, "-c", _HOLD, kind, str(root), name],
            cwd=REPO_ROOT,
            env=child_env(),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline().strip()
        if line != "LOCKED":
            _, err = self.proc.communicate(timeout=30)
            raise AssertionError(f"holder did not lock: {line!r} {err[-2000:]}")

    def release(self) -> None:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write("\n")
        self.proc.stdin.flush()
        assert self.proc.stdout.readline().strip() == "RELEASED"
        self.proc.wait(timeout=30)

    def kill(self) -> None:
        os.kill(self.proc.pid, signal.SIGKILL)
        self.proc.wait(timeout=30)

    def __enter__(self) -> Holder:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self.proc.poll() is None:
            self.kill()
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if stream is not None:
                stream.close()


def tree(directory: Path) -> dict[str, str]:
    """Relative path -> SHA-256 (files) or `<dir>` for every entry below `directory`."""
    out: dict[str, str] = {}
    for p in sorted(Path(directory).rglob("*")):
        rel = str(p.relative_to(directory))
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "<dir>"
    return out
