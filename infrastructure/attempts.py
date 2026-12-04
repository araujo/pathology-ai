"""The attempt directory: the only channel between a worker and the supervisor (Q-O3).

```text
<run>/attempts/<attempt id>/
  assignment.json   written once by the supervisor before launch (O_EXCL)
  progress.jsonl    appended by the worker: one JSON object per line, synced per line
  result.json       published once by the worker (link, never replaced)
  worker.log        the worker's stdout and stderr
```

Workers never open the ledger. The supervisor ingests progress and results, also those written
while it was not running (they are files, so a supervisor crash loses nothing). A torn last
progress line (the worker died mid-write) is ignored; complete lines are never rewritten.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from domain.errors import LedgerError
from domain.hashing import canonical_json
from domain.orchestration import (
    WORKER_ASSIGNMENT_SCHEMA,
    WORKER_PROGRESS_SCHEMA,
    WORKER_RESULT_SCHEMA,
)
from infrastructure.durable import full_fsync, publish_new, write_new

ATTEMPTS = "attempts"
ASSIGNMENT = "assignment.json"
PROGRESS = "progress.jsonl"
RESULT = "result.json"
LOG = "worker.log"


def attempt_directory(run_root: Path, attempt_id: str) -> Path:
    return Path(run_root) / ATTEMPTS / attempt_id


def write_assignment(directory: Path, body: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    write_new(
        directory / ASSIGNMENT,
        (canonical_json({"schema_version": WORKER_ASSIGNMENT_SCHEMA, **body}) + "\n").encode(),
    )


def read_assignment(directory: Path) -> dict[str, Any]:
    body = _read_json(directory / ASSIGNMENT)
    if body is None or body.get("schema_version") != WORKER_ASSIGNMENT_SCHEMA:
        raise LedgerError(f"no valid worker assignment in {directory}")
    return body


class ProgressWriter:
    """Worker side: append-only, one synced JSON line per record."""

    def __init__(self, directory: Path, attempt_id: str) -> None:
        self._path = directory / PROGRESS
        self._attempt = attempt_id
        self._fd = os.open(self._path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_CLOEXEC, 0o644)

    def write(self, kind: str, **fields: Any) -> None:
        line = canonical_json(
            {
                "schema_version": WORKER_PROGRESS_SCHEMA,
                "attempt": self._attempt,
                "kind": kind,
                **fields,
            }
        )
        os.write(self._fd, (line + "\n").encode())
        full_fsync(self._fd)

    def close(self) -> None:
        os.close(self._fd)


@dataclass(frozen=True, slots=True)
class ProgressRead:
    records: tuple[dict[str, Any], ...]
    lines: int  # complete lines in the file


def read_progress(directory: Path, attempt_id: str) -> ProgressRead:
    try:
        data = (directory / PROGRESS).read_bytes()
    except FileNotFoundError:
        return ProgressRead((), 0)
    complete = data[: data.rfind(b"\n") + 1] if b"\n" in data else b""
    records = []
    for raw in complete.splitlines():
        try:
            r = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if r.get("schema_version") == WORKER_PROGRESS_SCHEMA and r.get("attempt") == attempt_id:
            records.append(r)
    return ProgressRead(tuple(records), complete.count(b"\n"))


def write_result(directory: Path, attempt_id: str, body: dict[str, Any]) -> bool:
    """Publish the worker's result once. False if a result already exists (never replaced)."""
    doc = {"schema_version": WORKER_RESULT_SCHEMA, "attempt": attempt_id, **body}
    return publish_new(directory / RESULT, (canonical_json(doc) + "\n").encode())


def read_result(directory: Path, attempt_id: str) -> dict[str, Any] | None:
    body = _read_json(directory / RESULT)
    if body is None:
        return None
    if body.get("schema_version") != WORKER_RESULT_SCHEMA or body.get("attempt") != attempt_id:
        return None  # not this attempt's result: treated as no result (crash semantics)
    return body


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return body if isinstance(body, dict) else None
