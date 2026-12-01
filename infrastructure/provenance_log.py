"""Append-only execution provenance beside artifact roots (SPEC-009 Unit 002).

Layout: `<root>/.provenance/<artifact_identity>/<UTC>.<pid>.<token>.json`. Every record is its
own `{"body", "digest"}` document, published with `link` (create-if-absent), so:

* repeated or concurrent executions of one artifact identity never overwrite or lose each
  other's provenance;
* nothing is written inside an artifact directory, so v1 and v2 artifact file sets and bytes do
  not change;
* readers verify each record's digest and that it names the identity it is filed under.

Provenance is operational. It is never read when computing an identity, a compatibility key, a
manifest, a dataset or a checkpoint.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import time
from pathlib import Path

from domain.errors import InvalidManifestError
from domain.execution import ExecutionProvenance
from domain.hashing import digest, to_canonical
from infrastructure.canonical import DecodeError, decode
from infrastructure.durable import publish_new, storage_io

PROVENANCE = ".provenance"
_IDENTITY = re.compile(r"^pai-(emb|milexp)-[0-9a-f]{32}$")
_RECORD = re.compile(r"^\d{8}T\d{6}\.\d{6}Z\.\d+\.[0-9a-f]{16}\.json$")


def utc_now() -> str:
    t = time.time()
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int(t % 1 * 1e6):06d}Z"


def _directory(root: Path, identity: str) -> Path:
    if not _IDENTITY.fullmatch(identity):
        raise InvalidManifestError(f"invalid artifact identity {identity!r}")
    return Path(root) / PROVENANCE / identity


def record(root: Path, entry: ExecutionProvenance) -> Path:
    """Persist `entry` as a new file. It never replaces an existing record."""
    directory = _directory(root, entry.artifact_identity)
    canonical = to_canonical(entry)
    data = (
        json.dumps({"body": canonical, "digest": digest(canonical)}, sort_keys=True, indent=1)
        + "\n"
    ).encode("utf-8")
    t = time.time()
    stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(t)) + f".{int(t % 1 * 1e6):06d}Z"
    path = directory / f"{stamp}.{os.getpid()}.{secrets.token_hex(8)}.json"
    with storage_io("record provenance", path):
        directory.mkdir(parents=True, exist_ok=True)
        if not publish_new(path, data):  # unique name: a collision means tampering
            raise InvalidManifestError(f"provenance record {path.name} already exists")
    return path


def read_all(root: Path, identity: str) -> tuple[ExecutionProvenance, ...]:
    """Every record for `identity`, verified and in file-name (time) order."""
    directory = _directory(root, identity)
    if not directory.is_dir():
        return ()
    out: list[ExecutionProvenance] = []
    for path in sorted(directory.iterdir()):
        if not _RECORD.fullmatch(path.name):
            continue  # temporaries of an interrupted write, or foreign files
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            body = doc["body"]
            if doc["digest"] != digest(body):
                raise InvalidManifestError(f"{path.name} fails its integrity digest")
            entry = decode(ExecutionProvenance, body)
        except (OSError, ValueError, KeyError, TypeError, DecodeError) as exc:
            raise InvalidManifestError(
                f"provenance record {path.name} is unreadable: {exc}"
            ) from None
        if digest(entry) != digest(body) or entry.artifact_identity != identity:
            raise InvalidManifestError(f"provenance record {path.name} does not belong here")
        out.append(entry)
    return tuple(out)
