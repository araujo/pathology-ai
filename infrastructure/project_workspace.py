"""The on-disk workspace of a research project (SPEC-010 Unit 002, ADR-010B D1, D5).

Layout (below the project directory, the one holding `research-project.yaml`):

    <artifacts root>/
      .project/owner.json   ownership marker (`pathology-ai.project-owner/1`): the project id
      .locks/project.lock   one command of this project at a time (fail fast, never waits)
      datasets/             dataset/1 and bound-dataset documents, SPEC-007 label tables and
                            MIL datasets
      splits/               SPEC-007 split tables and split manifests
      stores/               embedding stores written by this project
      checkpoints/          MIL checkpoints (one directory per experiment identity)
      predictions/          slide-level prediction manifests
      runs/                 execution records: attempts, extraction indexes, generated stage
                            configurations, experiment and evaluation records
      reports/              report facts (JSON and Markdown)

Isolation rules (application level; **not** operating-system security isolation):

* the artifact root is a relative path that resolves (symlinks followed) strictly inside the
  project directory; every artifact directory resolves inside the artifact root;
* the artifact root and every input location (dataset directory, WSI roots, embedding cache) are
  disjoint: neither contains the other;
* a project directory inside another project directory is refused (overlapping projects);
* the artifact root is claimed once by one project id (`owner.json`, written with `link`, so of
  two concurrent claims exactly one creates it); another id, an unreadable marker or a non-empty
  root that was never claimed is refused, never adopted or overwritten;
* the embedding cache is read through `open_existing` only (no lock, no file created); a cached
  store is used only when its header equals the run's header and it is finalized and intact.

Original WSI files stay under their declared roots; nothing is copied to initialize a project.
"""

from __future__ import annotations

import json
import os
import secrets
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from domain.embedding import EmbeddingStoreHeader, RecoveryPolicy, StoreState
from domain.errors import (
    DomainError,
    EmbeddingStoreCorruptError,
    EmbeddingStoreIncompatibleError,
    EmbeddingStoreIncompleteError,
    ProjectBusyError,
    ProjectIsolationError,
    ProjectPrerequisiteError,
)
from domain.hashing import digest, to_canonical
from domain.research_project import PROJECT_FILE, ExtractedSlide, ProjectIdentity
from infrastructure.durable import publish_new, storage_io
from infrastructure.embedding_store import HEADER, NumpyEmbeddingStore, NumpyEmbeddingStoreProvider
from infrastructure.locking import ExclusiveFileLock, lock_path
from infrastructure.mil_artifacts import write_once
from infrastructure.research_project_sources import ProjectSources
from infrastructure.source_binding import BoundSource

OWNER_SCHEMA = "pathology-ai.project-owner/1"
OWNER_DIRECTORY = ".project"
OWNER_FILE = "owner.json"
LOCKS = ".locks"
ARTIFACT_DIRECTORIES = (
    "checkpoints",
    "datasets",
    "predictions",
    "reports",
    "runs",
    "splits",
    "stores",
)
_FRAMEWORK_ENTRIES = {OWNER_DIRECTORY, LOCKS, *ARTIFACT_DIRECTORIES}


def _within(path: Path, root: Path) -> bool:
    return path == root or path.is_relative_to(root)


@dataclass(frozen=True)
class ProjectLayout:
    project_dir: Path  # resolved
    root: Path  # resolved artifact root

    def directory(self, name: str) -> Path:
        if name not in ARTIFACT_DIRECTORIES:
            raise ProjectIsolationError(f"unknown artifact directory {name!r}")
        return self.root / name

    @property
    def stores(self) -> Path:
        return self.directory("stores")

    @property
    def checkpoints(self) -> Path:
        return self.directory("checkpoints")

    def output(self, *parts: str) -> Path:
        """An output path below the artifact root. Refused if it resolves (through a symbolic
        link anywhere on the way) outside the root."""
        path = self.root.joinpath(*parts)
        if not _within(path.resolve(), self.root):
            raise ProjectIsolationError(
                f"output {'/'.join(parts)} resolves outside the project's artifact root"
            )
        return path

    def relative(self, path: Path) -> str:
        return path.relative_to(self.project_dir).as_posix()


def resolve_layout(sources: ProjectSources) -> ProjectLayout:
    project_dir = sources.directory.resolve()
    rel = sources.artifacts_root
    if rel.startswith(("/", "~", "$")) or Path(rel).is_absolute():
        raise ProjectIsolationError(
            "artifacts.root must be a relative path inside the project directory"
        )
    root = (project_dir / rel).resolve()
    if root == project_dir or not root.is_relative_to(project_dir):
        raise ProjectIsolationError(
            f"artifacts.root {rel!r} resolves outside the project directory (or to the project "
            "directory itself); outputs never escape the authorized project root"
        )
    return ProjectLayout(project_dir, root)


def check_disjoint(layout: ProjectLayout, sources: ProjectSources) -> None:
    """Overlapping projects, and inputs overlapping the artifact root, are refused."""
    for ancestor in layout.project_dir.parents:
        if (ancestor / PROJECT_FILE).exists():
            raise ProjectIsolationError(
                f"the project directory lies inside another research project ({ancestor.name}); "
                "overlapping project roots are refused"
            )
    inputs: list[tuple[str, Path]] = [("dataset.path", sources.dataset_dir)]
    inputs += [(f"dataset.roots.{k}", v) for k, v in sorted(sources.roots.items())]
    if sources.embedding_cache is not None:
        inputs.append(("artifacts.embedding_cache", sources.embedding_cache))
    for what, path in inputs:
        resolved = Path(path).resolve()
        if _within(resolved, layout.root) or _within(layout.root, resolved):
            raise ProjectIsolationError(
                f"{what} overlaps the project's artifact root; inputs and outputs are disjoint"
            )
    cache = sources.embedding_cache
    if cache is not None and not Path(cache).resolve().is_dir():
        raise ProjectIsolationError("artifacts.embedding_cache is not an existing directory")


# --------------------------------------------------------------------------- ownership


def _owner_path(layout: ProjectLayout) -> Path:
    return layout.root / OWNER_DIRECTORY / OWNER_FILE


def _owner_body(identity: ProjectIdentity) -> dict[str, str]:
    return {"schema": OWNER_SCHEMA, "project_id": identity.project_id}


def read_owner(layout: ProjectLayout) -> str | None:
    """The project id that owns the root, None if unclaimed; refuses an unreadable marker."""
    path = _owner_path(layout)
    if not path.exists() and not path.is_symlink():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        body = doc["body"]
        ok = doc["digest"] == digest(body) and body.get("schema") == OWNER_SCHEMA
        owner = body["project_id"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        ok, owner = False, None
    if not ok or not isinstance(owner, str) or path.is_symlink():
        raise ProjectIsolationError(
            "the artifact root carries incompatible project metadata; it is never adopted"
        )
    return owner


def require_owned(layout: ProjectLayout, identity: ProjectIdentity) -> None:
    owner = read_owner(layout)
    if owner is None:
        raise ProjectPrerequisiteError(
            "the artifact root is not initialized; run pathology-ai-project init"
        )
    if owner != identity.project_id:
        raise ProjectIsolationError(
            f"the artifact root belongs to project {owner!r}, not {identity.project_id!r}"
        )
    for name in ARTIFACT_DIRECTORIES:
        d = layout.root / name
        if d.exists() and not _within(d.resolve(), layout.root):
            raise ProjectIsolationError(f"artifact directory {name} resolves outside the root")


def claim(layout: ProjectLayout, identity: ProjectIdentity) -> dict[str, list[str]]:
    """Initialize the artifact root for `identity` (idempotent). Never overwrites a file."""
    owner = read_owner(layout)
    if owner is None and layout.root.exists():
        foreign = sorted(p.name for p in layout.root.iterdir() if p.name not in _FRAMEWORK_ENTRIES)
        if foreign:
            raise ProjectIsolationError(
                f"the artifact root exists, holds {foreign[:5]} and was never claimed; it is "
                "never adopted (choose an empty or new artifacts.root)"
            )
    if owner is not None and owner != identity.project_id:
        raise ProjectIsolationError(
            f"the artifact root belongs to project {owner!r}, not {identity.project_id!r}"
        )
    created: list[str] = []
    existing: list[str] = []
    for name in (OWNER_DIRECTORY, *ARTIFACT_DIRECTORIES):
        d = layout.root / name
        if d.is_symlink() and not _within(d.resolve(), layout.root):
            raise ProjectIsolationError(f"artifact directory {name} resolves outside the root")
        (existing if d.is_dir() else created).append(name)
        with storage_io("create artifact directory", d):
            d.mkdir(parents=True, exist_ok=True)
    write_once(_owner_path(layout), _owner_body(identity))
    if read_owner(layout) != identity.project_id:  # a concurrent claim by another id
        raise ProjectIsolationError("the artifact root was claimed by another project")
    return {"created": created, "existing": existing}


@contextmanager
def project_lock(layout: ProjectLayout, identity: ProjectIdentity) -> Iterator[None]:
    """One mutating command per project at a time, inside this instance only."""
    lock = ExclusiveFileLock(
        lock_path(layout.root, "project"),
        what=f"research project {identity.project_id}",
        busy=ProjectBusyError,
    )
    lock.acquire()
    try:
        yield
    finally:
        lock.release()


# --------------------------------------------------------------------------- attempts


def new_attempt_id() -> str:
    return f"pai-attempt-{secrets.token_hex(16)}"


def utc_now() -> str:
    t = time.time()
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int(t % 1 * 1e6):06d}Z"


def record_attempt(layout: ProjectLayout, attempt_id: str, phase: str, body: object) -> Path:
    """Operational record of one command execution (never part of an identity)."""
    path = layout.output("runs", "attempts", f"{attempt_id}.{phase}.json")
    write_once(path, {"attempt_id": attempt_id, "phase": phase, "pid": os.getpid(), **dict(body)})  # type: ignore[call-overload]
    return path


def write_bytes_once(path: Path, data: bytes) -> bool:
    """Create `path` with `data`, or accept identical bytes; never replace other content.
    Returns True when this call created the file."""
    with storage_io("write", path):
        path.parent.mkdir(parents=True, exist_ok=True)
        created = not path.exists() and publish_new(path, data)
    if not created and path.read_bytes() != data:
        from domain.errors import ExperimentConflictError

        raise ExperimentConflictError(f"{path.name} already holds other content; never replaced")
    return created


# --------------------------------------------------------------------------- stores


class SourceCheck:
    """Chunk observer re-checking the bound source before every commit and before the manifest
    is written (SPEC-009 Unit 005-A): a modified input is never committed or finalized."""

    def __init__(self, bound: BoundSource) -> None:
        self._bound = bound

    def before_write(self, store_id: str, index: int) -> None:
        return None

    def before_commit(self, store_id: str, index: int) -> None:
        self._bound.check()

    def committed(self, store_id: str, index: int, chunk_count: int, directory: Path) -> None:
        return None

    def before_finalize(self, store_id: str) -> None:
        self._bound.check()


class CachedStoreProvider:
    """The project's writable store root, consulted first, then read-only caches.

    A cached store is returned only if a store with the run's id exists there, its header equals
    the run's header exactly (run identity, layout and patch records) and it is finalized with
    every chunk intact. The embedding operation then re-verifies its content and requires its
    finalized manifest to equal the one this run derives. Anything else is refused, never
    repaired: the cache is opened read-only (no lock, no file created) and never modified.
    """

    def __init__(
        self, project: NumpyEmbeddingStoreProvider, caches: Sequence[NumpyEmbeddingStoreProvider]
    ) -> None:
        self._project = project
        self._caches = tuple(caches)
        self.reused_from_cache: set[str] = set()

    @property
    def format(self) -> str:
        return self._project.format

    def _cached(self, store_id: str) -> NumpyEmbeddingStoreProvider | None:
        found = [c for c in self._caches if (c.root / store_id / HEADER).exists()]
        if len(found) > 1:
            raise EmbeddingStoreIncompatibleError(f"store {store_id} exists in several caches")
        return found[0] if found else None

    def open(
        self, header: EmbeddingStoreHeader, *, recovery: RecoveryPolicy
    ) -> NumpyEmbeddingStore:
        store_id = header.store_id
        cache = None
        if not (self._project.root / store_id / HEADER).exists():
            cache = self._cached(store_id)
        if cache is None:
            return self._project.open(header, recovery=recovery)
        store = cache.open_existing(store_id)
        try:
            if to_canonical(store.header) != to_canonical(header):
                raise EmbeddingStoreIncompatibleError(
                    f"cached store {store_id} has another header; refused (the cache is never "
                    "modified)"
                )
            ins = store.inspect()
            if ins.corrupt:
                raise EmbeddingStoreCorruptError(
                    f"cached store {store_id} is corrupt; refused (the cache is never modified)"
                )
            if ins.state is not StoreState.FINALIZED:
                raise EmbeddingStoreIncompleteError(
                    f"cached store {store_id} is not finalized; refused (the cache is read-only)"
                )
        except BaseException:
            store.close()
            raise
        self.reused_from_cache.add(store_id)
        return store

    def open_existing(self, store_id: str) -> NumpyEmbeddingStore:
        if (self._project.root / store_id / HEADER).exists():
            return self._project.open_existing(store_id)
        cache = self._cached(store_id)
        if cache is None:
            raise EmbeddingStoreIncompleteError(f"no store {store_id} in the project or cache")
        return cache.open_existing(store_id)


class StaleIndexError(Exception):
    """A slide no longer derives the store its extraction index names (C-I1); turned into a
    `PROJECT_PROVENANCE` refusal by the project service."""


class IndexedStoreCheck:
    """Store provider for extraction index verification (C-I1, TASK-010-004-C).

    The run must derive exactly the store the index names for this slide, and that store must
    already be finalized and intact (in the project or a read-only cache): it is then reused
    through `CachedStoreProvider`, whose reuse path re-verifies its content and finalized
    manifest. Anything else is refused before a store is created, resumed or a patch encoded.
    """

    def __init__(self, inner: CachedStoreProvider, slide: ExtractedSlide) -> None:
        self._inner = inner
        self._slide = slide

    @property
    def format(self) -> str:
        return self._inner.format

    def open(
        self, header: EmbeddingStoreHeader, *, recovery: RecoveryPolicy
    ) -> NumpyEmbeddingStore:
        indexed = self._slide.store_id
        if header.store_id != indexed:
            raise StaleIndexError(
                f"slide {self._slide.slide_id} now derives embedding store {header.store_id}, "
                f"the index names {indexed}"
            )
        try:
            existing = self._inner.open_existing(indexed)
        except DomainError as exc:
            raise StaleIndexError(
                f"store {indexed} of slide {self._slide.slide_id}: {exc}"
            ) from None
        try:
            ins = existing.inspect()
        finally:
            existing.close()
        if ins.corrupt or ins.state is not StoreState.FINALIZED:
            raise StaleIndexError(
                f"store {indexed} of slide {self._slide.slide_id} is not finalized and intact "
                f"({ins.state.value})"
            )
        return self._inner.open(header, recovery=recovery)

    def open_existing(self, store_id: str) -> NumpyEmbeddingStore:
        return self._inner.open_existing(store_id)


def cache_candidates(cache: Path, image_ids: set[str]) -> list[str]:
    """Store ids in `cache` whose header names one of `image_ids`. Candidates only: a store is
    reused solely when a run derives exactly its header (`CachedStoreProvider`)."""
    out = []
    for header in sorted(Path(cache).glob(f"*/{HEADER}")):
        try:
            body = json.loads(header.read_text(encoding="utf-8"))["body"]
            image = body["identity"]["image_id"]
            image = image["value"] if isinstance(image, dict) else image  # ImageId
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if image in image_ids:
            out.append(header.parent.name)
    return out
