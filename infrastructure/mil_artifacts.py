"""Durable MIL artifacts (SPEC-007 §6, §10, §11): JSON documents and pickle-free checkpoints.

Documents (dataset, split and prediction manifests) are written once as
`{"body": canonical, "digest": sha256(body)}`. Reading re-derives the digest and rebuilds the
domain object, which must re-digest to the same value. Rewriting a path with different content
raises `EXPERIMENT_CONFLICT`: scientific artifacts are never silently replaced.

A checkpoint is a directory `<root>/<experiment_identity>/`:

    weights.bin      tensors as raw little-endian C-ordered bytes, concatenated by name
    checkpoint.json  the `CheckpointDescriptor` (tensor index with per-tensor SHA-256, the
                     whole-file SHA-256, experiment, history); written last, so it marks completion

No pickle is ever written or read. Loading re-hashes the weights before any tensor is returned.
A complete checkpoint is reused only if it is identical; otherwise it is refused.

**Concurrency (SPEC-009 Unit 001)**
- Training claims its experiment: an exclusive, fail-fast lock on
  `<root>/.locks/<experiment_identity>.lock`, taken before the checkpoint lookup and held through
  publication. A second claim, in this process or another, gets `ExperimentBusyError`. See
  `infrastructure.locking` for the lock lifecycle and the supported process-start methods.
- Publication happens under the claim:
  1. The checkpoint is written into a private staging directory,
     `<root>/.staging/<identity>.<pid>.<token>/`.
  2. Both files and the staging directory are synced.
  3. The staged copy is re-read and verified (descriptor digest, whole-file and per-tensor
     SHA-256).
  4. Only then is it renamed to `<root>/<identity>/`, and the staging root and `<root>` are
     synced.
- Readers therefore see either no checkpoint or a complete, verified one. The rename gives
  atomic visibility. The sync order is designed for durability across power loss, but only
  recovery from a process crash is tested (SPEC-009 R-3).
- An existing complete checkpoint is never replaced.
- A partial directory (no `checkpoint.json`, for example one left by code from before SPEC-009)
  is preserved untouched. It raises `CheckpointIntegrityError`, and recovering it requires
  explicit authorization.
- Abandoned staging directories of an identity are removed only by the holder of that identity's
  claim.

**Documents** (`write_once`) are published with `link` (create-if-absent, never replace): either a
complete document appears, or an existing identical one is accepted.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import secrets
import shutil
from collections.abc import Iterator
from pathlib import Path

from domain.errors import (
    CheckpointIncompatibleError,
    CheckpointIntegrityError,
    CheckpointMissingError,
    DomainError,
    ExperimentBusyError,
    ExperimentConflictError,
    MILDatasetError,
)
from domain.execution import ExecutionProvenance
from domain.hashing import digest, to_canonical
from domain.mil import MILDatasetManifest, SplitManifest
from domain.mil_training import (
    MIL_CHECKPOINT_SCHEMA,
    MIL_CHECKPOINT_SCHEMA_V2,
    AnyCheckpointDescriptor,
    CheckpointDescriptor,
    CheckpointDescriptorV2,
    PredictionManifest,
    TensorEntry,
    index_tensors,
)
from infrastructure import provenance_log
from infrastructure.canonical import DecodeError, decode
from infrastructure.durable import (
    TEMPORARY,
    fsync_path,
    publish_new,
    replace_atomically,
    storage_io,
    write_new,
)
from infrastructure.locking import ExclusiveFileLock, lock_path
from ports import ModelTensor

WEIGHTS, DESCRIPTOR = "weights.bin", "checkpoint.json"
STAGING = ".staging"
_EXPERIMENT_ID = re.compile(r"^pai-milexp-[0-9a-f]{32}$")
# Names a checkpoint directory may hold while it is incomplete (interrupted writes).
_PARTIAL = frozenset({WEIGHTS, DESCRIPTOR})


def _document(body: object) -> bytes:
    canonical = to_canonical(body)
    doc = {"body": canonical, "digest": digest(canonical)}
    return (json.dumps(doc, sort_keys=True, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def _atomic_write(path: Path, data: bytes) -> None:
    """Create or replace `path` atomically (private unique temporary, synced, renamed)."""
    with storage_io("write", path):
        path.parent.mkdir(parents=True, exist_ok=True)
        replace_atomically(path, data)


def read_document[T](cls: type[T], path: Path, error: type[DomainError]) -> T:
    """Rebuild a domain object; any unreadable, edited or non-round-tripping document fails."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        body = doc["body"]
        ok = doc["digest"] == digest(body)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise error(f"{Path(path).name} is unreadable: {exc}") from None
    if not ok:
        raise error(f"{Path(path).name} fails its integrity digest")
    try:
        value = decode(cls, body)
    except DomainError:
        raise
    except (DecodeError, TypeError, ValueError) as exc:
        raise error(f"{Path(path).name} does not describe a {cls.__name__}: {exc}") from None
    if digest(value) != digest(body):
        raise error(f"{Path(path).name} does not round-trip to its digest")
    return value


def _accept_existing(path: Path, value: object) -> None:
    try:
        existing = json.loads(path.read_text(encoding="utf-8")).get("body")
    except (OSError, ValueError, AttributeError):
        existing = None
    if existing is not None and digest(existing) == digest(value):
        return
    raise ExperimentConflictError(
        f"{path.name} already holds another artifact; it is never overwritten"
    )


def write_once(path: Path, value: object) -> None:
    """Write `value`, or accept an identical existing document; never replace another one.

    Publication uses `link`, so of two concurrent writers exactly one creates the file. The
    other then compares it: if it is identical it is accepted, otherwise
    `ExperimentConflictError` is raised.
    """
    path = Path(path)
    if path.exists():
        _accept_existing(path, value)
        return
    data = _document(value)
    with storage_io("write", path):
        path.parent.mkdir(parents=True, exist_ok=True)
        created = publish_new(path, data)
    if not created:
        _accept_existing(path, value)


def read_dataset(path: Path) -> MILDatasetManifest:
    return read_document(MILDatasetManifest, path, MILDatasetError)


def read_split(path: Path) -> SplitManifest:
    from domain.errors import SplitError

    return read_document(SplitManifest, path, SplitError)


def read_predictions(path: Path) -> PredictionManifest:
    from domain.errors import InvalidManifestError

    return read_document(PredictionManifest, path, InvalidManifestError)


# --------------------------------------------------------------------------- checkpoints


def tensor_index(tensors: tuple[ModelTensor, ...]) -> tuple[tuple[TensorEntry, ...], str, int]:
    return index_tensors([(t.name, t.dtype, t.shape, t.data) for t in tensors])


class DirectoryCheckpointStore:
    """Checkpoints below one root directory, one subdirectory per experiment identity."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)
        self._claims: dict[str, ExclusiveFileLock] = {}

    @property
    def root(self) -> Path:
        return self._root

    def record_provenance(self, record: ExecutionProvenance) -> str:
        """Append one execution record under `<root>/.provenance/<experiment identity>/`."""
        return str(provenance_log.record(self._root, record))

    def provenance(self, artifact_identity: str) -> tuple[ExecutionProvenance, ...]:
        return provenance_log.read_all(self._root, artifact_identity)

    @contextlib.contextmanager
    def claim(self, experiment_identity: str) -> Iterator[None]:
        """Exclusive claim on one experiment, held for the `with` block. Fail fast.

        Under the claim, abandoned staging of this identity is removed, and the target must be
        absent or complete. A partial target is preserved, and `CheckpointIntegrityError` is
        raised.
        """
        directory = self._dir(experiment_identity)
        if experiment_identity in self._claims:
            raise ExperimentBusyError(f"experiment {experiment_identity} is already claimed here")
        lock = ExclusiveFileLock(
            lock_path(self._root, experiment_identity),
            what=f"experiment {experiment_identity}",
            busy=ExperimentBusyError,
        )
        lock.acquire()
        self._claims[experiment_identity] = lock
        try:
            with storage_io("clean up staging of", directory):
                self._remove_abandoned_staging(experiment_identity)
            self._require_publishable(directory)
            yield
        finally:
            del self._claims[experiment_identity]
            lock.release()

    def _held_claim(self, experiment_identity: str) -> ExclusiveFileLock | None:
        lock = self._claims.get(experiment_identity)
        if lock is not None:
            lock.require_owner()
        return lock

    def _remove_abandoned_staging(self, experiment_identity: str) -> None:
        staging = self._root / STAGING
        if not staging.is_dir():
            return
        pattern = re.compile(rf"^{re.escape(experiment_identity)}\.\d+\.[0-9a-f]{{16}}$")
        removed = False
        for path in staging.iterdir():
            if pattern.fullmatch(path.name) and path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
                removed = True
        if removed:
            fsync_path(staging)

    def _require_publishable(self, directory: Path) -> None:
        """The target is absent or holds `checkpoint.json`. Anything else is preserved."""
        if not directory.exists() or (directory / DESCRIPTOR).exists():
            return
        names = sorted(p.name for p in directory.iterdir())
        unrelated = [n for n in names if n not in _PARTIAL and not TEMPORARY.fullmatch(n)]
        if unrelated:
            raise ExperimentConflictError(f"{directory.name} holds unrelated files {unrelated}")
        raise CheckpointIntegrityError(
            f"{directory.name} holds an incomplete checkpoint {names} (no {DESCRIPTOR}); it is "
            "preserved as found and never replaced or repaired. Recovery requires explicit "
            "authorization"
        )

    def _dir(self, experiment_identity: str) -> Path:
        if not _EXPERIMENT_ID.fullmatch(experiment_identity):
            raise CheckpointMissingError(f"invalid experiment identity {experiment_identity!r}")
        return self._root / experiment_identity

    def _descriptor(self, directory: Path) -> AnyCheckpointDescriptor:
        """Version dispatch (SPEC-009 Unit 002): `schema_version` selects the descriptor type.
        `mil-checkpoint/1` and `/2` are read by their own types; anything else is refused."""
        path = directory / DESCRIPTOR
        try:
            schema = json.loads(path.read_text(encoding="utf-8"))["body"]["schema_version"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise CheckpointIntegrityError(f"{DESCRIPTOR} is unreadable: {exc}") from None
        cls: type[CheckpointDescriptor] | type[CheckpointDescriptorV2]
        if schema == MIL_CHECKPOINT_SCHEMA:
            cls = CheckpointDescriptor
        elif schema == MIL_CHECKPOINT_SCHEMA_V2:
            cls = CheckpointDescriptorV2
        else:
            raise CheckpointIncompatibleError(f"unsupported checkpoint schema {schema!r}")
        try:
            return read_document(cls, path, CheckpointIntegrityError)
        except (CheckpointIncompatibleError, CheckpointIntegrityError):
            raise
        except DomainError as exc:  # a constructor rejected the content
            raise CheckpointIntegrityError(f"{DESCRIPTOR}: {exc}") from None

    def _verified(
        self, directory: Path, descriptor: AnyCheckpointDescriptor, name: str | None = None
    ) -> tuple[ModelTensor, ...]:
        if descriptor.experiment_identity != (name or directory.name):
            raise CheckpointIntegrityError("the checkpoint belongs to another experiment directory")
        try:
            data = (directory / WEIGHTS).read_bytes()
        except OSError as exc:
            raise CheckpointIntegrityError(f"{WEIGHTS} is unreadable: {exc}") from None
        if len(data) != descriptor.weights_bytes:
            raise CheckpointIntegrityError(
                f"{WEIGHTS} holds {len(data)} bytes, the descriptor declares "
                f"{descriptor.weights_bytes}"
            )
        if hashlib.sha256(data).hexdigest() != descriptor.weights_sha256:
            raise CheckpointIntegrityError(f"{WEIGHTS} fails its SHA-256")
        out = []
        for t in descriptor.tensors:
            chunk = data[t.offset : t.offset + t.nbytes]
            if hashlib.sha256(chunk).hexdigest() != t.sha256:
                raise CheckpointIntegrityError(f"tensor {t.name} fails its SHA-256")
            out.append(ModelTensor(t.name, t.dtype, t.shape, chunk))
        return tuple(out)

    def find(self, experiment_identity: str) -> AnyCheckpointDescriptor | None:
        directory = self._dir(experiment_identity)
        if not (directory / DESCRIPTOR).exists():
            return None
        descriptor = self._descriptor(directory)
        self._verified(directory, descriptor)
        return descriptor

    def load(
        self, experiment_identity: str
    ) -> tuple[AnyCheckpointDescriptor, tuple[ModelTensor, ...]]:
        directory = self._dir(experiment_identity)
        if not (directory / DESCRIPTOR).exists():
            raise CheckpointMissingError(f"no complete checkpoint for {experiment_identity}")
        descriptor = self._descriptor(directory)
        return descriptor, self._verified(directory, descriptor)

    def load_path(self, directory: Path) -> tuple[AnyCheckpointDescriptor, tuple[ModelTensor, ...]]:
        """Load a checkpoint directory given explicitly (e.g. on the command line)."""
        directory = Path(directory)
        if not (directory / DESCRIPTOR).exists():
            raise CheckpointMissingError(f"{directory.name} holds no complete checkpoint")
        descriptor = self._descriptor(directory)
        return descriptor, self._verified(directory, descriptor)

    def save(self, descriptor: AnyCheckpointDescriptor, tensors: tuple[ModelTensor, ...]) -> None:
        entries, sha, size = tensor_index(tensors)
        if (entries, sha, size) != (
            descriptor.tensors,
            descriptor.weights_sha256,
            descriptor.weights_bytes,
        ):
            raise CheckpointIntegrityError("the descriptor does not index these tensors")
        identity = descriptor.experiment_identity
        directory = self._dir(identity)
        held = self._held_claim(identity)
        with contextlib.nullcontext() if held is not None else self.claim(identity):
            self._save_claimed(directory, descriptor, tensors)

    def _save_claimed(
        self,
        directory: Path,
        descriptor: AnyCheckpointDescriptor,
        tensors: tuple[ModelTensor, ...],
    ) -> None:
        if (directory / DESCRIPTOR).exists():
            existing = self._descriptor(directory)
            if existing.digest == descriptor.digest:
                self._verified(directory, existing)
                return  # already saved, identically
            raise ExperimentConflictError(
                f"{directory.name} already holds a checkpoint of this experiment with other "
                "results (checkpoint "
                f"{existing.checkpoint_id} vs {descriptor.checkpoint_id}); it is never overwritten"
            )
        self._require_publishable(directory)
        payload = b"".join(t.data for t in sorted(tensors, key=lambda t: t.name))
        with storage_io("publish checkpoint", directory):
            self._publish(directory, descriptor, payload)

    def _publish(
        self, directory: Path, descriptor: AnyCheckpointDescriptor, payload: bytes
    ) -> None:
        """Stage privately, sync, verify the staged copy, then rename into place."""
        staging_root = self._root / STAGING
        staging_root.mkdir(parents=True, exist_ok=True)
        stage = staging_root / f"{directory.name}.{os.getpid()}.{secrets.token_hex(8)}"
        os.mkdir(stage)
        write_new(stage / WEIGHTS, payload)
        write_new(stage / DESCRIPTOR, _document(descriptor))
        fsync_path(stage)
        staged = self._descriptor(stage)  # re-read: what would be published
        if staged.digest != descriptor.digest:
            raise CheckpointIntegrityError("the staged descriptor differs from the one written")
        self._verified(stage, staged, name=directory.name)
        if directory.exists():  # cannot happen under the claim; never replace anything
            raise ExperimentConflictError(f"{directory.name} appeared during publication")
        os.rename(stage, directory)
        fsync_path(staging_root)
        fsync_path(self._root)
