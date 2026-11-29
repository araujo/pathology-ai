"""SPEC-009 Unit 001: experiment claims, staged checkpoint publication and write-once documents.

Promotes readiness probes P7-b (duplicate concurrent training) and P7-c (racing saves leaving
weights and descriptor from different writers) to regression tests.
"""

from __future__ import annotations

import errno
import os
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import infrastructure.mil_artifacts as ma
from domain.errors import (
    CheckpointIntegrityError,
    CheckpointMissingError,
    ExperimentBusyError,
    ExperimentConflictError,
    StorageIOError,
)
from infrastructure.durable import abandoned_temporaries
from infrastructure.mil_artifacts import (
    DESCRIPTOR,
    STAGING,
    WEIGHTS,
    DirectoryCheckpointStore,
    write_once,
)
from tests.contract.test_mil_checkpoints import TENSORS, _descriptor
from tests.storage_support import Holder, tree

OTHER = (TENSORS[0], replace(TENSORS[1], data=b"\x00\x00\x80?\x00\x00@@"))


def _ident() -> str:
    return _descriptor().experiment_identity


# --------------------------------------------------------------------------- claims


def test_racing_saves_end_in_one_consistent_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P7-c: A.weights, B.weights, B.descriptor, A.descriptor used to leave a checkpoint whose
    weights failed their SHA-256, with no error raised to either writer."""
    staged, proceed = threading.Event(), threading.Event()
    real = os.rename

    def gated(src: Any, dst: Any) -> None:
        if threading.current_thread().name == "A" and Path(src).parent.name == STAGING:
            staged.set()  # A has staged and verified; about to publish
            assert proceed.wait(30)
        real(src, dst)

    monkeypatch.setattr(os, "rename", gated)
    a_store, b_store = DirectoryCheckpointStore(tmp_path), DirectoryCheckpointStore(tmp_path)
    errors: list[BaseException] = []

    def save_a() -> None:
        try:
            a_store.save(_descriptor(), TENSORS)
        except BaseException as exc:
            errors.append(exc)

    a = threading.Thread(target=save_a, name="A")
    a.start()
    assert staged.wait(30)
    with pytest.raises(ExperimentBusyError):
        b_store.save(_descriptor(OTHER), OTHER)
    proceed.set()
    a.join(30)
    assert not errors
    assert b_store.load(_ident())[1] == TENSORS
    with pytest.raises(ExperimentConflictError, match="never overwritten"):
        b_store.save(_descriptor(OTHER), OTHER)  # after the claim is free: a typed conflict
    assert b_store.load(_ident())[1] == TENSORS


def test_a_claim_held_elsewhere_fails_before_the_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = DirectoryCheckpointStore(tmp_path)
    looked: list[str] = []
    monkeypatch.setattr(
        DirectoryCheckpointStore,
        "find",
        lambda self, i: looked.append(i),
    )
    with store.claim(_ident()):
        with pytest.raises(ExperimentBusyError) as info:
            DirectoryCheckpointStore(tmp_path).claim(_ident()).__enter__()
        assert info.value.code == "EXPERIMENT_BUSY"
        with pytest.raises(ExperimentBusyError):
            store.claim(_ident()).__enter__()  # not reentrant either
    with Holder("claim", tmp_path, _ident()) as holder:
        with pytest.raises(ExperimentBusyError, match="another process"):
            with store.claim(_ident()):
                store.find(_ident())
        holder.release()
    assert looked == []
    with store.claim(_ident()):
        pass


def test_duplicate_training_runs_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P7-b: two concurrent trainings of one experiment used to both train."""
    from application.mil_training import MILTrainingService
    from tests.integration.test_mil_training import _experiment, _service
    from tests.mil_support import BINARY, cohort, split_of

    c = cohort(tmp_path / "stores", BINARY, groups_per_class=4, seed=1)
    d, s = c.dataset(), split_of(c.dataset())
    first, second = _service(c.source(), tmp_path / "ck"), _service(c.source(), tmp_path / "ck")
    exp = _experiment(first, d, s, epochs=2)
    training, proceed = threading.Event(), threading.Event()
    real = MILTrainingService._train_claimed
    runs: list[str] = []

    def gated(self: Any, *args: Any) -> Any:
        runs.append(threading.current_thread().name)
        training.set()
        assert proceed.wait(60)
        return real(self, *args)

    monkeypatch.setattr(MILTrainingService, "_train_claimed", gated)
    result: dict[str, Any] = {}
    t = threading.Thread(target=lambda: result.update(out=first.train(exp, d, s)), name="first")
    t.start()
    assert training.wait(60)
    with pytest.raises(ExperimentBusyError):
        second.train(exp, d, s)
    proceed.set()
    t.join(120)
    assert runs == ["first"] and result["out"].reused is False
    again = second.train(exp, d, s)  # after release: reuse, no second training
    assert again.reused is True and runs == ["first", "MainThread"]


# --------------------------------------------------------------------------- publication


@pytest.mark.parametrize("fault", ["corrupt-staged-weights", "descriptor-write", "rename-eio"])
def test_publication_faults_never_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    from infrastructure.durable import write_new as real_write

    real_rename = os.rename

    def write(path: Path, data: bytes) -> None:
        if fault == "corrupt-staged-weights" and path.name == WEIGHTS:
            data = bytes([data[0] ^ 0x01]) + data[1:]
        if fault == "descriptor-write" and path.name == DESCRIPTOR:
            raise OSError(errno.ENOSPC, "No space left on device")
        real_write(path, data)

    def rename(src: Any, dst: Any) -> None:
        if fault == "rename-eio":
            raise OSError(errno.EIO, "Input/output error")
        real_rename(src, dst)

    monkeypatch.setattr("infrastructure.mil_artifacts.write_new", write)
    monkeypatch.setattr(os, "rename", rename)
    store = DirectoryCheckpointStore(tmp_path)
    expected = CheckpointIntegrityError if fault == "corrupt-staged-weights" else StorageIOError
    with pytest.raises(expected):
        store.save(_descriptor(), TENSORS)
    assert not (tmp_path / _ident()).exists()
    assert store.find(_ident()) is None
    assert list((tmp_path / STAGING).iterdir())  # left for the next claim to clean
    monkeypatch.undo()
    store.save(_descriptor(), TENSORS)  # the next claim removes it and publishes
    assert not list((tmp_path / STAGING).iterdir())
    assert store.load(_ident())[1] == TENSORS
    assert sorted(p.name for p in (tmp_path / _ident()).iterdir()) == [DESCRIPTOR, WEIGHTS]


def test_staging_cleanup_is_scoped_to_the_claimed_identity(tmp_path: Path) -> None:
    other = _descriptor(exp=replace(_descriptor().experiment, name="other")).experiment_identity
    staging = tmp_path / STAGING
    mine = [staging / f"{_ident()}.1.0123456789abcdef", staging / f"{_ident()}.2.fedcba9876543210"]
    theirs = staging / f"{other}.3.0123456789abcdef"
    foreign = staging / "notes"
    for p in (*mine, theirs, foreign):
        p.mkdir(parents=True)
        (p / WEIGHTS).write_bytes(b"x")
    with DirectoryCheckpointStore(tmp_path).claim(_ident()):
        pass
    assert not any(p.exists() for p in mine)
    assert theirs.exists() and foreign.exists()


def test_corrupt_complete_checkpoints_are_preserved_and_refused(tmp_path: Path) -> None:
    store = DirectoryCheckpointStore(tmp_path)
    store.save(_descriptor(), TENSORS)
    weights = tmp_path / _ident() / WEIGHTS
    raw = bytearray(weights.read_bytes())
    raw[0] ^= 0x01
    weights.write_bytes(bytes(raw))
    before = tree(tmp_path / _ident())
    with pytest.raises(CheckpointIntegrityError):
        store.find(_ident())
    with pytest.raises(CheckpointIntegrityError):
        store.save(_descriptor(), TENSORS)
    with pytest.raises(CheckpointIntegrityError):
        with store.claim(_ident()):
            store.find(_ident())
    assert tree(tmp_path / _ident()) == before


def test_partial_checkpoints_are_preserved_and_refused(tmp_path: Path) -> None:
    """Review decision Q3: never moved, deleted, replaced or repaired."""
    directory = tmp_path / _ident()
    directory.mkdir()
    (directory / WEIGHTS).write_bytes(b"partial")
    (directory / f".{DESCRIPTOR}.tmp").write_bytes(b"{torn")  # fixed name, pre-SPEC-009
    before = tree(directory)
    store = DirectoryCheckpointStore(tmp_path)
    assert store.find(_ident()) is None
    with pytest.raises(CheckpointMissingError):
        store.load(_ident())
    with pytest.raises(CheckpointIntegrityError, match="explicit authorization"):
        with store.claim(_ident()):
            pass
    with pytest.raises(CheckpointIntegrityError):
        store.save(_descriptor(), TENSORS)
    assert tree(directory) == before
    assert sorted(p.name for p in tmp_path.iterdir() if not p.name.startswith(".")) == [_ident()]


def test_readers_during_publication_see_nothing_or_everything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged, proceed = threading.Event(), threading.Event()
    real = os.rename

    def gated(src: Any, dst: Any) -> None:
        staged.set()
        assert proceed.wait(30)
        real(src, dst)

    monkeypatch.setattr(os, "rename", gated)
    writer = DirectoryCheckpointStore(tmp_path)
    t = threading.Thread(target=writer.save, args=(_descriptor(), TENSORS))
    t.start()
    assert staged.wait(30)
    reader = DirectoryCheckpointStore(tmp_path)
    assert reader.find(_ident()) is None
    with pytest.raises(CheckpointMissingError):
        reader.load(_ident())
    assert not (tmp_path / _ident()).exists()
    proceed.set()
    t.join(30)
    assert reader.load(_ident())[1] == TENSORS


# --------------------------------------------------------------------------- documents


def test_write_once_race_has_one_winner_and_never_tears(tmp_path: Path) -> None:
    path = tmp_path / "docs" / "dataset.json"
    same = {"kind": "same", "n": 1}
    results: list[str] = []
    barrier = threading.Barrier(8)

    def writer(value: object) -> None:
        barrier.wait()
        try:
            write_once(path, value)
            results.append("ok")
        except ExperimentConflictError:
            results.append("conflict")

    threads = [threading.Thread(target=writer, args=(same,)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert results == ["ok"] * 8 and path.read_bytes() == ma._document(same)
    assert abandoned_temporaries(tmp_path) == []


def test_write_once_with_different_content_has_exactly_one_winner(tmp_path: Path) -> None:
    path = tmp_path / "split.json"
    results: list[Any] = []
    barrier = threading.Barrier(8)

    def writer(i: int) -> None:
        barrier.wait()
        try:
            write_once(path, {"writer": i})
            results.append(i)
        except ExperimentConflictError:
            results.append("conflict")

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    winners = [r for r in results if r != "conflict"]
    assert len(winners) == 1 and results.count("conflict") == 7
    assert path.read_bytes() == ma._document({"writer": winners[0]})
    assert abandoned_temporaries(tmp_path) == []


def test_write_once_io_failure_is_typed_and_leaves_no_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_link(src: Any, dst: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "link", no_link)
    with pytest.raises(StorageIOError) as info:
        write_once(tmp_path / "d.json", {"a": 1})
    assert info.value.errno == errno.ENOSPC
    assert not (tmp_path / "d.json").exists() and abandoned_temporaries(tmp_path) == []


def test_abandoned_document_temporaries_are_reported_not_removed(tmp_path: Path) -> None:
    left = tmp_path / ".dataset.json.4242.0123456789abcdef.tmp"
    left.write_bytes(b"{torn")
    write_once(tmp_path / "dataset.json", {"a": 1})
    assert abandoned_temporaries(tmp_path) == [left] and left.read_bytes() == b"{torn"
