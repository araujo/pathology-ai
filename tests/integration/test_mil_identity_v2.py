"""SPEC-009 Unit 002: v2 MIL experiments (synthetic cohorts, CPU training).

Equivalent workers derive one experiment identity, so the Unit 001 claim detects duplicates.
CUDA is refused before any training, and real multi-GPU training is BLOCKED BY HARDWARE.
CPU workers that differ only in placement stand in for equivalent GPU workers in the
identity-and-claim path.
"""

from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from application.mil_dataset import MILDatasetService
from application.mil_training import MILTrainingService
from bootstrap import build_mil_architectures
from domain.errors import (
    EmbeddingCompatibilityError,
    ExecutionProfileUnqualifiedError,
    ExperimentBusyError,
    ModelInputContractError,
)
from domain.execution import ProvenanceOutcome
from domain.ids import DatasetId, Version
from domain.mil import EXACT, EXACT_V2, Partition
from domain.mil_training import CheckpointDescriptorV2, ExperimentSpecV2
from infrastructure.embedding_store import NumpyEmbeddingStoreProvider
from infrastructure.locking import LOCKS
from infrastructure.mil_artifacts import DirectoryCheckpointStore
from infrastructure.mil_bags import NumpyBagSource
from plugins.mil import ATTENTION_MIL
from plugins.mil.batching import NumpyBatchBuilder
from tests.execution_support import FakeObserver, make_profile, write_bag_v2
from tests.mil_support import ATTENTION_HP, BINARY, Cohort, cohort, split_of, training_config


@pytest.fixture(scope="module")
def v2(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Any, Path]:
    root = tmp_path_factory.mktemp("v2")
    c = cohort(root / "v1", BINARY, groups_per_class=4, seed=1)
    provider = NumpyEmbeddingStoreProvider(root / "v2")
    profile = make_profile("cpu", ())  # bags from a numpy-only encoder
    stores = {s.slide_id: write_bag_v2(provider, s.slide_id, s.rows, profile) for s in c.slides}
    labels = Cohort(c.task, c.slides, stores, root / "v2").labels()
    dataset = MILDatasetService(NumpyBagSource([root / "v2"])).build(
        dataset_id=DatasetId("synthetic-mil-v2"),
        version=Version("1"),
        task=BINARY,
        policy=EXACT_V2,
        labels=labels,
        stores=stores,
    )
    return dataset, split_of(dataset), root


def _service(root: Path, observer: Any, checkpoints: str = "ck") -> MILTrainingService:
    return MILTrainingService(
        bags=NumpyBagSource([root / "v2"]),
        batches=NumpyBatchBuilder(),
        architectures=build_mil_architectures(),
        checkpoints=DirectoryCheckpointStore(root / checkpoints),
        observer=observer,
    )


def _experiment(svc: MILTrainingService, d: Any, s: Any, device: str = "cpu") -> ExperimentSpecV2:
    return svc.experiment(
        name="synthetic-v2",
        dataset=d,
        split=s,
        architecture=ATTENTION_MIL,
        hyperparameters=ATTENTION_HP,
        training=training_config(epochs=2, device=device),
        identity_version=2,
    )


def test_equivalent_workers_derive_one_identity_and_the_claim_dedups(
    v2: tuple[Any, Any, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    d, s, root = v2
    a = _service(root, FakeObserver(hostname="node-a", worker_id="a"), "dedup")
    b = _service(root, FakeObserver(hostname="node-b", worker_id="b"), "dedup")
    ea, eb = _experiment(a, d, s), _experiment(b, d, s)
    assert ea == eb and ea.identity == eb.identity
    training, proceed = threading.Event(), threading.Event()
    real = MILTrainingService._train_claimed

    def gated(self: Any, *args: Any) -> Any:
        training.set()
        assert proceed.wait(60)
        return real(self, *args)

    monkeypatch.setattr(MILTrainingService, "_train_claimed", gated)
    result: dict[str, Any] = {}
    t = threading.Thread(target=lambda: result.update(out=a.train(ea, d, s)))
    t.start()
    assert training.wait(60)
    with pytest.raises(ExperimentBusyError):
        b.train(eb, d, s)
    proceed.set()
    t.join(120)
    out_a = result["out"]
    assert isinstance(out_a.checkpoint, CheckpointDescriptorV2) and not out_a.reused
    out_b = b.train(eb, d, s)
    assert out_b.reused and out_b.checkpoint.checkpoint_id == out_a.checkpoint.checkpoint_id
    assert out_a.placement is not None and out_b.placement is not None
    assert (out_a.placement.hostname, out_b.placement.hostname) == ("node-a", "node-b")
    records = DirectoryCheckpointStore(root / "dedup").provenance(ea.identity)
    assert sorted((r.outcome, r.placement.worker_id, r.error_code) for r in records) == sorted(
        [
            (ProvenanceOutcome.TRAINED, "a", None),
            (ProvenanceOutcome.FAILED, "b", "EXPERIMENT_BUSY"),
            (ProvenanceOutcome.REUSED, "b", None),
        ]
    )
    names = sorted(p.name for p in (root / "dedup" / ea.identity).iterdir())
    assert names == ["checkpoint.json", "weights.bin"]  # no provenance inside the artifact


def test_different_profiles_derive_different_identities(v2: tuple[Any, Any, Path]) -> None:
    d, s, root = v2
    base = _experiment(_service(root, FakeObserver()), d, s)
    other = _experiment(_service(root, FakeObserver({"accelerator_model": "Other CPU"})), d, s)
    assert base.identity != other.identity


def test_training_refuses_a_placement_with_another_profile(v2: tuple[Any, Any, Path]) -> None:
    d, s, root = v2
    declared = _experiment(_service(root, FakeObserver()), d, s)
    elsewhere = _service(root, FakeObserver({"accelerator_model": "Other CPU"}), "mismatch")
    with pytest.raises(EmbeddingCompatibilityError, match="accelerator_model"):
        elsewhere.train(declared, d, s)
    assert not (root / "mismatch").exists()  # refused before the claim: nothing written
    with pytest.raises(ModelInputContractError, match="not a cpu device"):
        _service(root, FakeObserver()).train(declared, d, s, placement="mps")


def test_cuda_is_refused_before_observation_claim_or_training(v2: tuple[Any, Any, Path]) -> None:
    d, s, root = v2
    observer = FakeObserver()
    svc = _service(root, observer, "cuda")
    with pytest.raises(ExecutionProfileUnqualifiedError, match="Unit 003"):
        _experiment(svc, d, s, device="cuda")
    assert observer.calls == []
    cpu = _experiment(svc, d, s)
    forged = replace(
        cpu, training=replace(cpu.training, device="cuda"), execution_profile=make_profile("cuda")
    )
    with pytest.raises(ExecutionProfileUnqualifiedError):
        svc.train(forged, d, s, placement="cuda:1")
    assert not (root / "cuda" / LOCKS).exists()  # no claim was taken


def test_v1_and_v2_experiments_never_cross_dataset_versions(v2: tuple[Any, Any, Path]) -> None:
    d, s, root = v2
    svc = _service(root, FakeObserver())
    with pytest.raises(EmbeddingCompatibilityError, match="never mixed"):
        svc.experiment(
            name="x",
            dataset=d,
            split=s,
            architecture=ATTENTION_MIL,
            hyperparameters=ATTENTION_HP,
            training=training_config(epochs=2),
        )  # default identity version 1 on an exact@2 dataset
    v1 = cohort(root / "v1only", BINARY, groups_per_class=4, seed=1)
    d1 = v1.dataset(policy=EXACT)
    with pytest.raises(EmbeddingCompatibilityError, match="never mixed"):
        _experiment(svc, d1, split_of(d1))


def test_v2_checkpoints_evaluate_on_cpu_with_profile_notes(v2: tuple[Any, Any, Path]) -> None:
    d, s, root = v2
    svc = _service(root, FakeObserver(), "eval")
    exp = _experiment(svc, d, s)
    svc.train(exp, d, s)
    same = svc.evaluate(exp.identity, d, s, Partition.TEST)
    assert not any("differs from the training profile" in n for n in same.predictions.limitations)
    other = _service(root, FakeObserver({"accelerator_model": "Other CPU"}), "eval")
    differs = other.evaluate(exp.identity, d, s, Partition.TEST)
    assert any("accelerator_model" in n for n in differs.predictions.limitations)
    # the note is the only difference: the predictions themselves are identical
    assert differs.predictions.predictions == same.predictions.predictions


def test_v2_requires_an_observer(v2: tuple[Any, Any, Path]) -> None:
    d, s, root = v2
    from domain.errors import ExecutionUnsupportedError

    with pytest.raises(ExecutionUnsupportedError, match="observer"):
        _experiment(_service(root, None), d, s)
