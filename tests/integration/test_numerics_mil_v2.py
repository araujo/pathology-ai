"""SPEC-009 Unit 003: strict-fp32@1 MIL training (E5; Q-N4, Q-N6, Q-N7 items 3–4).

The real runtime observer and numerical context run on CPU, and on MPS if available. An
interrupted training is never continued: it restarts under the claim. Reusing a published
checkpoint is reuse, not resume.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch", reason="optional extra pathology-ai[embedding]")

from application.mil_dataset import MILDatasetService  # noqa: E402
from application.mil_training import MILTrainingService  # noqa: E402
from bootstrap import build_mil_architectures  # noqa: E402
from domain.errors import LegacyExecutionRefusedError, NumericalPolicyViolationError  # noqa: E402
from domain.execution import NumericsStatus, ProfileSource, ProvenanceOutcome  # noqa: E402
from domain.foundation import DeviceKind  # noqa: E402
from domain.ids import DatasetId, Version  # noqa: E402
from domain.mil import EXACT_V2  # noqa: E402
from infrastructure.embedding_store import NumpyEmbeddingStoreProvider  # noqa: E402
from infrastructure.mil_artifacts import DirectoryCheckpointStore  # noqa: E402
from infrastructure.mil_bags import NumpyBagSource  # noqa: E402
from plugins.mil import ATTENTION_MIL  # noqa: E402
from plugins.mil.batching import NumpyBatchBuilder  # noqa: E402
from plugins.mil.torch_models import TorchMILModel  # noqa: E402
from plugins.models import numerics as N  # noqa: E402
from plugins.models.runtime_profile import RuntimeProfileObserver  # noqa: E402
from tests.execution_support import make_profile, write_bag_v2  # noqa: E402
from tests.mil_support import ATTENTION_HP, BINARY, Cohort, cohort, split_of, training_config  # noqa: E402

MPS = torch.backends.mps.is_available()
DEVICES = ["cpu"] + (["mps"] if MPS else [])
HP = ATTENTION_HP + (("dropout", 0.25),)


@pytest.fixture(autouse=True)
def _clean_process(monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(N, "_contaminated", None)
    before = N._read(N._settings(DeviceKind.CPU))
    yield
    assert N._read(N._settings(DeviceKind.CPU)) == before and N._active is None


@pytest.fixture(scope="module")
def v2(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Any, Path]:
    root = tmp_path_factory.mktemp("strict")
    c = cohort(root / "v1", BINARY, groups_per_class=4, seed=1)
    provider = NumpyEmbeddingStoreProvider(root / "v2")
    stores = {
        s.slide_id: write_bag_v2(provider, s.slide_id, s.rows, make_profile("cpu", ()))
        for s in c.slides
    }
    labels = Cohort(c.task, c.slides, stores, root / "v2").labels()
    d = MILDatasetService(NumpyBagSource([root / "v2"])).build(
        dataset_id=DatasetId("strict-v2"),
        version=Version("1"),
        task=BINARY,
        policy=EXACT_V2,
        labels=labels,
        stores=stores,
    )
    return d, split_of(d), root


def _service(root: Path, ck: str) -> MILTrainingService:
    return MILTrainingService(
        bags=NumpyBagSource([root / "v2"]),
        batches=NumpyBatchBuilder(),
        architectures=build_mil_architectures(),
        checkpoints=DirectoryCheckpointStore(root / ck),
        observer=RuntimeProfileObserver(),
        numerics=N.NumericalContexts(),
    )


def _experiment(
    svc: MILTrainingService, d: Any, s: Any, device: str, numerics: Any = "strict-fp32@1"
) -> Any:
    return svc.experiment(
        name="strict",
        dataset=d,
        split=s,
        architecture=ATTENTION_MIL,
        hyperparameters=HP,
        training=training_config(epochs=2, device=device),
        identity_version=2,
        numerics=numerics,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_strict_training_binds_an_enforced_profile_and_is_reused(
    v2: tuple[Any, Any, Path], device: str
) -> None:
    d, s, root = v2
    svc = _service(root, f"ck-{device}")
    exp = _experiment(svc, d, s, device)
    p = exp.execution_profile
    assert p.schema_version.endswith("/2") and p.source is ProfileSource.RUNTIME
    assert p.numerics.status is NumericsStatus.ENFORCED
    out = svc.train(exp, d, s)
    assert not out.reused and any("numerics-enforced" in n for n in out.checkpoint.limitations)
    again = svc.train(exp, d, s)  # reuse of a published checkpoint, not resume
    assert again.reused and again.checkpoint.checkpoint_id == out.checkpoint.checkpoint_id
    records = svc.checkpoints.provenance(exp.identity)  # type: ignore[attr-defined]
    assert [r.outcome for r in records] == [ProvenanceOutcome.TRAINED, ProvenanceOutcome.REUSED]


def test_repeated_strict_cpu_training_is_bitwise_identical(v2: tuple[Any, Any, Path]) -> None:
    d, s, root = v2
    a = _service(root, "rep-a")
    b = _service(root, "rep-b")
    wa = a.train(_experiment(a, d, s, "cpu"), d, s).checkpoint.weights_sha256
    wb = b.train(_experiment(b, d, s, "cpu"), d, s).checkpoint.weights_sha256
    assert wa == wb


def test_observed_and_enforced_experiments_never_share_an_identity(
    v2: tuple[Any, Any, Path],
) -> None:
    d, s, root = v2
    svc = _service(root, "obs")
    assert _experiment(svc, d, s, "cpu").identity != _experiment(svc, d, s, "cpu", None).identity


def test_a_violation_during_training_publishes_nothing(
    v2: tuple[Any, Any, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    d, s, root = v2
    svc = _service(root, "violation")
    exp = _experiment(svc, d, s, "cpu")
    real = TorchMILModel.train_batch
    calls = {"n": 0}

    def tampering(self: Any, batch: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 2:
            torch.use_deterministic_algorithms(False)  # a non-participating change
        return real(self, batch)

    monkeypatch.setattr(TorchMILModel, "train_batch", tampering)
    with pytest.raises(NumericalPolicyViolationError):
        svc.train(exp, d, s)
    monkeypatch.setattr(TorchMILModel, "train_batch", real)
    assert not (root / "violation" / exp.identity).exists()  # no checkpoint was published
    (record,) = svc.checkpoints.provenance(exp.identity)  # type: ignore[attr-defined]
    assert (record.outcome, record.error_code) == (
        ProvenanceOutcome.FAILED,
        "NUMERICAL_POLICY_VIOLATION",
    )
    assert N.contamination() is None  # a violation before publication never contaminates
    out = svc.train(exp, d, s)  # restarts from the beginning (no training-state resume)
    assert not out.reused


def test_new_v1_cuda_training_is_refused(tmp_path: Path) -> None:
    from tests.integration.test_mil_training import _experiment as v1_experiment
    from tests.integration.test_mil_training import _service as v1_service

    c = cohort(tmp_path / "s", BINARY, groups_per_class=4, seed=1)
    d, s = c.dataset(), split_of(c.dataset())
    svc = v1_service(c.source(), tmp_path / "ck")
    exp = v1_experiment(svc, d, s, device="cuda")
    with pytest.raises(LegacyExecutionRefusedError, match="CUDA"):
        svc.train(exp, d, s)
    assert not (tmp_path / "ck").exists()


@pytest.mark.skipif(not MPS, reason="MPS not available (optional)")
def test_v2_mps_evaluation_returns_real_scores_and_v1_defect_is_characterized() -> None:
    """Finding F-1: on torch 2.14 MPS, v1's combined float64 conversion returns an unwritten
    buffer. v2 converts in two steps. v1 is pinned unchanged until a decision (Q-N4)."""
    from tests.unit.test_mil_rng_isolation import BATCH, _model

    for isolated, finite_nonzero in ((True, True), (False, False)):
        m = _model("mps", isolated)
        cpu = _model("cpu", isolated)
        _, out = m.evaluate_batch(BATCH)
        _, ref = cpu.evaluate_batch(BATCH)
        import numpy as np

        values = np.asarray(out.logits)
        ok = bool(np.isfinite(values).all() and np.allclose(values, ref.logits, atol=1e-5))
        assert ok is finite_nonzero


# --------------------------------------------------------------------------- F-1 and lifecycle


def test_new_v1_mps_training_is_refused_before_any_claim(tmp_path: Path) -> None:
    device = "mps"
    """F-1: v1 MIL training on MPS is refused (typed) before model creation, claim or training."""
    from tests.integration.test_mil_training import _experiment as v1_experiment
    from tests.integration.test_mil_training import _service as v1_service

    c = cohort(tmp_path / "s", BINARY, groups_per_class=4, seed=1)
    d, s = c.dataset(), split_of(c.dataset())
    svc = v1_service(c.source(), tmp_path / "ck")
    exp = v1_experiment(svc, d, s, device=device)
    with pytest.raises(LegacyExecutionRefusedError, match="F-1"):
        svc.train(exp, d, s)
    assert not (tmp_path / "ck").exists()  # no claim, lock or checkpoint
    cpu = v1_experiment(svc, d, s)  # v1 CPU training is preserved
    out = svc.train(cpu, d, s)
    assert not out.reused
    from domain.mil import Partition

    assert svc.evaluate(cpu.identity, d, s, Partition.TEST).predictions  # v1 CPU inference


def test_a_violation_after_publication_keeps_the_checkpoint_and_contaminates(
    v2: tuple[Any, Any, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    d, s, root = v2
    svc = _service(root, "post")
    exp = _experiment(svc, d, s, "cpu")
    real = DirectoryCheckpointStore.save

    def save_then_interfere(self: Any, descriptor: Any, tensors: Any) -> None:
        real(self, descriptor, tensors)
        torch.use_deterministic_algorithms(False)  # after the validated publication

    monkeypatch.setattr(DirectoryCheckpointStore, "save", save_then_interfere)
    with pytest.raises(NumericalPolicyViolationError):
        svc.train(exp, d, s)
    # Restore only the patched method: `monkeypatch.undo()` would also reset the contamination
    # flag that the autouse fixture patched.
    monkeypatch.setattr(DirectoryCheckpointStore, "save", real)
    assert svc.checkpoints.find(exp.identity) is not None  # published and verifiable
    (record,) = svc.checkpoints.provenance(exp.identity)  # type: ignore[attr-defined]
    assert (record.outcome, record.error_code, record.artifact_digest is not None) == (
        ProvenanceOutcome.CONTAMINATED,
        "NUMERICAL_POLICY_VIOLATION",
        True,
    )
    assert N.contamination() is not None
