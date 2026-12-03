"""SPEC-009 Unit 003: MIL RNG isolation (R1–R5), readiness probe P3 promoted.

v2 models (`isolated_rng=True`) own their CPU and selected-device generator states. v1 is
unchanged (Q-N4); its MPS behaviour is pinned here as a characterization of a known defect.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="optional extra pathology-ai[embedding]")

from bootstrap import build_mil_architectures  # noqa: E402
from domain.errors import ModelInferenceError  # noqa: E402
from domain.mil import BagSelection  # noqa: E402
from domain.mil_training import LossKind  # noqa: E402
from plugins.mil import ATTENTION_MIL  # noqa: E402
from ports import MILBatch  # noqa: E402
from tests.mil_support import ATTENTION_HP, BINARY, training_config  # noqa: E402

MPS = torch.backends.mps.is_available()
DEVICES = ["cpu"] + (["mps"] if MPS else [])
X = np.random.default_rng(0).standard_normal((4, 12, 16)).astype(np.float32)
BATCH = MILBatch(
    tuple(f"s{i}" for i in range(4)),
    X,
    np.ones((4, 12), bool),
    tuple(BagSelection(f"s{i}", 12, tuple(range(12)), "all", 0, None) for i in range(4)),
    (0, 1, 0, 1),
    0,
)


def _model(device: str, isolated: bool = True) -> Any:
    f = build_mil_architectures().resolve(ATTENTION_MIL)
    spec = f.descriptor.spec(16, BINARY, ATTENTION_HP + (("dropout", 0.5),))
    return f.create(
        spec,
        loss=LossKind.BCE_WITH_LOGITS,
        seed=13,
        training=training_config(device=device),
        device=device,
        isolated_rng=isolated,
    )


def _weights(m: Any) -> str:
    return hashlib.sha256(b"".join(t.data for t in m.state())).hexdigest()


def _solo(device: str, isolated: bool = True, steps: int = 5) -> str:
    m = _model(device, isolated)
    for _ in range(steps):
        m.train_batch(BATCH)
    return _weights(m)


def _states(device: str) -> tuple[Any, ...]:
    cpu = torch.get_rng_state().clone()
    mps = torch.mps.get_rng_state().clone() if MPS else None
    return cpu, mps


def _same(a: tuple[Any, ...], b: tuple[Any, ...]) -> bool:
    return all((x is None and y is None) or torch.equal(x, y) for x, y in zip(a, b, strict=True))


# --------------------------------------------------------------------------- R1 / R2


@pytest.mark.parametrize("device", DEVICES)
def test_v2_training_is_isolated_from_interleaved_models_and_unrelated_draws(device: str) -> None:
    reference = _solo(device)
    assert _solo(device) == reference
    a, b = _model(device), _model(device)
    for _ in range(5):
        a.train_batch(BATCH)
        b.train_batch(BATCH)  # a second model shares the process generators
    assert _weights(a) == reference
    m = _model(device)
    for _ in range(5):
        m.train_batch(BATCH)
        torch.rand(100)  # unrelated CPU draws
        if device != "cpu":
            torch.rand(100, device=device)  # unrelated device draws
    assert _weights(m) == reference


# --------------------------------------------------------------------------- R3


@pytest.mark.parametrize("device", DEVICES)
def test_external_generator_states_are_preserved(device: str) -> None:
    torch.manual_seed(1234)  # the test owns the process generators here
    if MPS:
        torch.mps.manual_seed(5678)
    before = _states(device)
    m = _model(device)
    assert _same(before, _states(device))  # initialization
    m.train_batch(BATCH)
    assert _same(before, _states(device))  # a training step
    m.evaluate_batch(BATCH)
    m.predict(BATCH)
    assert _same(before, _states(device))  # evaluation and prediction draw nothing


def test_a_cpu_model_never_touches_the_accelerator_generator() -> None:
    if not MPS:
        pytest.skip("MPS not available (optional)")
    torch.mps.manual_seed(99)
    before = torch.mps.get_rng_state().clone()
    m = _model("cpu")
    m.train_batch(BATCH)
    assert torch.equal(before, torch.mps.get_rng_state())


# --------------------------------------------------------------------------- R4


@pytest.mark.parametrize("device", DEVICES)
def test_a_failed_step_restores_external_states_and_does_not_advance_the_model(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(42)
    before = _states(device)
    m = _model(device)
    m.train_batch(BATCH)
    real = m._criterion
    calls = {"n": 0}

    def failing(logits: Any, target: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("injected failure")
        return real(logits, target)

    monkeypatch.setattr(m, "_criterion", failing)
    with pytest.raises(RuntimeError, match="injected"):
        m.train_batch(BATCH)
    assert _same(before, _states(device))
    for _ in range(4):
        m.train_batch(BATCH)  # four more successful steps: five in total
    assert _weights(m) == _solo(device)  # the failed step advanced nothing


def test_non_finite_losses_still_fail_typed() -> None:
    m = _model("cpu")
    bad = MILBatch(
        BATCH.slide_ids,
        np.full_like(X, np.nan),
        BATCH.mask,
        BATCH.selections,
        BATCH.targets,
        0,
    )
    with pytest.raises(ModelInferenceError, match="non-finite"):
        m.train_batch(bad)


# --------------------------------------------------------------------------- R5 legacy


def test_v2_cpu_training_equals_v1_cpu_training() -> None:
    """The seeding is equivalent on CPU: v2 isolation changes no CPU result."""
    assert _solo("cpu", isolated=True) == _solo("cpu", isolated=False)


@pytest.mark.skipif(not MPS, reason="MPS not available (optional)")
def test_v1_mps_rng_defect_is_preserved_and_characterized() -> None:
    """Q-N4: v1 behaviour is unchanged on purpose. On MPS, v1 dropout depends on unrelated work
    (readiness P3). If this ever starts passing as 'isolated', legacy behaviour changed."""
    reference = _solo("mps", isolated=False)
    a, b = _model("mps", False), _model("mps", False)
    for _ in range(5):
        a.train_batch(BATCH)
        b.train_batch(BATCH)
    assert _weights(a) != reference
