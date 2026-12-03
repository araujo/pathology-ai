"""SPEC-009 Unit 003: the process-wide numerical context (N1–N6, P1; spec 009-003 §3, §4, §6)."""

from __future__ import annotations

import os
import threading
import warnings
from typing import Any

import pytest

torch = pytest.importorskip("torch", reason="optional extra pathology-ai[embedding]")

from domain.errors import (  # noqa: E402
    NondeterministicOperationError,
    NumericalContextConflictError,
    NumericalContextRestoreError,
    NumericalPolicyError,
    NumericalPolicyViolationError,
    NumericalPreflightError,
    ProcessContaminatedError,
)
from domain.execution import STRICT_CUDA_NUMERICS, STRICT_NUMERICS, NumericsStatus  # noqa: E402
from domain.foundation import DeviceKind  # noqa: E402
from plugins.models import numerics as N  # noqa: E402
from plugins.models.runtime_profile import RuntimeProfileObserver  # noqa: E402

MPS = torch.backends.mps.is_available()
DEVICES = ["cpu"] + (["mps"] if MPS else [])


def _snapshot() -> dict[str, str]:
    return N._read(N._settings(DeviceKind.CPU))


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Every test starts and ends in a clean, unowned process state."""
    monkeypatch.setattr(N, "_contaminated", None)
    monkeypatch.setattr(N, "_active", None)
    before = _snapshot()
    yield
    assert _snapshot() == before, "a test leaked numerical settings"


# --------------------------------------------------------------------------- N1 lifecycle


@pytest.mark.parametrize("device", DEVICES)
def test_apply_verify_attest_and_restore(device: str) -> None:
    before = _snapshot()
    with N.NumericalContext(device) as ctx:
        a = ctx.attestation()
        values = dict(a.numerics.settings)
        assert a.numerics.status is NumericsStatus.ENFORCED and set(values) == set(STRICT_NUMERICS)
        assert all(values[k] == "ieee" for k in values if k.endswith("fp32_precision"))
        assert values["float32_matmul_precision"] == "highest"
        assert (values["deterministic_algorithms"], values["deterministic_warn_only"]) == (
            "true",
            "false",
        )
        assert (values["sdpa_math"], values["sdpa_flash"], values["sdpa_mem_efficient"]) == (
            "true",
            "false",
            "false",
        )
        assert N.is_current(a)
        x = torch.randn(8, 8, device=device)
        assert torch.isfinite(x @ x).all()
    assert not N.is_current(a)
    assert _snapshot() == before


def test_settings_are_restored_after_an_exception() -> None:
    before = _snapshot()
    with pytest.raises(RuntimeError, match="boom"), N.NumericalContext("cpu"):
        raise RuntimeError("boom")
    assert _snapshot() == before and N.contamination() is None


# --------------------------------------------------------------------------- N2 ownership


def test_same_thread_same_settings_nest() -> None:
    with N.NumericalContext("cpu") as outer:
        token = outer.attestation().token
        with N.NumericalContext("cpu") as inner:
            inner.check()
            assert inner.attestation().token == token
        outer.check()  # the inner exit did not restore anything


@pytest.mark.skipif(not MPS, reason="MPS not available (optional)")
def test_a_different_device_conflicts() -> None:
    with N.NumericalContext("cpu"):
        with pytest.raises(NumericalContextConflictError):
            N.NumericalContext("mps").__enter__()


def test_another_thread_conflicts() -> None:
    errors: list[BaseException] = []

    def other() -> None:
        try:
            with N.NumericalContext("cpu"):
                pass
        except BaseException as exc:
            errors.append(exc)

    with N.NumericalContext("cpu"):
        t = threading.Thread(target=other)
        t.start()
        t.join(30)
    assert len(errors) == 1 and isinstance(errors[0], NumericalContextConflictError)


def test_unsupported_policy_and_reused_objects_are_refused() -> None:
    with pytest.raises(NumericalPolicyError, match="unsupported"):
        N.NumericalContext("cpu", "tf32@1").__enter__()
    ctx = N.NumericalContext("cpu")
    with ctx:
        with pytest.raises(NumericalContextConflictError):
            ctx.__enter__()


def test_a_forked_child_is_contaminated_and_owns_nothing() -> None:
    with N.NumericalContext("cpu"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            pid = os.fork()
        if pid == 0:  # pragma: no cover - child
            code = 1
            try:
                N.require_clean_process()
            except ProcessContaminatedError:
                try:
                    N.NumericalContext("cpu").__enter__()
                except ProcessContaminatedError:
                    code = 0
            os._exit(code)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0


# --------------------------------------------------------------------------- N3 verification


def test_a_setting_that_does_not_stick_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    real = N._settings

    def lossy(kind: DeviceKind) -> list[Any]:
        out = real(kind)
        return [
            N._Setting(s.key, s.read, lambda v: None, s.target)
            if s.key == "cudnn_conv_fp32_precision"
            else s
            for s in out
        ]

    monkeypatch.setattr(N, "_settings", lossy)
    if torch.backends.cudnn.conv.fp32_precision == "ieee":
        pytest.skip("the default already equals the target")
    with pytest.raises(NumericalPolicyError, match="cudnn_conv_fp32_precision"):
        N.NumericalContext("cpu").__enter__()
    assert N._active is None and N.contamination() is None


# --------------------------------------------------------------------------- N4 violations


@pytest.mark.parametrize(
    "tamper",
    [
        lambda: setattr(torch.backends.cudnn.conv, "fp32_precision", "tf32"),
        lambda: setattr(torch.backends.cudnn, "allow_tf32", True),  # the legacy setter
        lambda: torch.use_deterministic_algorithms(False),
        lambda: torch.backends.cuda.enable_flash_sdp(True),
    ],
    ids=["new-api", "legacy-api", "determinism", "sdpa"],
)
def test_external_changes_are_sticky_violations(tamper: Any) -> None:
    with pytest.raises(NumericalPolicyViolationError):
        with N.NumericalContext("cpu") as ctx:
            ctx.check()
            tamper()
            with pytest.raises(NumericalPolicyViolationError):
                ctx.check()
            with pytest.raises(NumericalPolicyViolationError):
                ctx.attestation()  # no attestation after a violation
            with pytest.raises(NumericalPolicyViolationError):
                ctx.check()  # sticky
    assert N.contamination() is None  # restored: the process is clean


# --------------------------------------------------------------------------- N5 autocast, dtypes


def test_autocast_is_refused_at_entry_and_detected_during_execution() -> None:
    with torch.autocast("cpu", dtype=torch.bfloat16):
        with pytest.raises(NumericalPreflightError, match="autocast"):
            N.NumericalContext("cpu").__enter__()
    with pytest.raises(NumericalPolicyViolationError, match="autocast_cpu"):
        with N.NumericalContext("cpu") as ctx:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                ctx.check()


def test_dtype_rules_allow_integer_and_boolean_tensors() -> None:
    m = torch.nn.Linear(4, 2)
    m.register_buffer("index", torch.arange(4))
    m.register_buffer("mask", torch.ones(4, dtype=torch.bool))
    N.verify_module(m, torch.device("cpu"))
    N.verify_tensor("indices", torch.arange(3))
    with pytest.raises(NumericalPolicyError, match="float64"):
        N.verify_module(torch.nn.Linear(4, 2).double(), torch.device("cpu"))
    with pytest.raises(NumericalPolicyError, match="float16"):
        N.verify_tensor("x", torch.zeros(2, dtype=torch.float16))
    if MPS:
        with pytest.raises(NumericalPolicyError, match="is on"):
            N.verify_module(torch.nn.Linear(4, 2), torch.device("mps"))


def test_missing_deterministic_kernels_fail_typed_without_fallback() -> None:
    with pytest.raises(NondeterministicOperationError):
        with N.deterministic_operations():
            raise RuntimeError("op does not have a deterministic implementation, but you set …")
    with pytest.raises(RuntimeError, match="other"):
        with N.deterministic_operations():
            raise RuntimeError("other failure")


# --------------------------------------------------------------------------- P1 CUDA preflight


@pytest.mark.parametrize("value", [None, "", ":1:1", ":4096:2", "4096:8"])
def test_cuda_preflight_requires_a_valid_cublas_workspace(value: str | None) -> None:
    with pytest.raises(NumericalPreflightError, match="CUBLAS_WORKSPACE_CONFIG"):
        N.cuda_preflight(value, cuda_initialized=False, verified=None)


def test_cuda_preflight_refuses_unverifiable_initialization_states() -> None:
    for value in N.CUBLAS_VALUES:
        N.cuda_preflight(value, cuda_initialized=False, verified=None)
        N.cuda_preflight(value, cuda_initialized=True, verified=value)  # verified before init
        with pytest.raises(NumericalPreflightError, match="unverifiable"):
            N.cuda_preflight(value, cuda_initialized=True, verified=None)
    with pytest.raises(NumericalPreflightError):
        N.cuda_preflight(":16:8", cuda_initialized=True, verified=":4096:8")  # changed


def test_strict_cuda_settings_are_defined() -> None:
    keys = {s.key for s in N._settings(DeviceKind.CUDA)}
    assert keys == set(STRICT_NUMERICS) | set(STRICT_CUDA_NUMERICS)


# --------------------------------------------------------------------------- restore failure


def test_a_failed_restore_contaminates_the_process(monkeypatch: pytest.MonkeyPatch) -> None:
    real_write = N._write
    calls = {"n": 0}

    def failing_second_write(settings: Any, values: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 2:  # the restore
            raise RuntimeError("cannot restore")
        real_write(settings, values)

    monkeypatch.setattr(N, "_write", failing_second_write)
    with pytest.raises(NumericalContextRestoreError):
        with N.NumericalContext("cpu"):
            pass
    assert N.contamination() is not None
    with pytest.raises(ProcessContaminatedError):
        N.NumericalContext("cpu").__enter__()
    with pytest.raises(ProcessContaminatedError):
        N.require_clean_process()
    monkeypatch.setattr(N, "_write", real_write)
    real_write(N._settings(DeviceKind.CPU), _baseline())  # repair the test process
    monkeypatch.setattr(N, "_contaminated", None)


def _baseline() -> dict[str, str]:
    import subprocess
    import sys

    from tests.storage_support import REPO_ROOT, child_env

    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json; from plugins.models import numerics as N; "
            "from domain.foundation import DeviceKind; "
            "print(json.dumps(N._read(N._settings(DeviceKind.CPU))))",
        ],
        cwd=REPO_ROOT,
        env=child_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    import json

    values: dict[str, str] = json.loads(out.stdout)
    return values


# --------------------------------------------------------------------------- attestations


def test_observers_accept_only_current_attestations() -> None:
    observer = RuntimeProfileObserver()
    with N.NumericalContext("cpu") as ctx:
        a = ctx.attestation()
        profile, _ = observer.observe("cpu", ("torch",), a)
        assert profile.schema_version.endswith("/2") and profile.numerics == a.numerics
        if MPS:
            with pytest.raises(NumericalPolicyError, match="another device"):
                observer.observe("mps", ("torch",), a)
    with pytest.raises(NumericalPolicyError, match="stale"):
        observer.observe("cpu", ("torch",), a)


# --------------------------------------------------------------------------- publication lifecycle


def test_a_violation_before_publication_fails_without_contaminating() -> None:
    with pytest.raises(NumericalPolicyViolationError):
        with N.NumericalContext("cpu"):
            torch.use_deterministic_algorithms(False)
    assert N.contamination() is None  # restored; nothing was published


def test_a_violation_after_publication_contaminates_the_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(NumericalPolicyViolationError):
        with N.NumericalContext("cpu") as ctx:
            ctx.check()
            ctx.mark_published()  # an artifact was published after a passing check
            torch.use_deterministic_algorithms(False)  # later interference
    assert N.contamination() is not None and "after publication" in str(N.contamination())
    with pytest.raises(ProcessContaminatedError):
        N.require_clean_process()
