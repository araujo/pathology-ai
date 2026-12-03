"""The process-wide numerical execution context (SPEC-009 Unit 003; ADR-009B).

`NumericalContext` applies the `strict-fp32@1` policy, verifies it, attests it while it holds,
and restores the previous settings. It is the only production code that produces *enforced*
numerics (`NumericsAttestation`).

Lifecycle (spec 009-003 §3.1):

1. **Preflight.** Nothing is changed yet. The process must be clean; the device available;
   autocast disabled; for CUDA, the deterministic preflight (§6, `cuda_preflight`).
2. **Acquire.** At most one active context per process (owner pid and thread, policy, device).
   Same-thread re-entry with identical settings nests; anything else is refused.
3. **Save, apply, verify.** Every controlled setting is read through the *new* `fp32_precision`
   API, set parent→child, and read back. A mismatch or a getter error restores the saved values
   and raises; nothing runs unverified. The legacy `allow_tf32` accessors and
   `set_float32_matmul_precision` are never called.
4. **Attest and check.** `attestation()` and `check()` re-read every setting. A difference makes
   the context sticky-violated: no compliant artifact may be published after it.
5. **Release.** A final check, then restore parent→child and verify the restoration. If the
   restore fails, the process is **contaminated**: every later context, and every v1 workload
   that asks, is refused (`ProcessContaminatedError`). Callers publish artifacts only *after* a
   passing check and *before* release, so a restore failure never invalidates a published
   artifact. It contaminates the process instead.

Limits (spec §3.3): code that does not take part in the context can change a setting between
two checks. A persisting change is detected at the next check; a change reverted before it is
not. One numerical workload per process (SPEC-009 Unit 004) is the mitigation.

Fork: a child forked while a context is active is contaminated at once (it inherits altered
process-global settings it does not own).
"""

from __future__ import annotations

import contextlib
import os
import secrets
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from types import TracebackType
from typing import Any

import torch
from torch import nn

from domain.errors import (
    DeviceUnavailableError,
    NondeterministicOperationError,
    NumericalContextConflictError,
    NumericalContextRestoreError,
    NumericalPolicyError,
    NumericalPolicyViolationError,
    NumericalPreflightError,
    ProcessContaminatedError,
)
from domain.execution import (
    STRICT_FP32,
    NumericsAttestation,
    NumericsProfile,
    NumericsStatus,
)
from domain.foundation import DeviceKind, parse_device

CUBLAS_VARIABLE = "CUBLAS_WORKSPACE_CONFIG"
CUBLAS_VALUES = (":4096:8", ":16:8")
_IEEE = "ieee"
_NONDETERMINISTIC = ("deterministic implementation", "does not have a deterministic")


# --------------------------------------------------------------------------- settings


@dataclass(frozen=True)
class _Setting:
    key: str
    read: Callable[[], str]
    write: Callable[[str], None] | None  # None: verified only, never set
    target: str


def _backends() -> Any:
    return torch.backends


def _flag(value: object) -> str:
    return "true" if value is True else "false" if value is False else str(value)


def _precision(path: str) -> tuple[Callable[[], str], Callable[[str], None]]:
    parts = [p for p in path.split(".") if p]  # "" is the global level

    def owner() -> Any:
        obj: Any = torch.backends
        for p in parts:
            obj = getattr(obj, p)
        return obj

    def read() -> str:
        return str(owner().fp32_precision)

    def write(value: str) -> None:
        owner().fp32_precision = value

    return read, write


def _sdpa(name: str) -> tuple[Callable[[], str], Callable[[str], None]]:
    b = torch.backends.cuda
    getter = getattr(b, f"{name}_sdp_enabled")
    setter = getattr(b, f"enable_{name}_sdp")
    return (lambda: _flag(getter())), (lambda v: setter(v == "true"))


def _deterministic_write(enabled: str, warn_only: str) -> None:
    torch.use_deterministic_algorithms(enabled == "true", warn_only=warn_only == "true")


def _settings(kind: DeviceKind) -> list[_Setting]:
    """The controlled settings in apply order (parent before child)."""
    device_type = kind.value
    out: list[_Setting] = []
    for key, path in (
        ("fp32_precision_global", ""),
        ("cuda_matmul_fp32_precision", "cuda.matmul"),
        ("cudnn_fp32_precision", "cudnn"),
        ("cudnn_conv_fp32_precision", "cudnn.conv"),
        ("cudnn_rnn_fp32_precision", "cudnn.rnn"),
        ("mkldnn_fp32_precision", "mkldnn"),
        ("mkldnn_matmul_fp32_precision", "mkldnn.matmul"),
        ("mkldnn_conv_fp32_precision", "mkldnn.conv"),
        ("mkldnn_rnn_fp32_precision", "mkldnn.rnn"),
    ):
        read, write = _precision(path)
        out.append(_Setting(key, read, write, _IEEE))
    out.append(
        _Setting("float32_matmul_precision", torch.get_float32_matmul_precision, None, "highest")
    )
    out.append(
        _Setting(
            "deterministic_algorithms",
            lambda: _flag(torch.are_deterministic_algorithms_enabled()),
            None,  # applied together with warn_only below
            "true",
        )
    )
    out.append(
        _Setting(
            "deterministic_warn_only",
            lambda: _flag(torch.is_deterministic_algorithms_warn_only_enabled()),
            None,
            "false",
        )
    )
    out.append(
        _Setting("autocast_cpu", lambda: _flag(torch.is_autocast_enabled("cpu")), None, "false")
    )
    out.append(
        _Setting(
            "autocast_device",
            lambda: _flag(torch.is_autocast_enabled(device_type)),
            None,
            "false",
        )
    )
    for name, target in (
        ("flash", "false"),
        ("mem_efficient", "false"),
        ("cudnn", "false"),
        ("math", "true"),
    ):
        read, write = _sdpa(name)
        out.append(_Setting(f"sdpa_{name}", read, write, target))
    if kind is DeviceKind.CUDA:
        cudnn = torch.backends.cudnn
        out.append(
            _Setting(
                "cudnn_benchmark",
                lambda: _flag(cudnn.benchmark),
                lambda v: setattr(cudnn, "benchmark", v == "true"),
                "false",
            )
        )
        out.append(
            _Setting(
                "cudnn_deterministic",
                lambda: _flag(cudnn.deterministic),
                lambda v: setattr(cudnn, "deterministic", v == "true"),
                "true",
            )
        )
        out.append(
            _Setting(
                "cublas_workspace_config",
                lambda: os.environ.get(CUBLAS_VARIABLE, "unset"),
                None,
                os.environ.get(CUBLAS_VARIABLE, "unset"),  # validated by the preflight
            )
        )
    return out


def _read(settings: list[_Setting]) -> dict[str, str]:
    try:
        return {s.key: s.read() for s in settings}
    except Exception as exc:  # e.g. the legacy/new API mixing error of a getter
        raise NumericalPolicyViolationError(
            f"numerical settings cannot be read consistently: {type(exc).__name__}: {exc}"
        ) from None


def _write(settings: list[_Setting], values: dict[str, str]) -> None:
    for s in settings:
        if s.write is not None:
            s.write(values[s.key])
    _deterministic_write(values["deterministic_algorithms"], values["deterministic_warn_only"])


# --------------------------------------------------------------------------- preflight


def _cuda_module() -> Any:
    return torch.cuda


def cuda_preflight(value: str | None, *, cuda_initialized: bool, verified: str | None) -> None:
    """The deterministic CUDA preflight (spec 009-003 §6). A pure function: testable anywhere.

    Launch contract: the launcher (SPEC-009 Unit 004) sets `CUBLAS_WORKSPACE_CONFIG` before the
    worker process starts. This check cannot prove the variable existed at interpreter start.
    What it does verify:
    - the value is valid now;
    - if CUDA (and so possibly cuBLAS) was already initialized in this process, the same value
      was verified by an earlier context, before that initialization.
    Otherwise the state is unverifiable and refused.
    """
    if value not in CUBLAS_VALUES:
        raise NumericalPreflightError(
            f"{CUBLAS_VARIABLE} must be one of {', '.join(CUBLAS_VALUES)} before CUDA starts "
            f"(found {value!r}); deterministic cuBLAS cannot be guaranteed otherwise"
        )
    if cuda_initialized and verified != value:
        raise NumericalPreflightError(
            "CUDA was initialized in this process before a numerical context verified "
            f"{CUBLAS_VARIABLE}; cuBLAS handles may predate the configuration (unverifiable)"
        )


# --------------------------------------------------------------------------- registry


@dataclass
class _Activation:
    token: str
    pid: int
    thread: int
    policy: str
    device: str
    kind: DeviceKind
    settings: list[_Setting]
    saved: dict[str, str]
    applied: dict[str, str]
    depth: int = 1
    violated: str | None = None
    published: bool = False
    owners: list[int] = field(default_factory=list)


_lock = threading.Lock()
_active: _Activation | None = None
_contaminated: str | None = None
_cuda_verified: str | None = None


def _after_fork_in_child() -> None:
    global _lock, _active, _contaminated
    _lock = threading.Lock()
    if _active is not None:
        _contaminated = "forked while a numerical context was active"
        _active = None


os.register_at_fork(after_in_child=_after_fork_in_child)


def _contaminate(reason: str) -> None:
    global _contaminated
    if _contaminated is None:
        _contaminated = reason


def contamination() -> str | None:
    """Why this process may run no further workload, or None."""
    return _contaminated


def require_clean_process() -> None:
    if _contaminated is not None:
        raise ProcessContaminatedError(f"this process is contaminated: {_contaminated}")


def is_current(attestation: NumericsAttestation) -> bool:
    """True only for an attestation of the active, unviolated context of this process."""
    a = _active
    return (
        a is not None
        and a.token == attestation.token
        and a.pid == os.getpid()
        and a.violated is None
        and a.device == attestation.device
    )


class NumericalContext:
    """See the module docstring. Use as a context manager; one instance per `with` block."""

    def __init__(self, device: str, policy: str = STRICT_FP32) -> None:
        self.device = device
        self.policy = policy
        self._kind, _ = parse_device(device)
        self._entered = False

    # ---------------------------------------------------------------- enter

    def __enter__(self) -> NumericalContext:
        global _active, _cuda_verified
        if self._entered:
            raise NumericalContextConflictError("this context object is already entered")
        with _lock:
            require_clean_process()
            a = _active
            if a is not None:
                same = (
                    a.pid == os.getpid()
                    and a.thread == threading.get_ident()
                    and (a.policy, a.device) == (self.policy, self.device)
                )
                if not same:
                    raise NumericalContextConflictError(
                        f"a numerical context ({a.policy} on {a.device}) is active in this "
                        "process; another policy, device or thread may not enter"
                    )
                self._verify_locked(a)  # nesting never hides a violation
                a.depth += 1
                self._entered = True
                return self
            self._preflight()
            settings = _settings(self._kind)
            saved = _read(settings)
            targets = {s.key: s.target for s in settings}
            try:
                _write(settings, targets)
                applied = _read(settings)
            except Exception as exc:
                self._restore_or_contaminate(settings, saved, exc)
                raise NumericalPolicyError(
                    f"{self.policy} could not be applied: {type(exc).__name__}: {exc}"
                ) from exc
            wrong = sorted(k for k in targets if applied[k] != targets[k])
            if wrong:
                self._restore_or_contaminate(settings, saved, None)
                raise NumericalPolicyError(
                    f"{self.policy} did not take effect for {', '.join(wrong)}; nothing ran"
                )
            if self._kind is DeviceKind.CUDA:
                _cuda_verified = os.environ.get(CUBLAS_VARIABLE)
            _active = _Activation(
                token=secrets.token_hex(16),
                pid=os.getpid(),
                thread=threading.get_ident(),
                policy=self.policy,
                device=self.device,
                kind=self._kind,
                settings=settings,
                saved=saved,
                applied=applied,
            )
            self._entered = True
            return self

    def _preflight(self) -> None:
        if self.policy != STRICT_FP32:
            raise NumericalPolicyError(f"unsupported numerical policy {self.policy!r}")
        if not hasattr(_backends(), "fp32_precision"):
            raise NumericalPreflightError("this torch has no fp32_precision API; refused")
        if self._kind is DeviceKind.MPS and not torch.backends.mps.is_available():
            raise DeviceUnavailableError(f"device {self.device!r} is not available")
        if self._kind is DeviceKind.CUDA:
            if not torch.cuda.is_available():
                raise DeviceUnavailableError(f"device {self.device!r} is not available")
            cuda_preflight(
                os.environ.get(CUBLAS_VARIABLE),
                cuda_initialized=bool(_cuda_module().is_initialized()),
                verified=_cuda_verified,
            )
        for device_type in {"cpu", self._kind.value}:
            if torch.is_autocast_enabled(device_type):
                raise NumericalPreflightError(f"autocast is enabled for {device_type}; refused")

    # ---------------------------------------------------------------- checks

    def _owned_locked(self) -> _Activation:
        a = _active
        if not self._entered or a is None:
            raise NumericalContextConflictError("the numerical context is not active")
        if a.pid != os.getpid() or a.thread != threading.get_ident():
            raise NumericalContextConflictError("the numerical context belongs to another owner")
        return a

    def _verify_locked(self, a: _Activation) -> dict[str, str]:
        if a.violated is not None:
            raise NumericalPolicyViolationError(a.violated)
        try:
            now = _read(a.settings)
        except NumericalPolicyViolationError as exc:
            a.violated = str(exc)
            raise
        changed = sorted(k for k in a.applied if now.get(k) != a.applied[k])
        if changed:
            a.violated = (
                f"{a.policy} settings changed during protected execution: {', '.join(changed)}; "
                "no compliant artifact may be published"
            )
            raise NumericalPolicyViolationError(a.violated)
        return now

    def check(self) -> None:
        """Verify the enforced settings still hold. Call before protected work, after each
        batch or epoch, and immediately before publishing an artifact."""
        with _lock:
            self._verify_locked(self._owned_locked())

    def mark_published(self) -> None:
        """Record that an artifact was published under this context (after a passing check).

        From here on, a violation found at release does not invalidate that artifact. It
        contaminates the worker instead (spec 009-003 §3.4; G9-NUMERICS consolidation)."""
        with _lock:
            self._owned_locked().published = True

    def attestation(self) -> NumericsAttestation:
        """Enforced numerics, read back now. Refused once violated or after release."""
        with _lock:
            a = self._owned_locked()
            now = self._verify_locked(a)
            return NumericsAttestation(
                token=a.token,
                device=a.device,
                numerics=NumericsProfile(
                    STRICT_FP32, NumericsStatus.ENFORCED, tuple(sorted(now.items()))
                ),
            )

    # ---------------------------------------------------------------- exit

    def _restore_or_contaminate(
        self, settings: list[_Setting], saved: dict[str, str], cause: BaseException | None
    ) -> None:
        global _contaminated
        try:
            _write(settings, saved)
            back = _read(settings)
            bad = sorted(k for k in saved if back[k] != saved[k])
        except Exception as exc:
            bad = [f"{type(exc).__name__}: {exc}"]
        if bad:
            _contaminate(f"numerical settings could not be restored ({', '.join(bad)})")
            error = NumericalContextRestoreError(str(_contaminated))
            if cause is not None:
                raise error from cause
            raise error

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        global _active
        with _lock:
            a = self._owned_locked()
            self._entered = False
            if a.depth > 1:
                a.depth -= 1
                return
            violation: NumericalPolicyViolationError | None = None
            try:
                self._verify_locked(a)
            except NumericalPolicyViolationError as v:
                violation = v
                if a.published:
                    # The artifact was validated (a check passed immediately before its
                    # publication; nothing was computed afterwards), but non-participating code
                    # changed the settings later: the worker is no longer trustworthy.
                    _contaminate(f"settings changed after publication: {v}")
            _active = None
            try:
                self._restore_or_contaminate(a.settings, a.saved, exc)
            except NumericalContextRestoreError as restore:
                if exc is not None:
                    exc.add_note(f"numerical restore failed afterwards: {restore}")
                    return  # the original exception propagates; the process is contaminated
                raise
        if violation is not None and exc is None:
            raise violation


# --------------------------------------------------------------------------- tensors


def verify_module(module: nn.Module, device: torch.device) -> None:
    """Strict FP32 for a module: floating parameters and buffers must be float32 and on
    `device`. Integer and boolean tensors (indices, masks, counters) are legitimate."""
    for name, t in [*module.named_parameters(), *module.named_buffers()]:
        if t.is_floating_point() and t.dtype != torch.float32:
            raise NumericalPolicyError(f"{name} is {t.dtype}; {STRICT_FP32} needs float32")
        if t.device.type != device.type:
            raise NumericalPolicyError(f"{name} is on {t.device}, not {device}")


def verify_tensor(name: str, t: torch.Tensor) -> None:
    if t.is_floating_point() and t.dtype != torch.float32:
        raise NumericalPolicyError(f"{name} is {t.dtype}; {STRICT_FP32} needs float32")


@contextlib.contextmanager
def deterministic_operations() -> Iterator[None]:
    """Turn torch's missing-deterministic-kernel errors into a typed failure (no fallback)."""
    try:
        yield
    except RuntimeError as exc:
        if any(marker in str(exc) for marker in _NONDETERMINISTIC):
            raise NondeterministicOperationError(str(exc).splitlines()[0]) from exc
        raise


class NumericalContexts:
    """The production `NumericalContextProvider` (wired by the composition root)."""

    def context(self, device: str, policy: str) -> NumericalContext:
        return NumericalContext(device, policy)

    def require_clean_process(self) -> None:
        require_clean_process()
