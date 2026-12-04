"""Worker process launch, liveness and signalling (SPEC-009 Unit 004).

**Liveness is a lock, not a pid.** Every attempt has a persistent lock file
(`<run>/.locks/attempt-<id>.lock`). The supervisor locks it *before* starting the worker, passes
the locked descriptor to the worker (`pass_fds`) and relinquishes its own copy without unlocking.
The kernel releases the lock only when the worker process (and anything sharing that open file
description) has exited, including on SIGKILL. Hence:
- the attempt lock is acquirable  ⇔  no process of that attempt exists any more;
- an expired lease, a missing heartbeat or a dead supervisor prove nothing by themselves;
- pid reuse cannot make a dead worker look alive, or a stranger look like the worker.

**Signalling a pid is guarded.** Only the supervisor that spawned a worker holds its `Popen` (the
child cannot be reaped, so its pid cannot be reused). After a supervisor restart, a worker is
signalled only if its attempt lock is still held *and* the process start token (boot id and start
time) recorded at launch still matches; on Linux through a pidfd, which removes the remaining
race. If either cannot be established, nothing is signalled (fail closed).

**Launch.** `subprocess` with `exec` only: no fork of the supervisor's Python state; a new session
(so terminal signals and a supervisor crash do not kill workers); stdin closed; stdout and stderr
to the attempt's log file.
"""

from __future__ import annotations

import os
import platform
import signal
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from domain.errors import AttemptOwnershipError, DomainError
from infrastructure.locking import ExclusiveFileLock, SharedFileLock, lock_path


class AttemptAliveError(DomainError):
    """The attempt's liveness lock is held: its worker process still exists."""

    code = "ATTEMPT_ALIVE"


def attempt_lock(run_root: Path, attempt_id: str) -> ExclusiveFileLock:
    return ExclusiveFileLock(
        lock_path(run_root, f"attempt-{attempt_id}"),
        what=f"attempt {attempt_id}",
        busy=AttemptAliveError,
    )


def attempt_terminated(run_root: Path, attempt_id: str) -> bool:
    """True only if no process of the attempt exists (its liveness lock is free)."""
    lock = attempt_lock(run_root, attempt_id)
    try:
        lock.acquire()
    except AttemptAliveError:
        return False
    lock.release()
    return True


# --------------------------------------------------------------------------- process identity


def _boot_id() -> str:
    system = platform.system()
    if system == "Linux":
        try:
            return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
        except OSError:
            pass
    elif system == "Darwin":
        try:
            out = subprocess.run(
                ["/usr/sbin/sysctl", "-n", "kern.boottime"],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            ).stdout.strip()
            if out:
                return out.split("}")[0] + "}"
        except (OSError, subprocess.SubprocessError):
            pass
    raise AttemptOwnershipError("the host boot identity cannot be determined")


def start_token(pid: int) -> str | None:
    """`<boot id>/<process start time>`, or None if no process `pid` exists now.

    Raises `AttemptOwnershipError` when the platform does not allow determining it."""
    system = platform.system()
    if system == "Linux":
        try:
            raw = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise AttemptOwnershipError(f"/proc/{pid}/stat cannot be read: {exc}") from None
        fields = raw.rpartition(")")[2].split()
        if len(fields) < 20 or fields[0] == "Z":
            return None  # a zombie has exited: it holds no descriptor and does no work
        return f"{_boot_id()}/{fields[19]}"
    if system == "Darwin":
        try:
            out = subprocess.run(
                ["/bin/ps", "-o", "stat=,lstart=", "-p", str(pid)],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise AttemptOwnershipError(f"ps cannot run: {exc}") from None
        text = out.stdout.strip()
        if out.returncode != 0 or not text:
            return None
        state, _, started = text.partition(" ")
        if state.startswith("Z"):
            return None
        return f"{_boot_id()}/{' '.join(started.split())}"
    raise AttemptOwnershipError(f"process identity is not supported on {system}")


def signal_verified(pid: int, token: str, sig: int, *, group: bool = False) -> bool:
    """Send `sig` to `pid` (or its process group) only if it is still the process that was
    launched (same start token). False if it is gone or is another process."""
    pidfd_open = getattr(os, "pidfd_open", None)  # Linux only
    if pidfd_open is not None:
        try:
            fd = pidfd_open(pid)
        except ProcessLookupError:
            return False
        try:
            if start_token(pid) != token:
                return False
            if group:
                os.killpg(pid, sig)  # the worker leads its own session and process group
            else:
                getattr(signal, "pidfd_send_signal")(fd, sig)  # noqa: B009 (Linux only)
            return True
        except ProcessLookupError:
            return False
        finally:
            os.close(fd)
    if start_token(pid) != token:
        return False
    try:
        if group:
            os.killpg(pid, sig)
        else:
            os.kill(pid, sig)
    except ProcessLookupError:
        return False
    return True


# --------------------------------------------------------------------------- launch


def launch(
    command: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: Path,
    log_path: Path,
    handoff: Sequence[ExclusiveFileLock | SharedFileLock],
) -> subprocess.Popen[bytes]:
    """Execute a worker that inherits the locked descriptors of `handoff`; then relinquish this
    process's copies (the locks stay held by the worker). On failure nothing is relinquished."""
    fds = tuple(lock.descriptor() for lock in handoff)
    with open(log_path, "ab", buffering=0) as log:
        proc = subprocess.Popen(
            list(command),
            env=dict(env),
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            close_fds=True,
            pass_fds=fds,
            start_new_session=True,
        )
    for lock in handoff:
        lock.relinquish()
    return proc
