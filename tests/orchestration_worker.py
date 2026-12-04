"""Test worker entry point (SPEC-009 Unit 004): `python -m tests.orchestration_worker worker DIR`.

It runs the production `infrastructure.worker.run_worker` with the production composition
(`bootstrap.build_worker_runtime`), adding only what a test needs:
- the synthetic slide-file backend (so a fresh process can open synthetic slides by path);
- simulated CUDA slots: a CUDA assignment is verified against `CUDA_VISIBLE_DEVICES` and runs a
  fake workload that records its environment (no CUDA exists on the test host), unless
  `PATHOLOGY_AI_TEST_REAL_DEVICES=1` (Unit 005 hardware validation: the production runtime);
- once-only faults from `<run>/faults.json` (`{subject: [fault, …]}`, subject = image id, "mil"
  or "*"). Each fault fires in one attempt only (an `O_EXCL` marker records that it fired).

Faults: kill-after-commit:N, sigbus-after-commit:N, hang-after-commit:N, slow:S,
kill-after-finalize, no-result, raise:CODE, contaminate-after-publish, mismatch,
capacity-after-commit:N, sleep:S (fake GPU workload).

Unit 005-A source-integrity faults (each also records the SHA-256 of every file the reader opens
in `<attempt>/reader-opens.txt`, the direct evidence of which bytes were consumed):
replace-source-after-bind, swap-source-until-first-write, symlink-source-after-bind,
mutate-source-after-bind, mutate-source-before-finalize, record-reader, binding:MECHANISM
(binding:unbound: the pre-005-A reader that opens the job's path; A10 baseline only).

Unit 005-A barrier faults (O-G3; Q-V11). The worker writes `<attempt>/held` at a known point and
waits there until the test writes `<attempt>/release`. SIGTERM at the barrier behaves as in
production at that point: hold-before-start (default action: the process ends, as during the
start-up imports), hold-after-commit:N (cooperative: the worker's handler runs, the next chunk
boundary stops), hold-ignore-term-after-commit:N and hold-after-finalize (SIGTERM ignored; only
SIGKILL ends the process).
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import bootstrap
import domain.errors as errors
from domain.errors import DeviceAssignmentMismatchError, DomainError, NumericalContextRestoreError
from domain.orchestration import DeviceClass, ExtractionWork, JobKind, JobSpec, Slot
from infrastructure import worker as worker_module
from infrastructure.attempts import read_assignment
from infrastructure.worker import WorkerRuntime, WorkloadHooks, WorkloadOutcome, run_worker


def _fault(run: Path, subject: str, attempt: str) -> str | None:
    path = run / "faults.json"
    if not path.exists():
        return None
    faults: dict[str, list[str]] = json.loads(path.read_text())
    fired = run / "faults-fired"
    fired.mkdir(exist_ok=True)
    for key in (subject, "*"):
        for n, fault in enumerate(faults.get(key, [])):
            marker = fired / f"{key}.{n}"
            try:
                fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            except FileExistsError:
                continue
            os.write(fd, attempt.encode())
            os.close(fd)
            return fault
    return None


def _after_commits(n: int, action: Any) -> None:
    import infrastructure.embedding_store as es

    real = es.NumpyEmbeddingStore.commit_chunk
    count = {"n": 0}

    def commit(self: Any, index: int) -> Any:
        c = real(self, index)
        count["n"] += 1
        if count["n"] == n:
            action()
        return c

    es.NumpyEmbeddingStore.commit_chunk = commit  # type: ignore[method-assign]


def _held(attempt_dir: Path, term: str) -> None:
    """The barrier: announce `held`, then wait for `release` (see the module docstring)."""
    import threading

    stop = threading.Event()
    previous = signal.getsignal(signal.SIGTERM)
    if term == "ignore":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    elif term == "cooperative":

        def on_term(signum: int, frame: Any) -> None:
            stop.set()
            if callable(previous):
                previous(signum, frame)

        signal.signal(signal.SIGTERM, on_term)
    marker = attempt_dir / "held"
    (attempt_dir / "held.tmp").write_text(str(os.getpid()))
    os.replace(attempt_dir / "held.tmp", marker)
    while not stop.is_set() and not (attempt_dir / "release").exists():
        time.sleep(0.02)
    if term != "default":
        signal.signal(signal.SIGTERM, previous)


# Unit 005 hardware validation: CUDA slots run the production runtime (device verification,
# strict numerics, real workloads) on real GPUs instead of the simulated GPU workload.
REAL_DEVICES_ENV = "PATHOLOGY_AI_TEST_REAL_DEVICES"
SOURCE_FAULTS = {
    "replace-source-after-bind",
    "swap-source-until-first-write",
    "symlink-source-after-bind",
    "mutate-source-after-bind",
    "mutate-source-before-finalize",
    "binding",
    "record-reader",
}


def _record_reader(attempt_dir: Path) -> None:
    from tests.orchestration_support import SyntheticFileBackend

    real_open = SyntheticFileBackend.open

    def recording(self: Any, source: Any, **kw: Any) -> Any:
        digest = hashlib.sha256(Path(source.path).read_bytes()).hexdigest()
        with open(attempt_dir / "reader-opens.txt", "a") as f:
            f.write(f"{digest} {Path(source.path).name}\n")
        return real_open(self, source, **kw)

    SyntheticFileBackend.open = recording  # type: ignore[method-assign]


class _Unbound:
    """Test-only: the reader opens the job's own path, as before Unit 005-A (A10 baseline)."""

    mechanism = "unbound"

    def __init__(self, path: Path) -> None:
        self.reader_path = path

    def check(self) -> None:
        pass

    def evidence(self) -> dict[str, str]:
        return {"source_binding": self.mechanism}

    def close(self) -> None:
        pass


def _source_fault(kind: str, arg: str, attempt_dir: Path, locator: Path) -> None:
    """Change the job's source path after the worker bound its verified bytes."""
    from infrastructure.source_binding import bind_source
    from tests.orchestration_support import write_slide

    real_verify = worker_module.verify_source
    other = attempt_dir.parent / f"other-{attempt_dir.name}.slide"

    def verify(job: JobSpec, workspace: Path) -> Any:
        if (kind, arg) == ("binding", "unbound"):  # the pre-Unit-005-A reader: the job's path
            return _Unbound(locator)
        if kind == "binding":
            work = job.work
            assert isinstance(work, ExtractionWork)
            bound = bind_source(
                locator, work.source_sha256, workspace, what=work.image_id, mechanisms=(arg,)
            )
        else:
            bound = real_verify(job, workspace)
        if kind in {"replace-source-after-bind", "swap-source-until-first-write"}:
            write_slide(other, "substitute", seed=4242)
            if kind == "swap-source-until-first-write":
                os.replace(locator, attempt_dir.parent / f"aside-{attempt_dir.name}")
            os.replace(other, locator)
        elif kind == "symlink-source-after-bind":
            write_slide(other, "substitute", seed=4242)
            link = attempt_dir.parent / f"link-{attempt_dir.name}"
            os.symlink(other, link)
            os.replace(link, locator)
        elif kind == "mutate-source-after-bind":
            body = locator.read_bytes()  # in place: same inode, same size, still parseable
            at = body.rindex(b'"seed": ') + len(b'"seed": ')
            with open(locator, "r+b") as f:
                f.seek(at)
                f.write(b"9" if body[at : at + 1] != b"9" else b"8")
        print(f"SOURCE-FAULT {kind} {bound.mechanism}", flush=True)
        return bound

    vars(worker_module)["verify_source"] = verify
    if kind == "swap-source-until-first-write":
        real_before = WorkloadHooks.before_write
        restored = {"done": False}

        def restore_then_write(self: WorkloadHooks, store_id: str, index: int) -> None:
            if not restored["done"]:  # the reader has opened; restore before the first check
                os.replace(locator, attempt_dir.parent / f"swapped-{attempt_dir.name}")
                os.replace(attempt_dir.parent / f"aside-{attempt_dir.name}", locator)
                restored["done"] = True
            real_before(self, store_id, index)

        WorkloadHooks.before_write = restore_then_write  # type: ignore[method-assign]
    elif kind == "mutate-source-before-finalize":
        import infrastructure.embedding_store as es

        real_finalize = es.NumpyEmbeddingStore.finalize

        def mutate_then_finalize(self: Any, manifest: Any) -> None:
            with open(locator, "ab") as f:  # every chunk is committed; not yet finalized
                f.write(b"\n# modified before finalization")
            real_finalize(self, manifest)

        es.NumpyEmbeddingStore.finalize = mutate_then_finalize  # type: ignore[method-assign]


def _hang() -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    print("HANGING", flush=True)
    while True:
        time.sleep(60)


class FakeGpuWorkload:
    """Stands in for numerical work on a simulated GPU: records the launch environment."""

    def __init__(self, attempt_dir: Path, sleep_s: float, kill: bool = False) -> None:
        self._dir = attempt_dir
        self._sleep = sleep_s
        self._kill = kill

    def run(self, job: JobSpec, slot: Slot, hooks: WorkloadHooks) -> WorkloadOutcome:
        identity = "pai-emb-" + hashlib.sha256(job.job_id.encode()).hexdigest()[:32]
        hooks.artifact(identity)
        steps = 4
        for i in range(steps):
            time.sleep(self._sleep / steps)
            hooks.epoch(i + 1, steps)
            if self._kill:
                os.kill(os.getpid(), signal.SIGKILL)
        return WorkloadOutcome(identity, job.work.output_root, {"simulated": True})

    def published(self, job: JobSpec, identity: str) -> dict[str, object] | None:
        return None


def _fake_gpu_verify(attempt_dir: Path) -> Any:
    keys = (
        "CUDA_VISIBLE_DEVICES",
        "CUBLAS_WORKSPACE_CONFIG",
        "NVIDIA_TF32_OVERRIDE",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "PATHOLOGY_AI_WORKER_ID",
        "PYTHONHASHSEED",
    )

    def verify(slot: Slot) -> dict[str, Any]:
        env = {k: os.environ.get(k) for k in keys}
        env["torch_imported"] = "torch" in sys.modules  # type: ignore[assignment]
        (attempt_dir / "env.json").write_text(json.dumps(env, sort_keys=True))
        if os.environ.get("CUDA_VISIBLE_DEVICES") != slot.uuid:
            raise DeviceAssignmentMismatchError("simulated: CUDA_VISIBLE_DEVICES is not the slot")
        return {"physical_device": slot.physical_device, "simulated": True}

    return verify


def _raise_code(code: str) -> Any:
    for value in vars(errors).values():
        if isinstance(value, type) and issubclass(value, DomainError) and value.code == code:
            return value
    raise AssertionError(f"no error with code {code}")


def main(argv: list[str]) -> int:
    attempt_dir = Path(argv[1])
    run = attempt_dir.parent.parent
    assignment = read_assignment(attempt_dir)
    job_doc = assignment["job"]
    work = job_doc["work"]
    subject = work.get("image_id") or "mil"
    fault = _fault(run, subject, str(assignment["attempt_id"]))
    kind, _, arg = (fault or "").partition(":")
    if kind == "hold-before-start":  # a worker still starting up (imports, device checks)
        _held(attempt_dir, "default")

    from tests.orchestration_support import SyntheticFileBackend

    real_backends = bootstrap.build_image_backends

    def backends() -> Any:
        registry = real_backends()
        registry.register(SyntheticFileBackend())
        return registry

    bootstrap.build_image_backends = backends

    real_devices = os.environ.get(REAL_DEVICES_ENV) == "1"  # Unit 005 hardware validation
    if assignment["slot"]["kind"] == DeviceClass.CUDA.value and not real_devices:
        sleep_s = float(arg) if kind == "sleep" else 0.2
        fake = FakeGpuWorkload(attempt_dir, sleep_s, kill=kind == "kill")
        runtime = WorkerRuntime(
            workloads={JobKind.EXTRACTION: fake, JobKind.MIL_TRAINING: fake},
            verify_device=_fake_gpu_verify(attempt_dir),
            contamination=lambda: None,
        )
        if kind == "mismatch":
            runtime.verify_device = lambda slot: (_ for _ in ()).throw(
                DeviceAssignmentMismatchError("injected: observed another GPU")
            )
        return run_worker(attempt_dir, runtime)

    runtime = bootstrap.build_worker_runtime(None)
    if kind in SOURCE_FAULTS:
        _record_reader(attempt_dir)
        if kind != "record-reader":
            _source_fault(kind, arg, attempt_dir, Path(job_doc["operational"]["locator"]))
    elif kind == "hold-after-commit":
        _after_commits(int(arg), lambda: _held(attempt_dir, "cooperative"))
    elif kind == "hold-ignore-term-after-commit":
        _after_commits(int(arg), lambda: _held(attempt_dir, "ignore"))
    elif kind == "hold-after-finalize":
        import infrastructure.embedding_store as es

        real_published = es.NumpyEmbeddingStore.finalize

        def finalize_then_hold(self: Any, manifest: Any) -> None:
            real_published(self, manifest)
            _held(attempt_dir, "ignore")

        es.NumpyEmbeddingStore.finalize = finalize_then_hold  # type: ignore[method-assign]
    elif kind == "oom-after-commit":

        def oom() -> None:
            import torch

            raise torch.OutOfMemoryError("injected: CUDA out of memory (Unit 005 B17)")

        _after_commits(int(arg), oom)
    elif kind == "kill-after-commit":
        _after_commits(int(arg), lambda: os.kill(os.getpid(), signal.SIGKILL))
    elif kind == "sigbus-after-commit":
        _after_commits(int(arg), lambda: os.kill(os.getpid(), signal.SIGBUS))
    elif kind == "hang-after-commit":
        _after_commits(int(arg), _hang)
    elif kind == "capacity-after-commit":
        import infrastructure.filesystems as fs

        def exhausted() -> None:
            real = fs.capacity
            vars(worker_module)["capacity"] = lambda p: fs.Capacity(real(p).filesystem, 0, 1)

        _after_commits(int(arg), exhausted)
    elif kind == "slow":
        real_before = WorkloadHooks.before_write

        def slow(self: WorkloadHooks, store_id: str, index: int) -> None:
            time.sleep(float(arg))
            real_before(self, store_id, index)

        WorkloadHooks.before_write = slow  # type: ignore[method-assign]
    elif kind == "mutate-source-after-commit":
        source = Path(job_doc["operational"]["locator"])

        def mutate_source() -> None:
            with open(source, "ab") as f:
                f.write(b"\n# modified during the run")

        _after_commits(int(arg), mutate_source)
    elif kind == "mutate-inputs-after-snapshot":
        import infrastructure.job_inputs as ji
        from infrastructure.mil_config import load_experiment_config

        real_snapshot = ji.snapshot_mil_inputs

        def snapshot_then_mutate(work: Any, config: Path, directory: Path) -> Any:
            cfg = real_snapshot(work, config, directory)
            for original in ji.referenced_inputs(load_experiment_config(config)).values():
                with open(original, "ab") as f:  # after verification, before consumption
                    f.write(b"tampered,after,verification\n")
            print("MUTATED", flush=True)
            return cfg

        ji.snapshot_mil_inputs = snapshot_then_mutate
    elif kind == "hang-after-finalize":
        import infrastructure.embedding_store as es

        real_fin = es.NumpyEmbeddingStore.finalize

        def finalize_then_hang(self: Any, manifest: Any) -> None:
            real_fin(self, manifest)
            _hang()

        es.NumpyEmbeddingStore.finalize = finalize_then_hang  # type: ignore[method-assign]
    elif kind == "kill-after-finalize":
        import infrastructure.embedding_store as es

        real_finalize = es.NumpyEmbeddingStore.finalize

        def finalize(self: Any, manifest: Any) -> None:
            real_finalize(self, manifest)
            os.kill(os.getpid(), signal.SIGKILL)

        es.NumpyEmbeddingStore.finalize = finalize  # type: ignore[method-assign]
    elif kind == "no-result":

        def broken(*_: Any, **__: Any) -> bool:
            raise OSError(28, "injected: the result cannot be written")

        vars(worker_module)["write_result"] = broken
    elif kind == "raise":
        error = _raise_code(arg)
        real_verify = runtime.verify_device

        def failing(slot: Slot) -> dict[str, Any]:
            real_verify(slot)
            raise error(f"injected {arg}")

        runtime.verify_device = failing
    elif kind == "mismatch":

        def mismatch(slot: Slot) -> dict[str, Any]:
            raise DeviceAssignmentMismatchError("injected: the worker observes another device")

        runtime.verify_device = mismatch
    elif kind == "contaminate-after-publish":
        workload = runtime.workloads[JobKind(job_doc["kind"])]
        real_run = workload.run

        def contaminating(job: JobSpec, slot: Slot, hooks: WorkloadHooks) -> WorkloadOutcome:
            out = real_run(job, slot, hooks)
            from plugins.models import numerics

            numerics._contaminated = "injected: restore failed after publication"
            raise NumericalContextRestoreError("injected restore failure after publication")
            return out  # pragma: no cover

        workload.run = contaminating  # type: ignore[method-assign]
    assert fault is None or kind in {
        "kill-after-commit",
        "sigbus-after-commit",
        "hang-after-commit",
        "capacity-after-commit",
        "slow",
        "kill-after-finalize",
        "no-result",
        "raise",
        "mismatch",
        "contaminate-after-publish",
        "sleep",
        "kill",
        "mutate-source-after-commit",
        "mutate-inputs-after-snapshot",
        "hang-after-finalize",
        "hold-before-start",
        "hold-after-commit",
        "hold-ignore-term-after-commit",
        "hold-after-finalize",
        "oom-after-commit",
        *SOURCE_FAULTS,
    }, fault
    _ = ExtractionWork
    return run_worker(attempt_dir, runtime)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
