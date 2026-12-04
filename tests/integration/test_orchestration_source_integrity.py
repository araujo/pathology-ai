"""SPEC-009 Unit 005-A, work package A: WSI input integrity end to end (A01–A10; Q-V10, O-G5).

Real worker processes (`tests.orchestration_worker`), synthetic slides, CPU. The worker binds a
private view of the verified source bytes (`infrastructure.source_binding`), the reader opens
only that view, and the binding is re-checked before every chunk commit, before finalization and
after the run. Source faults change the job's path *after* the worker verified it; the test
reader records the SHA-256 of every file it opened (`reader-opens.txt`), which is the direct
evidence of the bytes actually consumed.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch", reason="optional extra pathology-ai[embedding]")

from domain.orchestration import JobState  # noqa: E402
from infrastructure.attempts import read_progress  # noqa: E402
from infrastructure.reconciliation import (  # noqa: E402
    FINALIZED,
    UNASSOCIATED,
    inspect_job_artifact,
)
from infrastructure.source_binding import BOUND_DIRECTORY, CLONE, DESCRIPTOR  # noqa: E402
from tests.orchestration_support import (  # noqa: E402
    Harness,
    cpu_slots,
    definitions_root,
    drive,
    fixture_checkpoint,
    pipeline_digest_for,
    store_state,
    wait_for,
)

INTEGRITY = "JOB_INPUT_INTEGRITY"


@pytest.fixture(scope="module")
def defs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, str]:
    d = tmp_path_factory.mktemp("source-integrity")
    ckpt, sha = fixture_checkpoint(d)
    root = definitions_root(d, sha)
    return ckpt, root, pipeline_digest_for(root)


def _attempts(sup: Any, job_id: str) -> list[Any]:
    return list(sup.ledger.attempts(job_id))


def _binding(attempt: Any) -> str | None:
    """The binding mechanism the worker recorded (`input-verified` progress record)."""
    for r in read_progress(Path(attempt.attempt_dir), attempt.attempt_id).records:
        if r.get("kind") == "input-verified":
            return str(r.get("source_binding"))
    return None


def _opened(attempt: Any) -> list[str]:
    path = Path(attempt.attempt_dir) / "reader-opens.txt"
    return [line.split()[0] for line in path.read_text().splitlines()] if path.exists() else []


def _run_one(h: Harness, image_id: str, faults: list[str], seed: int = 7) -> tuple[Any, Any]:
    if faults:
        h.faults({image_id: faults})
    spec = h.job(image_id, seed=seed)
    sup = h.supervisor()
    try:
        job_id, _ = sup.ledger.submit(spec)
        sup.run(max_seconds=300)
        return sup.ledger.job(job_id), _attempts(sup, job_id)
    finally:
        sup.ledger.close()


def _not_finalized(h: Harness, job: Any) -> None:
    if job.artifact_identity is not None:
        assert store_state(h.stores, str(job.artifact_identity))[0] != "finalized"


@pytest.fixture(scope="module")
def control(defs: Any, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """An unchanged slide, processed normally (reader opens recorded)."""
    h = Harness(tmp_path_factory.mktemp("control"), defs)
    job, (attempt,) = _run_one(h, "slide-c", ["record-reader"])
    assert job.state is JobState.SUCCEEDED, job.error_detail
    path, sha = h.slide("slide-c")
    return {
        "h": h,
        "job": job,
        "attempt": attempt,
        "sha": sha,
        "identity": (str(job.artifact_identity), job.artifact_evidence["content_digest"]),
    }


# --------------------------------------------------------------------------- A01


def test_a01_an_unchanged_wsi_is_processed_from_its_verified_bytes(control: dict[str, Any]) -> None:
    attempt = control["attempt"]
    assert _binding(attempt) in (CLONE, DESCRIPTOR)
    opened = _opened(attempt)
    assert opened and set(opened) == {control["sha"]}  # every reader open: the bound bytes
    assert not (Path(attempt.attempt_dir) / BOUND_DIRECTORY).exists()  # the view is gone
    assert store_state(control["h"].stores, control["identity"][0])[0] == "finalized"


# --------------------------------------------------------------------------- A02–A05


@pytest.mark.parametrize(
    "fault",
    [
        "replace-source-after-bind",  # A02
        "swap-source-until-first-write",  # A03: the Unit 004 residual, restored before a check
        "symlink-source-after-bind",  # A04
    ],
)
def test_a02_a04_a_changed_path_never_feeds_unverified_bytes_and_is_refused(
    tmp_path: Path, defs: Any, control: dict[str, Any], fault: str
) -> None:
    h = Harness(tmp_path, defs)
    job, (attempt,) = _run_one(h, "slide-c", [fault])
    assert (job.state, job.error_code) == (JobState.FAILED, INTEGRITY), job.error_detail
    assert not attempt.counted
    opened = _opened(attempt)
    assert opened and set(opened) == {control["sha"]}  # no unverified byte was ever read
    _not_finalized(h, job)


def test_a05_in_place_mutation_is_isolated_or_refused_before_any_commit(
    tmp_path: Path, defs: Any, control: dict[str, Any]
) -> None:
    h = Harness(tmp_path, defs)
    job, (attempt,) = _run_one(h, "slide-c", ["mutate-source-after-bind"])
    assert (job.state, job.error_code) == (JobState.FAILED, INTEGRITY), job.error_detail
    if _binding(attempt) == CLONE:  # isolated: the snapshot never saw the write
        assert set(_opened(attempt)) == {control["sha"]}
    elif job.artifact_identity is not None:  # descriptor: detected before the first commit
        assert store_state(h.stores, str(job.artifact_identity))[1] == 0
    _not_finalized(h, job)


# --------------------------------------------------------------------------- A06


def test_a06_mutation_after_the_last_commit_is_refused_before_finalization(
    tmp_path: Path, defs: Any
) -> None:
    h = Harness(tmp_path, defs)
    job, _ = _run_one(h, "slide-f", ["mutate-source-before-finalize"])
    assert (job.state, job.error_code) == (JobState.FAILED, INTEGRITY), job.error_detail
    assert job.artifact_identity is not None
    state, committed = store_state(h.stores, str(job.artifact_identity))
    assert state != "finalized" and committed >= 1  # all work kept, nothing published


def test_a06_mutation_mid_extraction_finalizes_nothing(tmp_path: Path, defs: Any) -> None:
    h = Harness(tmp_path, defs)
    job, _ = _run_one(h, "slide-m", ["mutate-source-after-commit:1"])
    assert (job.state, job.error_code) == (JobState.FAILED, INTEGRITY), job.error_detail
    _not_finalized(h, job)


# --------------------------------------------------------------------------- A07


def test_a07_concurrent_workers_on_one_source_bind_independently(tmp_path: Path, defs: Any) -> None:
    """Two jobs over the same source file (different plans), held together at a barrier so
    that both workers provably hold their bindings at the same time."""
    h = Harness(tmp_path, defs)
    h.faults({"slide-s": ["hold-after-commit:1", "hold-after-commit:1"]})
    sup = h.supervisor(slots=cpu_slots(2))
    try:
        a, _ = sup.ledger.submit(h.job("slide-s"))
        b, _ = sup.ledger.submit(
            h.job("slide-s", overrides=(("plan", "stride_x", 256), ("plan", "stride_y", 256)))
        )
        drive(sup, lambda: all(_attempts(sup, j) for j in (a, b)))
        dirs = [Path(_attempts(sup, j)[0].attempt_dir) for j in (a, b)]
        for d in dirs:
            wait_for(d / "held")  # both workers are mid-run, each with its own binding
        for d in dirs:
            (d / "release").write_text("")
        drive(sup, lambda: all(sup.ledger.job(j).state is JobState.SUCCEEDED for j in (a, b)))
        ids = {sup.ledger.job(j).artifact_identity for j in (a, b)}
        assert len(ids) == 2
        for j in (a, b):
            (attempt,) = _attempts(sup, j)
            assert _binding(attempt) in (CLONE, DESCRIPTOR)
            assert not (Path(attempt.attempt_dir) / BOUND_DIRECTORY).exists()
    finally:
        sup.ledger.close()


# --------------------------------------------------------------------------- A08


@pytest.mark.hardkill
def test_a08_interrupted_extraction_recovers_with_integrity(
    tmp_path: Path, defs: Any, control: dict[str, Any]
) -> None:
    h = Harness(tmp_path, defs)
    h.faults({"slide-c": ["kill-after-commit:1"]})
    sup = h.supervisor()
    try:
        job_id, _ = sup.ledger.submit(h.job("slide-c"))
        sup.run(max_seconds=300)
        job = sup.ledger.job(job_id)
        assert job.state is JobState.SUCCEEDED, job.error_detail
        killed, resumed = _attempts(sup, job_id)
        assert killed.signal is not None and resumed.outcome == "succeeded"
        kinds = [e.kind for e in sup.ledger.events(job_id)]
        if _binding(killed) == CLONE:  # the killed worker's snapshot was discarded on recovery
            assert "bound-source-discarded" in kinds
        for attempt in (killed, resumed):
            assert not (Path(attempt.attempt_dir) / BOUND_DIRECTORY).exists()
        assert job.artifact_evidence["patches_resumed"] > 0
        # The resumed store is the uninterrupted control store, bit for bit.
        assert (str(job.artifact_identity), job.artifact_evidence["content_digest"]) == control[
            "identity"
        ]
    finally:
        sup.ledger.close()


# --------------------------------------------------------------------------- A09


def _inspect(control: dict[str, Any], spec: Any, recompute: Any) -> Any:
    h = control["h"]
    return inspect_job_artifact(
        spec,
        reported_identity=control["identity"][0],
        attempt_ids=[control["attempt"].attempt_id],
        authorized=lambda _: True,
        definitions_root=h.root,
        recompute_plan=recompute,
    )


def test_a09_reconciliation_recomputes_from_the_bound_bytes_only(control: dict[str, Any]) -> None:
    from bootstrap import plan_recomputer
    from tests.orchestration_support import synthetic_backends

    h, spec = control["h"], control["job"].spec
    real = plan_recomputer(h.root, synthetic_backends)
    seen: list[str] = []

    def recompute(job: Any) -> tuple[str, str]:
        seen.append(job.operational.locator)
        return real(job)

    finding = _inspect(control, spec, recompute)
    assert finding.status == FINALIZED, finding.detail
    assert seen and seen[0] != spec.operational.locator  # never the job's path


def test_a09_a_source_modified_during_reconciliation_is_refused(
    control: dict[str, Any], tmp_path: Path
) -> None:
    from bootstrap import plan_recomputer
    from tests.orchestration_support import synthetic_backends, write_slide

    h, spec = control["h"], control["job"].spec
    real = plan_recomputer(h.root, synthetic_backends)
    source = Path(spec.operational.locator)
    original = source.read_bytes()

    def recompute_while_swapping(job: Any) -> tuple[str, str]:
        out = real(job)  # computed from the bound bytes; then the path is swapped
        write_slide(tmp_path / "other.slide", "slide-c", seed=999)
        os.replace(tmp_path / "other.slide", source)
        return out

    try:
        finding = _inspect(control, spec, recompute_while_swapping)
    finally:
        source.write_bytes(original)  # the module's control source, restored for other tests
    assert finding.status == UNASSOCIATED
    assert "changed during reconciliation" in finding.detail, finding.detail


def test_a09_a_modified_source_refuses_a_mismatched_artifact(
    control: dict[str, Any], tmp_path: Path
) -> None:
    from bootstrap import plan_recomputer
    from tests.orchestration_support import synthetic_backends, write_slide

    other = tmp_path / "slide-c.slide"
    sha = write_slide(other, "slide-c", seed=4321)
    spec = control["job"].spec
    spec = dataclasses.replace(
        spec,
        work=dataclasses.replace(spec.work, source_sha256=sha),
        operational=dataclasses.replace(spec.operational, locator=str(other)),
    )
    finding = _inspect(control, spec, plan_recomputer(control["h"].root, synthetic_backends))
    assert finding.status == UNASSOCIATED and "another source" in finding.detail


# --------------------------------------------------------------------------- A10


def test_a10_artifact_identities_do_not_depend_on_the_binding(
    tmp_path: Path, defs: Any, control: dict[str, Any]
) -> None:
    """The same slide gives the same store identity and content digest through a clone view, a
    descriptor view, and the job's own path (the pre-Unit-005-A reader, test-only), all in
    worker processes with the production environment (thread pinning enters the profile)."""
    expected = control["identity"]
    seen = {_binding(control["attempt"])}
    for name in (DESCRIPTOR, CLONE, "unbound"):
        h = Harness(tmp_path / name, defs)
        h.tmp.mkdir(parents=True)
        job, (attempt,) = _run_one(h, "slide-c", [f"binding:{name}"])
        if job.state is not JobState.SUCCEEDED:  # unavailable here: refused, never unbound
            assert name != "unbound" and job.error_code == INTEGRITY
            assert "unverifiable" in str(job.error_detail)
            continue
        assert _binding(attempt) == name
        seen.add(name)
        assert (str(job.artifact_identity), job.artifact_evidence["content_digest"]) == expected
    assert "unbound" in seen and len(seen & {CLONE, DESCRIPTOR}) >= 1
