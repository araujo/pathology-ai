"""SPEC-009 Q-N7 `same-physical-device@1` with the record pattern of strict numerics.

Under `strict-fp32@1` every session writes a STARTED record *before* protected work, so a session
refused for cross-device continuation leaves STARTED + FAILED(CROSS_DEVICE_CONTINUATION). Neither
is authorship. Before finding F-2 (Unit 004) the STARTED record of a refused session counted as a
writer, so one refused attempt on the wrong device blocked every later resume on the right one.
"""

from __future__ import annotations

import pytest

from domain.errors import CrossDeviceContinuationError
from domain.execution import (
    ExecutionPlacement,
    ExecutionProvenance,
    ProvenanceOutcome,
    authoring_records,
    require_same_device_continuation,
)


def _placement(host: str, pid: int) -> ExecutionPlacement:
    return ExecutionPlacement("cpu", None, None, None, host, f"w-{pid}", pid, None)


def _record(
    host: str, pid: int, started: str, outcome: ProvenanceOutcome, code: str | None = None
) -> ExecutionProvenance:
    return ExecutionProvenance(
        "embedding-store",
        "pai-emb-" + "0" * 32,
        None,
        "profile",
        _placement(host, pid),
        outcome,
        code,
        started,
        started,
    )


REFUSED = CrossDeviceContinuationError.code


def test_a_refused_session_is_not_authorship() -> None:
    writer = _record("node-a", 1, "t1", ProvenanceOutcome.STARTED)
    refused = (
        _record("node-b", 2, "t2", ProvenanceOutcome.STARTED),
        _record("node-b", 2, "t2", ProvenanceOutcome.FAILED, REFUSED),
    )
    prior = (writer, *refused)
    assert authoring_records(prior) == (writer,)
    require_same_device_continuation(prior, _placement("node-a", 3))  # the writer may resume
    with pytest.raises(CrossDeviceContinuationError, match="node-a"):
        require_same_device_continuation(prior, _placement("node-b", 4))


def test_only_the_refused_session_is_excluded() -> None:
    # node-b wrote in an earlier session (t2) and was refused in a later one (t3): it is still a
    # writer, so the devices are mixed and nobody may continue.
    prior = (
        _record("node-a", 1, "t1", ProvenanceOutcome.STARTED),
        _record("node-b", 2, "t2", ProvenanceOutcome.STARTED),
        _record("node-b", 5, "t3", ProvenanceOutcome.STARTED),
        _record("node-b", 5, "t3", ProvenanceOutcome.FAILED, REFUSED),
    )
    assert len(authoring_records(prior)) == 2
    for host in ("node-a", "node-b"):
        with pytest.raises(CrossDeviceContinuationError):
            require_same_device_continuation(prior, _placement(host, 9))


def test_only_refusals_leave_nothing_to_verify() -> None:
    prior = (
        _record("node-b", 2, "t2", ProvenanceOutcome.STARTED),
        _record("node-b", 2, "t2", ProvenanceOutcome.FAILED, REFUSED),
    )
    with pytest.raises(CrossDeviceContinuationError, match="no provenance names"):
        require_same_device_continuation(prior, _placement("node-b", 3))


def test_a_refusal_never_excludes_another_session_of_the_same_worker() -> None:
    """Same host, pid and worker id, other start time: a different session (O-C6)."""
    prior = (
        _record("node-a", 1, "t1", ProvenanceOutcome.STARTED),
        _record("node-a", 1, "t1", ProvenanceOutcome.RESUMED),
        _record("node-a", 1, "t2", ProvenanceOutcome.STARTED),
        _record("node-a", 1, "t2", ProvenanceOutcome.FAILED, REFUSED),
    )
    assert [r.started_at for r in authoring_records(prior)] == ["t1", "t1"]
    require_same_device_continuation(prior, _placement("node-a", 9))


@pytest.mark.parametrize(
    "outcome",
    [ProvenanceOutcome.CREATED, ProvenanceOutcome.RESUMED, ProvenanceOutcome.CONTAMINATED],
)
def test_ambiguous_provenance_fails_closed(outcome: ProvenanceOutcome) -> None:
    """A refused session key that also records authoring work (a session collision or tampered
    records) cannot be resolved: continuation is refused everywhere, never guessed (O-C6)."""
    prior = (
        _record("node-a", 1, "t1", ProvenanceOutcome.STARTED),
        _record(
            "node-a", 1, "t1", outcome, "x" if outcome is ProvenanceOutcome.CONTAMINATED else None
        ),
        _record("node-a", 1, "t1", ProvenanceOutcome.FAILED, REFUSED),
    )
    with pytest.raises(CrossDeviceContinuationError, match="ambiguous"):
        authoring_records(prior)
    for host in ("node-a", "node-b"):
        with pytest.raises(CrossDeviceContinuationError, match="ambiguous"):
            require_same_device_continuation(prior, _placement(host, 9))
