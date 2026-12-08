"""SPEC-010 Unit 002: invariants of the research project records (pure domain).

The experiment and evaluation records refuse to exist without the scientific facts they must
carry (C-D5); identities separate scientific from operational configuration (C-D3)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from domain.dataset_contract import SLIDE_IS_PATIENT_LIMITATION
from domain.errors import ProjectContractError, ProjectProvenanceError
from domain.mil import Partition
from domain.research_project import (
    GENERATED_TEST_LIMITATION,
    EvaluationRecord,
    EvaluationSpec,
    ExecutionResources,
    ExecutionStatus,
    ExperimentRecord,
    ExtractionSpec,
    IntendedUse,
    PartitionEvaluation,
    ProjectIdentity,
    build_report,
    check_evaluation,
    check_overrides,
    execution_status,
    membership_digest,
    report_markdown,
)
from domain.task_binding import SLIDE_LEVEL_METRICS_LIMITATION

SUBSET = "official test partition: 4 of 6 slide(s) are evaluated in this task (...)"
OFFICIAL = (
    ("official_test_digest", "d" * 64),
    ("official_test_evaluated", "4"),
    ("official_test_excluded_value", "1"),
    ("official_test_filtered_out", "0"),
    ("official_test_missing_label", "1"),
    ("official_test_slides", "6"),
)
TEST_IDS = ("s1", "s2", "s3", "s4")


def record(**changes: Any) -> ExperimentRecord:
    base: dict[str, Any] = {
        "experiment_identity": "pai-milexp-x",
        "checkpoint_id": "pai-milckpt-x",
        "checkpoint_digest": "c" * 64,
        "science_id": "pai-science-x",
        "scientific_digest": "s" * 64,
        "dataset_ref": "d@1",
        "dataset_digest": "a" * 64,
        "bound_id": "pai-bound-x",
        "bound_digest": "b" * 64,
        "extraction_index_digest": "e" * 64,
        "mil_dataset_ref": "d@1",
        "mil_dataset_digest": "m" * 64,
        "split_id": "pai-split-x",
        "split_digest": "p" * 64,
        "split_strategy": "official-test+group-stratified@1",
        "experiment_config_sha256": "f" * 64,
        "labels_sha256": "l" * 64,
        "split_table_sha256": "t" * 64,
        "patient_identity": "declared",
        "metric_unit": "slide",
        "official_test": OFFICIAL,
        "evaluated_test_slides": 4,
        "evaluated_test_digest": membership_digest(TEST_IDS),
        "execution_status": ExecutionStatus.ENGINEERING,
        "status_reasons": ("synthetic encoder",),
        "limitations": (SUBSET,),
    }
    return ExperimentRecord(**{**base, **changes})


def evaluation(r: ExperimentRecord, ids: tuple[str, ...] = TEST_IDS) -> EvaluationRecord:
    return EvaluationRecord(
        experiment_identity=r.experiment_identity,
        experiment_record_digest=r.digest,
        checkpoint_id=r.checkpoint_id,
        metric_unit="slide",
        partitions=(
            PartitionEvaluation(Partition.VALIDATION, "v" * 64, 3, "x", 0.5, "{}"),
            PartitionEvaluation(
                Partition.TEST, "w" * 64, len(ids), membership_digest(ids), 0.4, "{}"
            ),  # fmt: skip
        ),
    )


def test_a_complete_record_is_accepted() -> None:
    r = record()
    check_evaluation(r, evaluation(r))
    assert r.test_source == "official"


@pytest.mark.parametrize(
    ("changes", "text"),
    [
        ({"metric_unit": "patient"}, "metric unit"),
        ({"patient_identity": "inferred"}, "patient identity"),
        ({"patient_identity": "slide_is_patient"}, "slide_is_patient experiment"),
        ({"official_test": ()}, "official test membership"),
        ({"split_table_sha256": None}, "official test membership"),
        ({"evaluated_test_slides": 5}, "disagrees"),
        ({"limitations": ()}, "subset of the official one"),
        ({"status_reasons": ()}, "engineering status needs reasons"),
        ({"split_strategy": "random@1"}, "unknown split strategy"),
    ],
)
def test_records_refuse_to_drop_scientific_facts(changes: dict[str, Any], text: str) -> None:
    with pytest.raises(ProjectProvenanceError, match=text):
        record(**changes)


def test_slide_is_patient_records_carry_both_limitations() -> None:
    both = (SUBSET, SLIDE_IS_PATIENT_LIMITATION, SLIDE_LEVEL_METRICS_LIMITATION)
    record(patient_identity="slide_is_patient", limitations=both)
    for missing in (SLIDE_IS_PATIENT_LIMITATION, SLIDE_LEVEL_METRICS_LIMITATION):
        with pytest.raises(ProjectProvenanceError):
            record(
                patient_identity="slide_is_patient",
                limitations=tuple(x for x in both if x != missing),
            )


def test_generated_splits_declare_their_test_set_is_not_official() -> None:
    generated = {"split_strategy": "group-stratified@1", "official_test": (),
                 "split_table_sha256": None}  # fmt: skip
    with pytest.raises(ProjectProvenanceError, match="not official"):
        record(**generated, limitations=())
    r = record(**generated, limitations=(GENERATED_TEST_LIMITATION,))
    assert r.test_source == "generated"


def test_an_evaluation_must_cover_exactly_the_recorded_test_membership() -> None:
    r = record()
    with pytest.raises(ProjectProvenanceError, match="exactly the recorded test membership"):
        check_evaluation(r, evaluation(r, ("s1", "s2", "s3", "s9")))
    other = record(checkpoint_id="pai-milckpt-y")
    with pytest.raises(ProjectProvenanceError, match="another experiment"):
        check_evaluation(other, evaluation(r))
    with pytest.raises(ProjectProvenanceError, match="validation first"):
        e = evaluation(r)
        replace(e, partitions=tuple(reversed(e.partitions)))


def test_reports_label_metrics_as_slide_level_and_keep_the_test_populations() -> None:
    r = record()
    e = evaluation(r)
    metric = {"value": 0.75, "reason": None}
    body = {"classes": ["a", "b"], "confusion_matrix": [[1, 1], [0, 2]], "auroc": metric}
    report = build_report(
        ProjectIdentity("p", "1", "P", IntendedUse.ENGINEERING),
        "pai-projcfg-x",
        r,
        e,
        ("auroc",),
        {"validation": body, "test": body},
        "validation_loss",
    )
    assert report["metric_unit"] == "slide"
    assert report["test_population"]["official"]["slides"] == 6  # type: ignore[index]
    assert report["test_population"]["evaluated"]["slides"] == 4  # type: ignore[index]
    assert report["limitations"] == [SUBSET]
    md = report_markdown(report)
    assert "ENGINEERING EVIDENCE ONLY" in md and "Evaluated test slides: 4" in md
    assert "slide-level" in md and "| auroc | 0.7500 |" in md


def test_status_is_engineering_for_synthetic_encoders_or_engineering_projects() -> None:
    assert execution_status(IntendedUse.RESEARCH, False) == (ExecutionStatus.RESEARCH, ())
    for use, synthetic in ((IntendedUse.ENGINEERING, False), (IntendedUse.RESEARCH, True)):
        status, reasons = execution_status(use, synthetic)
        assert status is ExecutionStatus.ENGINEERING and reasons


def test_contract_values_fail_closed() -> None:
    with pytest.raises(ProjectContractError, match="C-D1"):
        ExecutionResources("cuda", 0)
    with pytest.raises(ProjectContractError, match="F-10-1"):
        ExecutionResources("cpu", 1)
    with pytest.raises(ProjectContractError, match="engineering-only"):
        ExtractionSpec("p@1.0.0", "enc", (), None, identity_version=2)
    with pytest.raises(ProjectContractError, match="set by the project itself"):
        ExtractionSpec("p@1.0.0", "enc", (("embed", "device", "cpu"),), None)
    with pytest.raises(ProjectContractError, match="sorted and unique"):
        ExtractionSpec("p@1.0.0", "enc", (("plan", "b", 1), ("plan", "a", 1)), None)
    with pytest.raises(ProjectContractError, match="validation first"):
        EvaluationSpec((Partition.TEST, Partition.VALIDATION), ("auroc",))
    with pytest.raises(ProjectContractError, match="does not match"):
        check_overrides({"plan": {"width": 64}}, (("plan", "width", "64"),), "p@1")
    check_overrides({"plan": {"width": 64, "fraction": 0.5}}, (("plan", "fraction", 1),), "p@1")
