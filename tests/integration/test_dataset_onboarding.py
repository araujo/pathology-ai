"""SPEC-010 Unit 001 end to end on SYNTHETIC data: dataset manifest -> task binding -> SPEC-007
dataset and split over finalized stores -> CPU training (identity version 1) -> evaluation.

The thresholds below check that the pipeline still learns the signal the generator injected; they
are not clinical or generalisation claims.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="optional extra pathology-ai[embedding]")

from application.dataset_service import DatasetService  # noqa: E402
from application.mil_dataset import MILDatasetService  # noqa: E402
from application.mil_training import MILTrainingService  # noqa: E402
from bootstrap import build_mil_architectures  # noqa: E402
from cli import dataset_main  # noqa: E402
from domain.dataset_contract import DatasetManifest  # noqa: E402
from domain.errors import DatasetContractError  # noqa: E402
from domain.ids import DatasetId, Version  # noqa: E402
from domain.mil import (  # noqa: E402
    EXACT,
    MILDatasetManifest,
    Partition,
    SplitFractions,
    generate_split,
    import_split,
)
from domain.task_binding import BoundDataset, bind  # noqa: E402
from infrastructure.dataset_sources import load_binding, load_dataset, write_table_once  # noqa: E402
from infrastructure.mil_artifacts import DirectoryCheckpointStore  # noqa: E402
from infrastructure.mil_config import LABEL_COLUMNS, load_labels, load_split_table  # noqa: E402
from plugins.mil import MEAN_POOLING  # noqa: E402
from plugins.mil.batching import NumpyBatchBuilder  # noqa: E402
from tests.dataset_support import (  # noqa: E402
    GENERATED,
    HYBRID,
    TRAIN_TEST,
    official_by_group,
    rows_from_cohort,
    task_doc,
    write_binding,
    write_dataset,
)
from tests.mil_support import BINARY, MULTICLASS, Cohort, cohort, training_config  # noqa: E402

pytestmark = pytest.mark.filterwarnings("error")


@pytest.fixture(scope="module")
def binary(tmp_path_factory: pytest.TempPathFactory) -> Cohort:
    return cohort(tmp_path_factory.mktemp("bin"), BINARY, groups_per_class=16, seed=3)


@pytest.fixture(scope="module")
def multi(tmp_path_factory: pytest.TempPathFactory) -> Cohort:
    return cohort(tmp_path_factory.mktemp("multi"), MULTICLASS, groups_per_class=10, seed=4)


def onboard(
    c: Cohort, where: Path, split: dict[str, object], *, official: bool
) -> tuple[DatasetManifest, BoundDataset]:
    groups = official_by_group(c, ["tr", "tr", "tr", "te"]) if official else None
    d = load_dataset(
        write_dataset(
            where / "dataset",
            rows_from_cohort(c, official=groups),
            official=TRAIN_TEST if official else None,
        )
    )
    return d, bind(d, *load_binding(write_binding(where / "binding.yaml", task_doc(c), split)))


def mil_dataset(c: Cohort, bound: BoundDataset) -> MILDatasetManifest:
    stores = {r.slide_id: c.stores[r.slide_id] for r in bound.records}
    return MILDatasetService(c.source()).build(
        dataset_id=DatasetId("synthetic-onboarding"),
        version=Version("1"),
        task=bound.binding.task,
        policy=EXACT,
        labels=bound.slide_labels(),
        stores=stores,
    )


def trainer(c: Cohort, checkpoints: Path) -> MILTrainingService:
    return MILTrainingService(
        bags=c.source(),
        batches=NumpyBatchBuilder(),
        architectures=build_mil_architectures(),
        checkpoints=DirectoryCheckpointStore(checkpoints),
    )


def test_binary_hybrid_split_trains_and_evaluates_on_cpu(binary: Cohort, tmp_path: Path) -> None:
    d, bound = onboard(binary, tmp_path, HYBRID, official=True)
    mil = mil_dataset(binary, bound)
    split = import_split(mil, bound.assignment())
    official_test = {s for s, p in d.official_assignment() if p is Partition.TEST}
    assert set(split.members(Partition.TEST)) == official_test  # A3
    groups = {p: {mil.record(s).group_id for s in split.members(p)} for p in Partition}
    assert not (groups[Partition.TRAIN] & groups[Partition.VALIDATION])  # A2
    assert not ((groups[Partition.TRAIN] | groups[Partition.VALIDATION]) & groups[Partition.TEST])
    svc = trainer(binary, tmp_path / "ckpt")
    exp = svc.experiment(
        name="onboarding-binary",
        dataset=mil,
        split=split,
        architecture=MEAN_POOLING,
        hyperparameters=(),
        training=training_config(epochs=12),
    )
    out = svc.train(exp, mil, split)
    assert not out.reused and out.checkpoint.experiment_identity == exp.identity
    report = svc.evaluate(exp.identity, mil, split, Partition.TEST).report
    assert report.binary and report.auroc.value is not None and report.auroc.value >= 0.7


def test_multiclass_generated_split_with_the_same_code(multi: Cohort, tmp_path: Path) -> None:
    _, bound = onboard(multi, tmp_path, GENERATED, official=False)
    mil = mil_dataset(multi, bound)
    assert bound.split.fractions is not None and bound.split.seed is not None
    split = generate_split(mil, bound.split.fractions, bound.split.seed)
    svc = trainer(multi, tmp_path / "ckpt")
    exp = svc.experiment(
        name="onboarding-multiclass",
        dataset=mil,
        split=split,
        architecture=MEAN_POOLING,
        hyperparameters=(),
        training=training_config(epochs=12),
    )
    svc.train(exp, mil, split)
    report = svc.evaluate(exp.identity, mil, split, Partition.TEST).report
    assert not report.binary and report.classes == ("class-a", "class-b", "class-c")
    assert report.accuracy.value is not None and report.accuracy.value > 1 / 3


def test_generated_tables_load_through_the_existing_spec007_loaders(
    binary: Cohort, tmp_path: Path
) -> None:
    _, bound = onboard(binary, tmp_path, HYBRID, official=True)
    stores = {r.image_id: binary.stores[r.slide_id] for r in bound.records}
    labels_csv, split_csv = tmp_path / "labels.csv", tmp_path / "split.csv"
    write_table_once(labels_csv, LABEL_COLUMNS, DatasetService.label_table(bound, stores))
    write_table_once(split_csv, ("slide_id", "partition"), DatasetService.split_table(bound))
    labels, table_stores = load_labels(
        labels_csv, bound.binding.task, bound.dataset_ref, bound.bound_id
    )
    assert labels == bound.slide_labels()
    assert table_stores == {r.slide_id: binary.stores[r.slide_id] for r in bound.records}
    assert load_split_table(split_csv) == bound.assignment()
    mil = MILDatasetService(binary.source()).build(
        dataset_id=DatasetId("synthetic-onboarding"),
        version=Version("1"),
        task=bound.binding.task,
        policy=EXACT,
        labels=labels,
        stores=table_stores,
    )
    assert mil.digest == mil_dataset(binary, bound).digest  # A5: same dataset by either path


def test_label_table_refuses_missing_and_foreign_stores(binary: Cohort, tmp_path: Path) -> None:
    _, bound = onboard(binary, tmp_path, HYBRID, official=True)
    stores = {r.image_id: binary.stores[r.slide_id] for r in bound.records}
    first = bound.records[0].image_id
    with pytest.raises(DatasetContractError, match="have no store"):
        DatasetService.label_table(bound, {k: v for k, v in stores.items() if k != first})
    with pytest.raises(DatasetContractError, match="outside the bound dataset"):
        DatasetService.label_table(bound, {**stores, "stranger": "pai-emb-x"})


def test_two_projects_on_one_dataset_do_not_interfere(binary: Cohort, tmp_path: Path) -> None:
    d, hybrid = onboard(binary, tmp_path / "project-a", HYBRID, official=True)
    ignore = {**GENERATED, "ignore_official": "independent re-split for a sensitivity analysis"}
    b2 = bind(
        d,
        *load_binding(
            write_binding(tmp_path / "project-b" / "binding.yaml", task_doc(binary), ignore)
        ),
    )
    assert hybrid.digest != b2.digest and hybrid.dataset_digest == b2.dataset_digest
    runs = {}
    for name, bound in (("project-a", hybrid), ("project-b", b2)):
        mil = mil_dataset(binary, bound)
        split = (
            import_split(mil, bound.assignment())
            if bound.split.strategy != "group-stratified@1"
            else generate_split(mil, SplitFractions(0.6, 0.2, 0.2), 7)
        )
        svc = trainer(binary, tmp_path / name / "checkpoints")
        exp = svc.experiment(
            name=name,
            dataset=mil,
            split=split,
            architecture=MEAN_POOLING,
            hyperparameters=(),
            training=training_config(epochs=3),
        )
        svc.train(exp, mil, split)
        runs[name] = (
            exp.identity,
            {
                p.name
                for p in (tmp_path / name / "checkpoints").iterdir()
                if not p.name.startswith(".")  # each root's private lock/staging directories
            },
        )
    assert runs["project-a"][0] != runs["project-b"][0]
    assert not (runs["project-a"][1] & runs["project-b"][1])


def test_cli_validate_bind_and_tables(
    binary: Cohort, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    groups = official_by_group(binary, ["tr", "tr", "tr", "te"])
    ds = write_dataset(
        tmp_path / "dataset", rows_from_cohort(binary, official=groups), official=TRAIN_TEST
    )
    binding = write_binding(tmp_path / "binding.yaml", task_doc(binary), HYBRID)
    assert dataset_main(["validate", "--dataset", str(ds), "--out", str(tmp_path / "out")]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert (
        summary["slides"] == len(binary.slides)
        and summary["formats"]["zeiss-czi"]["support"] == "supported"
    )
    assert (
        dataset_main(
            [
                "bind",
                "--dataset",
                str(ds),
                "--binding",
                str(binding),
                "--out",
                str(tmp_path / "out"),
            ]
        )
        == 0
    )
    bound = json.loads(capsys.readouterr().out)
    assert bound["derivation"]["strategy"] == "official-test+group-stratified@1"
    assert set(bound["written"]) == {"dataset", "bound", "split"}
    # The written dataset manifest is accepted as input too, and binds identically.
    assert (
        dataset_main(["bind", "--dataset", str(tmp_path / "out"), "--binding", str(binding)]) == 0
    )
    assert json.loads(capsys.readouterr().out)["bound_digest"] == bound["bound_digest"]
    stores = tmp_path / "stores.csv"
    write_table_once(
        stores,
        ("image_id", "store_id"),
        [{"image_id": s.slide_id, "store_id": binary.stores[s.slide_id]} for s in binary.slides],
    )
    args = [
        "label-table",
        "--bound",
        str(tmp_path / "out" / "bound-dataset.json"),
        "--stores",
        str(stores),
        "--out",
        str(tmp_path / "labels.csv"),
    ]
    assert dataset_main(args) == 0
    lt = json.loads(capsys.readouterr().out)
    assert lt["label_source_version"] == bound["bound_id"] and lt["rows"] == len(binary.slides)
    # Slide list: refused while no checksum is recorded.
    with pytest.raises(SystemExit) as exc:
        dataset_main(
            [
                "slide-list",
                "--dataset",
                str(ds),
                "--bound",
                str(tmp_path / "out" / "bound-dataset.json"),
                "--root",
                f"wsi={tmp_path}",
                "--out",
                str(tmp_path / "slides.csv"),
            ]
        )
    assert exc.value.code == 3
    assert "DATASET_FORMAT" in capsys.readouterr().err


def test_two_tasks_reuse_the_same_verified_embeddings(binary: Cohort, tmp_path: Path) -> None:
    """C-D3: the dataset keeps raw labels for two fields. A second task over it builds its SPEC-007
    dataset from the same finalized stores: task labels and classes never enter a store identity,
    and reuse is accepted through verification and the compatibility key, not by name."""
    rows = rows_from_cohort(binary, official=official_by_group(binary, ["tr", "tr", "tr", "te"]))
    for i, row in enumerate(rows):
        row["label.stage"] = ("early", "late")[i % 2]
    fields = {
        "outcome": {"kind": "categorical", "level": "slide"},
        "stage": {"kind": "categorical", "level": "slide"},
    }
    d = load_dataset(
        write_dataset(tmp_path / "dataset", rows, official=TRAIN_TEST, label_fields=fields)
    )
    stage = {
        "id": "synthetic-stage",
        "version": "1",
        "type": "binary_classification",
        "classes": ["early", "late"],
        "positive_class": "late",
    }
    bounds = [
        bind(d, *load_binding(write_binding(tmp_path / "a.yaml", task_doc(binary), HYBRID))),
        bind(
            d,
            *load_binding(
                write_binding(
                    tmp_path / "b.yaml",
                    stage,
                    HYBRID,
                    mapping={"early": "early", "late": "late"},
                    label_field="stage",
                )
            ),
        ),
    ]
    first, second = (mil_dataset(binary, b) for b in bounds)
    assert bounds[0].digest != bounds[1].digest and first.digest != second.digest
    assert first.task != second.task
    assert [(r.slide_id, r.store_id) for r in first.records] == [
        (r.slide_id, r.store_id) for r in second.records
    ]
    assert first.compatibility_key == second.compatibility_key
    MILDatasetService(binary.source()).verify(second)
