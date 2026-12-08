"""SPEC-010 Unit 002 end to end on SYNTHETIC projects through `pathology-ai-project`.

Generated CZI slides, invented labels and the random-weight `torch-fixture` encoder on CPU,
identity version 1. Thresholds and identities below check the software (stage integration, reuse,
reproducibility, provenance), never a scientific or clinical property; this is not real-encoder
cohort-scale validation.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pylibCZIrw.czi", reason="optional extra pathology-ai[czi]")
pytest.importorskip("torch", reason="optional extra pathology-ai[embedding]")

from cli import mil_main  # noqa: E402
from domain.errors import ProjectProvenanceError  # noqa: E402
from domain.hashing import digest  # noqa: E402
from domain.research_project import ExperimentRecord, ExtractionIndex  # noqa: E402
from infrastructure.dataset_sources import read_bound  # noqa: E402
from infrastructure.embedding_store import MANIFEST  # noqa: E402
from infrastructure.mil_artifacts import read_dataset, read_document, read_split  # noqa: E402
from infrastructure.mil_config import load_experiment_config, load_labels  # noqa: E402
from tests.project_support import EXAMPLES, edit, materialize, run, tree  # noqa: E402

pytestmark = pytest.mark.filterwarnings("error")
COMMANDS = ("init", "validate", "plan", "extract", "train", "evaluate", "report")


def pipeline(project: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for command in COMMANDS:
        code, body = run(command, "--project", str(project))
        assert code == 0, f"{command}: {body}"
        assert isinstance(body, dict)
        out[command] = body
    return out


@pytest.fixture(scope="module")
def ran(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Both example projects materialized and run init -> report once, through the CLI."""
    root = tmp_path_factory.mktemp("research")
    out: dict[str, Any] = {"runs": {}}
    for name in ("binary", "multiclass"):
        out[name] = materialize(EXAMPLES / f"synthetic-{name}", root / name)
        out["runs"][name] = pipeline(out[name])
    return out


def finished(project: Path, command: str) -> dict[str, Any]:
    """The finished attempt record of `command` (attempt ids are random: select, never sort)."""
    bodies = [
        json.loads(p.read_text("utf-8"))["body"]
        for p in (project / "artifacts" / "runs" / "attempts").glob("*.finished.json")
    ]
    (body,) = [b for b in bodies if b["command"] == command]
    return dict(body)


def _report(project: Path, run_: dict[str, Any]) -> dict[str, Any]:
    doc = json.loads((project / run_["report"]["report"]).read_text("utf-8"))
    body = doc["body"]
    assert doc["digest"] == digest(body)
    return dict(body)


# --------------------------------------------------------------------------- A3


@pytest.mark.parametrize("name", ["binary", "multiclass"])
def test_end_to_end_cpu_execution_through_the_cli(ran: dict[str, Any], name: str) -> None:
    """A3: extraction, training, checkpoint loading (evaluation reloads the published, verified
    checkpoint in a later command), predictions, evaluation and the report."""
    project, r = ran[name], ran["runs"][name]
    assert r["extract"]["stores"] == {"created": r["extract"]["slides"]}
    assert not r["train"]["reused_checkpoint"] and r["train"]["epochs_run"] >= 1
    ev = r["evaluate"]["partitions"]
    assert set(ev) == {"validation", "test"}
    assert all(p["metric_unit"] == "slide" for p in ev.values())
    metric = "auroc" if name == "binary" else "accuracy"
    assert ev["test"]["metrics"][metric]["value"] >= (0.75 if name == "binary" else 0.5)
    report = _report(project, r)
    assert report["execution_status"] == "engineering"
    assert report["notice"].startswith("ENGINEERING EVIDENCE ONLY")
    assert any("synthetic fixture" in x for x in report["status_reasons"])
    assert (project / r["report"]["markdown"]).read_text("utf-8").startswith("# Research project")
    for partition in ("validation", "test"):
        pred = project / "artifacts" / "predictions" / r["train"]["experiment_identity"]
        assert (pred / f"{partition}.json").is_file()
    plan = r["plan"]
    assert plan["next"] == "extract" and plan["steps"][0]["status"] == "done"


def test_reruns_reuse_finalized_artifacts(ran: dict[str, Any]) -> None:
    """Nothing finalized is recomputed: index, checkpoint and evaluation are reused; the plan
    then reports every stage done."""
    project = ran["binary"]
    before = tree(project / "artifacts" / "stores")
    code, ex = run("extract", "--project", str(project))
    assert code == 0 and isinstance(ex, dict) and ex["reused_index"]
    code, tr = run("train", "--project", str(project))
    assert code == 0 and isinstance(tr, dict) and tr["reused_checkpoint"]
    code, ev = run("evaluate", "--project", str(project))
    assert code == 0 and isinstance(ev, dict) and ev["reused_evaluation"]
    assert tree(project / "artifacts" / "stores") == before
    code, plan = run("plan", "--project", str(project))
    assert code == 0 and isinstance(plan, dict) and plan["next"] is None
    assert [s["status"] for s in plan["steps"]] == ["done", "reusable", "reusable", "done", "done"]


# --------------------------------------------------------------------------- A2


def test_independent_projects_do_not_touch_each_other(ran: dict[str, Any], tmp_path: Path) -> None:
    """A2: two projects with different datasets, tissues and tasks; a third project runs
    end to end while neither earlier project's tree changes."""
    a, b = ran["binary"], ran["multiclass"]
    ra, rb = ran["runs"]["binary"], ran["runs"]["multiclass"]
    assert ra["validate"]["dataset"]["ref"] != rb["validate"]["dataset"]["ref"]
    assert ra["validate"]["bound"]["task"] != rb["validate"]["bound"]["task"]
    assert ra["train"]["experiment_identity"] != rb["train"]["experiment_identity"]
    snapshot = {p: tree(p) for p in (a, b)}
    c = materialize(EXAMPLES / "synthetic-multiclass", tmp_path / "third")
    edit(c, lambda d: d["project"].update(id="third-project"))
    pipeline(c)
    assert {p: tree(p) for p in (a, b)} == snapshot
    stores = {p: {x.name for x in (p / "artifacts" / "stores").iterdir()} for p in (a, b, c)}
    assert not (stores[a] - {".locks"}) & (stores[b] - {".locks"})


# --------------------------------------------------------------------------- A4


def test_generated_inputs_are_accepted_by_the_existing_stage_loaders(
    ran: dict[str, Any], tmp_path: Path
) -> None:
    """A4: the generated `mil-experiment-config/1`, label table and split table load through the
    existing loaders and `pathology-ai-mil`, reproducing the project's MIL dataset and split."""
    project, r = ran["binary"], ran["runs"]["binary"]
    gen = r["train"]["generated"]
    cfg = load_experiment_config(project / gen["experiment_config"])
    bound = read_bound(
        project / "artifacts" / "datasets" / f"{r['validate']['bound']['bound_id']}.json"
    )
    labels, _ = load_labels(cfg.labels, cfg.task, cfg.label_source, cfg.label_source_version)
    assert labels == tuple(lbl for lbl in bound.slide_labels() if lbl.status.value == "eligible")
    assert cfg.label_source_version == bound.bound_id and cfg.name == cfg.task.task_id.value
    stores = str(project / "artifacts" / "stores")
    out = tmp_path / "mil-dataset.json"
    assert (
        mil_main(
            [
                "dataset",
                "--config",
                str(project / gen["experiment_config"]),
                "--store-root",
                stores,
                "--out",
                str(out),
            ]
        )
        == 0
    )
    written = (
        project / "artifacts" / "datasets" / f"mil-{r['train']['mil_dataset_digest'][:32]}.json"
    )
    assert read_dataset(out).digest == read_dataset(written).digest
    split_out = tmp_path / "split.json"
    assert (
        mil_main(
            [
                "split",
                "--config",
                str(project / gen["experiment_config"]),
                "--dataset",
                str(out),
                "--out",
                str(split_out),
            ]
        )
        == 0
    )
    assert read_split(split_out).split_id == r["train"]["split_id"]


# --------------------------------------------------------------------------- A5


def _sharing_project(where: Path, owner: Path, change: Any = None) -> Path:
    """A second task over the first project's dataset and encoder inputs, reading the first
    project's stores as its read-only cache."""
    where.mkdir(parents=True)
    (where / "research-project.yaml").write_bytes((owner / "research-project.yaml").read_bytes())

    def rel(p: Path) -> str:
        return os.path.relpath(p, where)

    def second_task(d: dict[str, Any]) -> None:
        d["project"]["id"] = "second-task"
        d["task"] = {
            "id": "synthetic-any-marker",
            "version": "1",
            "type": "binary_classification",
            "classes": ["absent", "present"],
            "positive_class": "present",
        }
        d["labels"] = {
            "field": "her2",
            "missing_label": "exclude",
            "mapping": {"neg": "absent", "pos": "present", "equivocal": "present"},
        }
        d["split"]["seed"] = 3
        d["dataset"] = {"path": rel(owner / "dataset"), "roots": {"wsi": rel(owner / "wsi")}}
        d["extraction"]["encoder"]["checkpoint"]["path"] = rel(owner / "fixture/torch-fixture.pt")
        d["artifacts"]["embedding_cache"] = rel(owner / "artifacts" / "stores")
        if change is not None:
            change(d)

    return edit(where, second_task)


def test_two_tasks_reuse_verified_embeddings_from_a_read_only_cache(
    ran: dict[str, Any], tmp_path: Path
) -> None:
    owner, r = ran["binary"], ran["runs"]["binary"]
    cache = owner / "artifacts" / "stores"
    before = tree(cache)
    project = _sharing_project(tmp_path / "second", owner)
    assert run("init", "--project", str(project))[0] == 0
    code, plan = run("plan", "--project", str(project))
    assert code == 0 and isinstance(plan, dict)
    assert plan["extraction_id"] == r["validate"]["extraction_id"]  # same encoder inputs
    assert plan["science_id"] != r["validate"]["science_id"]  # another task
    assert plan["steps"][1]["cache_candidates"] == r["extract"]["slides"]
    out = pipeline(project)
    # Every slide the first task extracted is reused, verified, from the cache; only the
    # slide this task adds (the excluded value it maps) is extracted into its own root.
    assert out["extract"]["stores"] == {"created": 1, "reused_from_cache": r["extract"]["slides"]}
    own = {p.name for p in (project / "artifacts" / "stores").iterdir()} - {".locks"}
    assert len(own) == 1
    assert tree(cache) == before  # the cache was never written
    first = read_document(ExtractionIndex, owner / r["extract"]["index"], ProjectProvenanceError)
    second = json.loads((project / out["extract"]["index"]).read_text("utf-8"))["body"]
    shared = {s.slide_id: s.store_id for s in first.slides}
    assert {
        s["slide_id"]: s["store_id"] for s in second["slides"] if s["slide_id"] in shared
    } == shared


def test_corrupt_incomplete_and_incompatible_cached_stores_are_refused(
    ran: dict[str, Any], tmp_path: Path
) -> None:
    owner = ran["binary"]
    cache = tmp_path / "cache"
    shutil.copytree(owner / "artifacts" / "stores", cache, ignore=shutil.ignore_patterns(".locks"))
    victims = sorted(p for p in cache.iterdir() if p.is_dir())
    data = victims[0] / "embeddings.npy"
    raw = bytearray(data.read_bytes())
    raw[-1] ^= 0xFF
    data.write_bytes(bytes(raw))
    before = tree(cache)

    def use(d: dict[str, Any]) -> None:
        d["artifacts"]["embedding_cache"] = os.path.relpath(cache, tmp_path / "corrupt")

    project = _sharing_project(tmp_path / "corrupt", owner, use)
    assert run("init", "--project", str(project))[0] == 0
    code, err = run("extract", "--project", str(project))
    assert code == 3 and "EMBEDDING_STORE_CORRUPT" in str(err), err
    assert tree(cache) == before  # refused, never repaired
    assert not list((project / "artifacts" / "runs").glob("extractions/*"))

    # Incomplete: a store whose manifest is missing is not finalized; refused, not resumed.
    raw[-1] ^= 0xFF
    data.write_bytes(bytes(raw))
    (victims[1] / MANIFEST).unlink()
    code, err = run("extract", "--project", str(project))
    assert code == 3 and "not finalized" in str(err), err

    # Incompatible: same image ids, other encoder inputs (patch size) -> other run identities;
    # nothing in the cache is reused, by name or otherwise.
    def other_inputs(d: dict[str, Any]) -> None:
        use(d)
        d["project"]["id"] = "other-inputs"
        for o in d["extraction"]["overrides"]:
            if o["key"] in ("width", "height", "input_px"):
                o["value"] = 32

    (victims[1] / MANIFEST).write_bytes(
        (owner / "artifacts" / "stores" / victims[1].name / MANIFEST).read_bytes()
    )
    other = _sharing_project(tmp_path / "other", owner, other_inputs)
    edit(other, lambda d: d["artifacts"].update(embedding_cache=os.path.relpath(cache, other)))
    assert run("init", "--project", str(other))[0] == 0
    code, plan = run("plan", "--project", str(other))
    assert code == 0 and isinstance(plan, dict) and plan["steps"][1]["cache_candidates"] > 0
    code, out = run("extract", "--project", str(other))
    assert code == 0 and isinstance(out, dict)
    assert "reused_from_cache" not in out["stores"]


# --------------------------------------------------------------------------- A7


def test_relocation_reproduces_every_scientific_identity(
    ran: dict[str, Any], tmp_path: Path
) -> None:
    """A7: the same project in another directory, with fresh artifacts, reproduces the store
    ids, the experiment identity, the checkpoint and the predictions."""
    source, r = ran["binary"], ran["runs"]["binary"]
    moved = tmp_path / "elsewhere" / "deeper"
    shutil.copytree(source, moved, ignore=shutil.ignore_patterns("artifacts"))
    out = pipeline(moved)
    for key in ("config_id", "science_id", "extraction_id"):
        assert out["validate"][key] == r["validate"][key]
    for key in ("experiment_identity", "checkpoint_id", "mil_dataset_digest", "split_id"):
        assert out["train"][key] == r["train"][key]
    a = json.loads((source / r["extract"]["index"]).read_text("utf-8"))["body"]["slides"]
    b = json.loads((moved / out["extract"]["index"]).read_text("utf-8"))["body"]["slides"]
    assert a == b
    pa = source / "artifacts" / "predictions" / r["train"]["experiment_identity"] / "test.json"
    pb = moved / "artifacts" / "predictions" / r["train"]["experiment_identity"] / "test.json"
    assert json.loads(pa.read_text())["digest"] == json.loads(pb.read_text())["digest"]


@pytest.mark.parametrize(
    ("change", "config", "science", "extraction"),
    [
        (lambda d: d["project"].update(id="renamed", display_name="Other"), True, False, False),
        (lambda d: d["artifacts"].update(root="elsewhere"), False, False, False),
        (lambda d: d["provenance"].update(description="other words"), True, False, False),
        (lambda d: d["mil"]["training"].update(seed=99), True, True, False),
        (lambda d: d["split"].update(seed=8), True, True, False),
        (
            lambda d: (
                d["task"].update(classes=["neg", "pos"], positive_class="pos")
                or d["labels"].update(mapping={"neg": "neg", "pos": "pos"})
            ),
            True,
            True,
            False,
        ),
        (
            lambda d: d["extraction"]["overrides"].append(
                {"stage": "plan", "key": "min_tissue_fraction", "value": 0.6}
            ),
            True,
            True,
            True,
        ),
    ],
    ids=[
        "project-name",
        "artifact-root",
        "description",
        "training-seed",
        "split-seed",
        "class-mapping",
        "patch-extraction",
    ],
)
def test_identity_consequences_of_each_change(
    ran: dict[str, Any],
    tmp_path: Path,
    change: Any,
    config: bool,
    science: bool,
    extraction: bool,
) -> None:
    """A7: operational changes never change the scientific identities; task and class mapping
    changes keep the extraction (embeddings stay compatible); encoder-input changes change it."""
    source, base = ran["binary"], ran["runs"]["binary"]["validate"]
    copy = tmp_path / "c"
    shutil.copytree(source, copy, ignore=shutil.ignore_patterns("artifacts"))
    edit(copy, change)
    assert run("init", "--project", str(copy))[0] == 0
    code, now = run("validate", "--project", str(copy))
    assert code == 0 and isinstance(now, dict)
    assert (now["config_id"] != base["config_id"]) == config
    assert (now["science_id"] != base["science_id"]) == science
    assert (now["extraction_id"] != base["extraction_id"]) == extraction


def test_a_new_encoder_checkpoint_changes_the_extraction(
    ran: dict[str, Any], tmp_path: Path
) -> None:
    from tests.project_support import write_checkpoint

    source, base = ran["binary"], ran["runs"]["binary"]["validate"]
    copy = tmp_path / "c"
    shutil.copytree(source, copy, ignore=shutil.ignore_patterns("artifacts"))
    sha = write_checkpoint(copy / "fixture" / "other.pt")
    edit(
        copy,
        lambda d: d["extraction"]["encoder"].update(
            checkpoint={"path": "fixture/other.pt", "sha256": sha}
        ),
    )
    assert run("init", "--project", str(copy))[0] == 0
    code, now = run("validate", "--project", str(copy))
    assert code == 0 and isinstance(now, dict)
    assert now["extraction_id"] != base["extraction_id"]


# --------------------------------------------------------------------------- A8


def test_scientific_limitations_survive_execution_and_reporting(ran: dict[str, Any]) -> None:
    """A8 / C-D5: dataset limitations, split provenance, official versus evaluated test
    membership and the metric unit reach the experiment record and the report."""
    project, r = ran["binary"], ran["runs"]["binary"]
    report = _report(project, r)
    bound = r["validate"]["bound"]
    assert report["metric_unit"] == "slide" and report["patient_identity"] == "declared"
    assert "slide-level" in report["slide_level"]
    pop = report["test_population"]
    assert pop["official"]["slides"] == 6 and pop["evaluated"]["slides"] == 4
    assert pop["official"]["not_evaluated"] == {
        "missing_label": 1,
        "excluded_value": 1,
        "outside_filters": 0,
    }
    assert pop["official"]["membership_digest"] == bound["derivation"]["official_test_digest"]
    assert set(bound["limitations"]) <= set(report["limitations"])
    assert report["split"] == {
        "strategy": "official-test+group-stratified@1",
        "split_id": r["train"]["split_id"],
        "test_partition": "official",
    }
    assert report["model_selection"]["partition"] == "validation"
    assert report["partitions"]["test"]["slides"] == 4

    multi = _report(ran["multiclass"], ran["runs"]["multiclass"])
    assert multi["patient_identity"] == "slide_is_patient"
    assert multi["test_population"]["official"] is None
    assert multi["split"]["test_partition"] == "generated"
    assert any("patient-level leakage" in x for x in multi["limitations"])
    assert any("no claim of patient-level independence" in x for x in multi["limitations"])
    assert any("not an official test set" in x for x in multi["limitations"])


def _resign(path: Path, change: Any) -> None:
    doc = json.loads(path.read_text("utf-8"))
    change(doc["body"])
    doc["digest"] = digest(doc["body"])
    path.write_text(json.dumps(doc), "utf-8")


def test_limitations_cannot_be_dropped_silently(ran: dict[str, Any], tmp_path: Path) -> None:
    """A re-signed record that drops a limitation is refused when the project's artifacts are
    loaded for evaluation or reporting."""
    for name, victim in (("multiclass", "patient-level leakage"), ("binary", "synthetic dataset")):
        copy = tmp_path / name
        shutil.copytree(ran[name], copy)
        r = ran["runs"][name]
        record = copy / r["train"]["experiment_record"]
        _resign(
            record,
            lambda b, v=victim: b.update(limitations=[x for x in b["limitations"] if v not in x]),
        )
        for command in ("evaluate", "report"):
            code, err = run(command, "--project", str(copy))
            assert code == 3 and "PROJECT_PROVENANCE" in str(err), (name, command, err)
    with pytest.raises(ProjectProvenanceError):
        read_document(
            ExperimentRecord,
            tmp_path / "multiclass" / ran["runs"]["multiclass"]["train"]["experiment_record"],
            ProjectProvenanceError,
        )


def test_evaluated_membership_must_match_the_record(ran: dict[str, Any], tmp_path: Path) -> None:
    copy = tmp_path / "b"
    shutil.copytree(ran["binary"], copy)
    r = ran["runs"]["binary"]
    _resign(copy / r["train"]["experiment_record"], lambda b: b.update(evaluated_test_slides=6))
    code, err = run("report", "--project", str(copy))
    assert code == 3 and "PROJECT_PROVENANCE" in str(err)


def test_records_checkpoints_and_predictions_are_bound_together(
    ran: dict[str, Any], tmp_path: Path
) -> None:
    """Evaluation and reporting verify that the experiment record, the selected checkpoint, the
    predictions and the evaluation record belong together: a consistently re-signed artifact
    that no longer matches is refused."""
    r = ran["runs"]["binary"]
    experiment = r["train"]["experiment_identity"]
    record = Path(r["train"]["experiment_record"])
    cases: dict[str, tuple[Path, Any, tuple[str, ...]]] = {
        "checkpoint": (
            record,
            lambda b: b.update(checkpoint_id="pai-ckpt-" + "0" * 32),
            ("evaluate", "report"),
        ),
        "predictions": (
            Path("artifacts") / "predictions" / experiment / "test.json",
            lambda b: b.update(limitations=[*b["limitations"], "tampered"]),
            ("report",),
        ),
        "evaluation": (
            record.with_name(record.stem + "-evaluation.json"),
            lambda b: b.update(experiment_record_digest="0" * 64),
            ("evaluate", "report"),
        ),
    }
    for name, (victim, change, commands) in cases.items():
        copy = tmp_path / name
        shutil.copytree(ran["binary"], copy)
        _resign(copy / victim, change)
        for command in commands:
            code, err = run(command, "--project", str(copy))
            assert code == 3 and "PROJECT_PROVENANCE" in str(err), (name, command, err)


def test_finalized_reports_are_never_replaced(ran: dict[str, Any], tmp_path: Path) -> None:
    """Repeated reporting accepts an identical finalized report and refuses (without writing)
    when a different one already occupies its location."""
    copy = tmp_path / "b"
    shutil.copytree(ran["binary"], copy)
    report = copy / ran["runs"]["binary"]["report"]["report"]
    assert run("report", "--project", str(copy))[0] == 0
    _resign(report, lambda b: b.update(config_id="0" * 64))
    tampered = report.read_bytes()
    code, err = run("report", "--project", str(copy))
    assert code == 3 and "EXPERIMENT_CONFLICT" in str(err), err
    assert report.read_bytes() == tampered


def test_extraction_requires_the_declared_checkpoint(ran: dict[str, Any], tmp_path: Path) -> None:
    """The declared checkpoint SHA-256 authorizes extraction only for those exact bytes: other
    checkpoint bytes are refused before any store is written, and the unsubstituted example
    token is not a digest at all (refused when the project is loaded)."""
    from tests.project_support import SHA_TOKEN, write_checkpoint

    copy = tmp_path / "other"
    shutil.copytree(ran["binary"], copy, ignore=shutil.ignore_patterns("artifacts"))
    fixture = copy / "fixture" / "torch-fixture.pt"
    write_checkpoint(fixture.with_name("replacement.pt"))  # same weights, other archive prefix
    fixture.with_name("replacement.pt").replace(fixture)
    assert run("init", "--project", str(copy))[0] == 0
    code, err = run("extract", "--project", str(copy))
    assert code == 3 and "differs from the declared" in str(err), err
    assert not list((copy / "artifacts" / "stores").glob("pai-*"))

    edit(copy, lambda d: d["extraction"]["encoder"]["checkpoint"].update(sha256=SHA_TOKEN))
    for command in ("validate", "extract"):
        code, err = run(command, "--project", str(copy))
        assert code == 3 and "must be 64 hex" in str(err), (command, err)


# --------------------------------------------------------------------------- A9


def test_missing_prerequisites_are_never_run_implicitly(tmp_path: Path) -> None:
    project = materialize(EXAMPLES / "synthetic-multiclass", tmp_path / "p")
    assert run("validate", "--project", str(project))[0] == 4  # init first
    assert run("init", "--project", str(project))[0] == 0
    for command in ("train", "evaluate", "report"):
        code, err = run(command, "--project", str(project))
        assert code == 4 and "PROJECT_PREREQUISITE" in str(err), (command, err)
    assert not list((project / "artifacts" / "stores").glob("pai-*"))
    assert run("extract", "--project", str(project))[0] == 0
    for command in ("evaluate", "report"):  # no checkpoint: never trained by these commands
        code, err = run(command, "--project", str(project))
        assert code == 4 and "run train" in str(err), (command, err)
    assert not list((project / "artifacts" / "checkpoints").glob("pai-*"))
    assert run("train", "--project", str(project))[0] == 0
    code, err = run("report", "--project", str(project))
    assert code == 4 and "run evaluate" in str(err)


def test_a_failed_extraction_publishes_no_index_and_restarts_safely(tmp_path: Path) -> None:
    """A9: a slide whose bytes differ from the pinned SHA-256 stops extraction; slides already
    finalized stay valid and are reused (not re-encoded) on restart; a store left without its
    manifest resumes from its verified chunks; no extraction index exists until every slide is
    finalized."""
    project = materialize(EXAMPLES / "synthetic-multiclass", tmp_path / "p")
    assert run("init", "--project", str(project))[0] == 0
    victim = project / "wsi" / "LU-05.czi"
    original = victim.read_bytes()
    victim.write_bytes(original + b"\0")
    code, err = run("extract", "--project", str(project))
    assert code == 3 and "JOB_INPUT_INTEGRITY" in str(err), err
    assert not list((project / "artifacts" / "runs").glob("extractions/*"))
    finalized = [
        p for p in (project / "artifacts" / "stores").glob("pai-*") if (p / MANIFEST).exists()
    ]
    assert len(finalized) == 5  # LU-00 .. LU-04, before the modified slide
    (finalized[0] / MANIFEST).unlink()  # an interrupted finalization
    outcome = finished(project, "extract")
    assert outcome["outcome"] == "refused" and outcome["code"] == "JOB_INPUT_INTEGRITY"
    victim.write_bytes(original)
    code, out = run("extract", "--project", str(project))
    assert code == 0 and isinstance(out, dict)
    assert out["stores"] == {"created": 19, "resumed": 1, "reused_in_project": 4}


def test_a_busy_project_fails_fast(ran: dict[str, Any]) -> None:
    from domain.research_project import ProjectIdentity
    from infrastructure.project_workspace import project_lock, resolve_layout
    from infrastructure.research_project_sources import load_project

    project = ran["multiclass"]
    sources = load_project(project / "research-project.yaml")
    with project_lock(resolve_layout(sources), sources.identity):
        code, err = run("train", "--project", str(project))
    assert code == 5 and "PROJECT_BUSY" in str(err)
    assert isinstance(sources.identity, ProjectIdentity)


def test_an_interrupted_training_publishes_nothing_and_restarts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A9: training that dies at publication leaves no checkpoint and no experiment record; the
    next `train` restarts from the beginning (SPEC-009 N-8: never resumed)."""
    from infrastructure.mil_artifacts import DirectoryCheckpointStore

    project = materialize(EXAMPLES / "synthetic-multiclass", tmp_path / "p")
    for command in ("init", "extract"):
        assert run(command, "--project", str(project))[0] == 0
    calls: list[int] = []
    original = DirectoryCheckpointStore._publish

    def dies(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        raise KeyboardInterrupt("simulated interruption before the checkpoint is published")

    monkeypatch.setattr(DirectoryCheckpointStore, "_publish", dies)
    with pytest.raises(KeyboardInterrupt):
        run("train", "--project", str(project))
    assert calls
    assert not list((project / "artifacts" / "checkpoints").glob("pai-*"))
    assert not list((project / "artifacts" / "runs" / "experiments").glob("*/*.json"))
    assert finished(project, "train")["code"] == "INTERRUPTED"
    monkeypatch.setattr(DirectoryCheckpointStore, "_publish", original)
    code, out = run("train", "--project", str(project))
    assert code == 0 and isinstance(out, dict) and not out["reused_checkpoint"]
