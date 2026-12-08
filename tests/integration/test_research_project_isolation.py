"""SPEC-010 Unit 002 A6: project isolation (application level; not operating-system security).

Path traversal, symbolic-link escapes, overlapping project roots, two projects claiming one
artifact root, concurrent initialization, incompatible existing metadata, and writes reaching a
read-only cache. SYNTHETIC projects only.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pylibCZIrw.czi", reason="optional extra pathology-ai[czi]")
pytest.importorskip("torch", reason="optional extra pathology-ai[embedding]")

from domain.hashing import digest  # noqa: E402
from tests.conftest import REPO_ROOT  # noqa: E402
from tests.project_support import (  # noqa: E402
    EXAMPLES,
    edit,
    materialize,
    run,
    tree,
    variant,
)

pytestmark = pytest.mark.filterwarnings("error")


@pytest.fixture(scope="module")
def shared(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return materialize(EXAMPLES / "synthetic-multiclass", tmp_path_factory.mktemp("iso") / "m")


def isolation(project: Path, command: str = "init", text: str = "") -> str:
    code, err = run(command, "--project", str(project))
    assert code == 3 and ": PROJECT_ISOLATION: " in str(err), err
    assert text in str(err), err
    return str(err)


@pytest.mark.parametrize(
    ("root", "text"),
    [
        ("../outside", "resolves outside the project directory"),
        ("artifacts/../../outside", "resolves outside the project directory"),
        (".", "project directory itself"),
        ("/tmp/pathology-ai-escape", "relative path inside the project directory"),
        ("${HOME}", "relative path inside the project directory"),
    ],
    ids=["dotdot", "nested-dotdot", "self", "absolute", "env"],
)
def test_artifact_roots_never_escape_the_project(
    shared: Path, tmp_path: Path, root: str, text: str
) -> None:
    project = variant(shared, tmp_path / "p", lambda d: d["artifacts"].update(root=root))
    for command in ("init", "validate", "extract"):
        isolation(project, command, text)
    assert not (tmp_path / "outside").exists()


def test_symbolic_link_escapes_are_refused(shared: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    project = variant(shared, tmp_path / "p")
    (project / "artifacts").symlink_to(outside, target_is_directory=True)
    isolation(project, "init", "resolves outside the project directory")
    assert list(outside.iterdir()) == []

    # An artifact directory replaced by a link after initialization is refused before work.
    other = variant(shared, tmp_path / "q")
    assert run("init", "--project", str(other))[0] == 0
    stores = other / "artifacts" / "stores"
    stores.rmdir()
    stores.symlink_to(outside, target_is_directory=True)
    for command in ("extract", "validate"):
        isolation(other, command, "resolves outside the root")
    assert list(outside.iterdir()) == []


def test_overlapping_project_roots_are_refused(shared: Path, tmp_path: Path) -> None:
    outer = variant(shared, tmp_path / "outer")
    assert run("init", "--project", str(outer))[0] == 0
    inner = variant(shared, outer / "nested")
    isolation(inner, "init", "inside another research project")
    inside_artifacts = variant(shared, outer / "artifacts" / "sub")
    isolation(inside_artifacts, "validate", "inside another research project")


def test_two_projects_never_share_an_artifact_root(shared: Path, tmp_path: Path) -> None:
    a = variant(shared, tmp_path / "a")
    assert run("init", "--project", str(a))[0] == 0
    before = tree(a / "artifacts")
    # Through a relative path, or through a link: both resolve outside the second project.
    b = variant(shared, tmp_path / "b", lambda d: d["artifacts"].update(root="../a/artifacts"))
    isolation(b, "init", "resolves outside")
    c = variant(shared, tmp_path / "c")
    (c / "artifacts").symlink_to(a / "artifacts", target_is_directory=True)
    isolation(c, "init", "resolves outside")
    # A copied root keeps its owner: another project id is refused, never adopted.
    d = variant(shared, tmp_path / "d", lambda doc: doc["project"].update(id="another"))
    (d / "artifacts" / ".project").mkdir(parents=True)
    (d / "artifacts" / ".project" / "owner.json").write_bytes(
        (a / "artifacts" / ".project" / "owner.json").read_bytes()
    )
    for command in ("init", "validate", "extract"):
        isolation(d, command, "belongs to project 'synthetic-multiclass'")
    assert tree(a / "artifacts") == before


def test_incompatible_existing_metadata_is_never_adopted(shared: Path, tmp_path: Path) -> None:
    garbage = variant(shared, tmp_path / "g")
    (garbage / "artifacts" / ".project").mkdir(parents=True)
    owner = garbage / "artifacts" / ".project" / "owner.json"
    owner.write_text('{"body": {"project_id": "x"}, "digest": "0"}', "utf-8")
    isolation(garbage, "init", "incompatible project metadata")
    body = {"schema": "pathology-ai.project-owner/1", "project_id": "synthetic-multiclass"}
    owner.write_text(json.dumps({"body": body, "digest": digest(body)}), "utf-8")
    assert run("init", "--project", str(garbage))[0] == 0  # a valid marker is accepted

    foreign = variant(shared, tmp_path / "f")
    (foreign / "artifacts").mkdir()
    (foreign / "artifacts" / "results.csv").write_text("not ours\n", "utf-8")
    isolation(foreign, "init", "never claimed")
    assert (foreign / "artifacts" / "results.csv").read_text("utf-8") == "not ours\n"


def test_initialization_never_overwrites_and_is_idempotent(shared: Path, tmp_path: Path) -> None:
    empty = tmp_path / "new-project"
    code, out = run("init", "--project", str(empty))
    assert code == 0 and isinstance(out, dict) and out["status"] == "template-written"
    template = (empty / "research-project.yaml").read_bytes()
    assert b"TEMPLATE" in template and b"id: new-project" in template
    code, err = run("init", "--project", str(empty))  # the unedited template is not valid
    assert code == 3 and (empty / "research-project.yaml").read_bytes() == template
    assert not (empty / "artifacts").exists()

    project = variant(shared, tmp_path / "p")
    original = (project / "research-project.yaml").read_bytes()
    code, first = run("init", "--project", str(project))
    assert code == 0 and isinstance(first, dict) and ".project" in first["created"]
    code, second = run("init", "--project", str(project))
    assert code == 0 and isinstance(second, dict) and second["created"] == []
    assert (project / "research-project.yaml").read_bytes() == original


def test_concurrent_initialization_claims_the_root_once(shared: Path, tmp_path: Path) -> None:
    project = variant(shared, tmp_path / "p")
    code = "import sys; from cli import project_main; sys.exit(project_main(sys.argv[1:]))"
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", code, "init", "--project", str(project)],
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for _ in range(6)
    ]
    results = [(p.returncode, err) for p in procs for _, err in [p.communicate(timeout=120)]]
    codes = [c for c, _ in results]
    assert set(codes) <= {0, 5} and 0 in codes, results
    assert all(b"PROJECT_BUSY" in err for c, err in results if c == 5)
    owner = json.loads((project / "artifacts" / ".project" / "owner.json").read_text("utf-8"))
    assert owner["body"]["project_id"] == "synthetic-multiclass"
    leftovers = [p for p in (project / "artifacts").rglob(".*.tmp")]
    assert leftovers == []


@pytest.mark.parametrize(
    ("change", "text"),
    [
        (lambda d: d["artifacts"].update(embedding_cache="artifacts/stores"), "embedding_cache"),
        (lambda d: d["artifacts"].update(embedding_cache="missing-cache"), "not an existing"),
        (lambda d: d["dataset"]["roots"].update(wsi="."), "dataset.roots.wsi overlaps"),
    ],
    ids=["cache-inside", "cache-missing", "source-contains-root"],
)
def test_inputs_and_outputs_are_disjoint(
    shared: Path, tmp_path: Path, change: Any, text: str
) -> None:
    project = variant(shared, tmp_path / "p", change)
    isolation(project, "init", text)


def test_a_read_only_cache_is_never_written(shared: Path, tmp_path: Path) -> None:
    """The cache is consumed through read-only opens: extraction, training, evaluation and
    reporting succeed with the cache made unwritable, and its tree is unchanged."""
    owner = variant(shared, tmp_path / "owner")
    for command in ("init", "extract"):
        assert run(command, "--project", str(owner))[0] == 0
    cache = owner / "artifacts" / "stores"
    reader = variant(
        shared,
        tmp_path / "reader",
        lambda d: (
            d["artifacts"].update(embedding_cache=os.path.relpath(cache, tmp_path / "reader"))
            or d["project"].update(id="reader")
            or d["split"].update(seed=5)
        ),
    )
    before = tree(cache)
    paths = [cache, *cache.rglob("*")]
    modes = {p: p.stat().st_mode for p in paths if not p.is_symlink()}
    try:
        for p in modes:
            p.chmod(stat.S_IMODE(modes[p]) & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        outputs: dict[str, Any] = {}
        for command in ("init", "extract", "train", "evaluate", "report"):
            code, out = run(command, "--project", str(reader))
            assert code == 0, (command, out)
            outputs[command] = out
    finally:
        for p, mode in modes.items():
            p.chmod(stat.S_IMODE(mode))
    assert outputs["extract"]["stores"] == {"reused_from_cache": 24}
    assert tree(cache) == before
    assert not [p for p in (reader / "artifacts" / "stores").iterdir() if p.name.startswith("pai")]


def test_the_project_service_cannot_reach_host_gpus() -> None:
    """C-D1 / F-10-1: the research project path imports no GPU inventory, supervisor or worker,
    so it cannot select every host GPU before Unit 010-004 enforces explicit grants."""
    import ast

    for relative in (
        "infrastructure/research_project_service.py",
        "infrastructure/project_workspace.py",
        "infrastructure/research_project_sources.py",
        "domain/research_project.py",
    ):
        tree_ = ast.parse((REPO_ROOT / relative).read_text("utf-8"))
        names: set[str] = set()
        for node in ast.walk(tree_):
            if isinstance(node, ast.Import):
                names.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module)
        forbidden = {
            "infrastructure.gpu_inventory",
            "infrastructure.supervisor",
            "infrastructure.worker",
            "infrastructure.worker_processes",
        }
        assert not names & forbidden, relative


def test_cuda_requests_are_refused_at_validate(shared: Path, tmp_path: Path) -> None:
    project = variant(shared, tmp_path / "p", lambda d: d["resources"].update(device="cuda"))
    code, err = run("validate", "--project", str(project))
    assert code == 3 and "PROJECT_CONTRACT" in str(err) and "no fallback to CPU" in str(err)
    edit(project, lambda d: d["resources"].update(device="cpu", gpus=2))
    code, err = run("validate", "--project", str(project))
    assert code == 3 and "Unit 010-004" in str(err)
