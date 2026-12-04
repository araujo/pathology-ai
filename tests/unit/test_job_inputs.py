"""SPEC-009 Unit 004 O-C1: binding and snapshotting MIL inputs (files only; no training)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from domain.errors import JobInputIntegrityError
from domain.orchestration import MILWork
from infrastructure.job_inputs import (
    SNAPSHOT,
    bind_mil_inputs,
    load_verified,
    snapshot_mil_inputs,
)
from tests.orchestration_support import REPO_ROOT


def _config(d: Path, external_split: bool = True) -> Path:
    (d / "labels.csv").write_text(
        "slide_id,store_id,label,group_id,cohort,site,status,status_reason\n"
        "s1,pai-emb-" + "0" * 32 + ",negative,s1,c,x,eligible,\n"
    )
    (d / "split.csv").write_text("slide_id,partition\ns1,train\n")
    text = (REPO_ROOT / "projects/examples/spec009/mil-v2-cpu.yaml").read_text()
    if external_split:
        text = text.replace(
            "  strategy: group-stratified@1\n  seed: 7\n"
            "  fractions: {train: 0.6, validation: 0.2, test: 0.2}\n",
            "  strategy: external@1\n  file: split.csv\n",
        )
    (d / "mil.yaml").write_text(text)
    return d / "mil.yaml"


def _attempt(tmp: Path) -> Path:
    d = tmp / "attempt"  # an attempt directory always exists before the worker runs
    d.mkdir(exist_ok=True)
    return d


def _work(config: Path) -> MILWork:
    sha, inputs = bind_mil_inputs(config)
    return MILWork(sha, inputs, ("/stores",), "/out")


def test_every_referenced_input_is_bound(tmp_path: Path) -> None:
    work = _work(_config(tmp_path))
    assert [r for r, _ in work.inputs] == ["labels", "split"]
    (tmp_path / "g").mkdir()
    generated = _work(_config(tmp_path / "g", external_split=False))
    assert [r for r, _ in generated.inputs] == ["labels"]


def test_snapshot_reads_once_and_consumes_only_private_copies(tmp_path: Path) -> None:
    config = _config(tmp_path)
    work = _work(config)
    cfg = snapshot_mil_inputs(work, config, _attempt(tmp_path))
    copies = tmp_path / "attempt" / SNAPSHOT
    assert cfg.labels == copies / "labels.csv" and cfg.split.file == copies / "split.csv"
    original = (tmp_path / "labels.csv").read_bytes()
    (tmp_path / "labels.csv").write_text("tampered\n")
    assert cfg.labels.read_bytes() == original  # the copy is what training reads
    assert not os.access(cfg.labels, os.W_OK)
    assert load_verified(work, config) is None  # the originals no longer verify
    reread = load_verified(
        work,
        config,
        config_copy=copies / "config.yaml",
        sources={"labels": copies / "labels.csv", "split": copies / "split.csv"},
    )
    assert reread is not None  # the attempt's copies still do


@pytest.mark.parametrize("target", ["mil.yaml", "labels.csv", "split.csv"])
def test_a_changed_input_is_refused(tmp_path: Path, target: str) -> None:
    config = _config(tmp_path)
    work = _work(config)
    with open(tmp_path / target, "a") as f:
        f.write("\n# changed\n")
    with pytest.raises(JobInputIntegrityError):
        snapshot_mil_inputs(work, config, _attempt(tmp_path))


def test_a_reference_set_other_than_the_bound_one_is_refused(tmp_path: Path) -> None:
    config = _config(tmp_path)
    sha, inputs = bind_mil_inputs(config)
    unbound_split = MILWork(sha, tuple(i for i in inputs if i[0] == "labels"), ("/s",), "/o")
    with pytest.raises(JobInputIntegrityError, match="references inputs"):
        snapshot_mil_inputs(unbound_split, config, _attempt(tmp_path))
