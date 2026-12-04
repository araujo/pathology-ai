"""Scientific input integrity for orchestrated MIL jobs (SPEC-009 Unit 004, review O-C1).

**At submission** the configuration file and every external file it references are hashed and
bound into the job specification by role: `labels` always, `split` for an external split.
`mil-experiment-config/2` references no other external scientific input. Embedding stores are
artifacts, bound through their identities, the prerequisite verification and the dataset digest.

**In the worker** (`snapshot_mil_inputs`) each input is read exactly once into memory:
- its SHA-256 is verified against the binding;
- the verified bytes are written to a private, read-only copy in the attempt directory;
- **only that copy is consumed**, and the configuration is parsed from the verified bytes.

A change to an original file after verification therefore cannot reach training (no
verification-to-consumption race). Anything that differs from the binding, or a reference set
that differs from the bound roles, is refused with `JOB_INPUT_INTEGRITY`. Labels and splits are
never regenerated or substituted.
"""

from __future__ import annotations

import dataclasses
import hashlib
import os
from pathlib import Path

from domain.errors import JobInputIntegrityError
from domain.orchestration import MILWork
from infrastructure.durable import write_new
from infrastructure.mil_config import MILExperimentConfig, load_experiment_config

SNAPSHOT = "inputs"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def referenced_inputs(cfg: MILExperimentConfig) -> dict[str, Path]:
    """Every external scientific input a MIL configuration references, by role."""
    refs = {"labels": Path(cfg.labels)}
    if cfg.split.file is not None:
        refs["split"] = Path(cfg.split.file)
    return refs


def _read(path: Path, role: str) -> bytes:
    try:
        return Path(path).read_bytes()
    except OSError as exc:
        raise JobInputIntegrityError(f"the {role} input cannot be read: {exc}") from None


def bind_mil_inputs(config: Path) -> tuple[str, tuple[tuple[str, str], ...]]:
    """(configuration SHA-256, ((role, SHA-256), …)) for a job specification."""
    raw = _read(config, "configuration")
    cfg = load_experiment_config(config, source_bytes=raw)
    return _sha256(raw), tuple(
        sorted((role, _sha256(_read(p, role))) for role, p in referenced_inputs(cfg).items())
    )


def load_verified(
    work: MILWork,
    config: Path,
    *,
    config_copy: Path | None = None,
    sources: dict[str, Path] | None = None,
) -> MILExperimentConfig | None:
    """The configuration re-pointed at input files that still carry exactly the bound bytes, or
    None. Bytes come from `config_copy` / `sources` (an attempt's verified copies) when given,
    else from the originals; relative references always resolve against `config`."""
    try:
        raw = Path(config_copy or config).read_bytes()
        if _sha256(raw) != work.config_sha256:
            return None
        cfg = load_experiment_config(config, source_bytes=raw)
        refs = referenced_inputs(cfg)
        if set(refs) != {r for r, _ in work.inputs}:
            return None
        chosen = {role: (sources or {}).get(role, refs[role]) for role in refs}
        for role, sha in work.inputs:
            if _sha256(Path(chosen[role]).read_bytes()) != sha:
                return None
    except Exception:  # noqa: BLE001 - anything unreadable or unparsable is not verified
        return None
    split = cfg.split
    if "split" in chosen:
        split = dataclasses.replace(split, file=chosen["split"])
    return dataclasses.replace(cfg, labels=chosen["labels"], split=split)


def snapshot_mil_inputs(work: MILWork, config: Path, directory: Path) -> MILExperimentConfig:
    """The configuration, re-pointed at verified private copies of its bound inputs."""
    raw = _read(config, "configuration")
    if _sha256(raw) != work.config_sha256:
        raise JobInputIntegrityError("the MIL configuration changed since submission")
    cfg = load_experiment_config(config, source_bytes=raw)
    refs = referenced_inputs(cfg)
    bound = dict(work.inputs)
    if set(refs) != set(bound):
        raise JobInputIntegrityError(
            f"the configuration references inputs {sorted(refs)}, but the job bound "
            f"{sorted(bound)}; resubmit"
        )
    directory = Path(directory) / SNAPSHOT
    directory.mkdir(mode=0o700)
    write_new(directory / "config.yaml", raw)
    copies: dict[str, Path] = {}
    for role, path in sorted(refs.items()):
        data = _read(path, role)
        if _sha256(data) != bound[role]:
            raise JobInputIntegrityError(f"the {role} input changed since submission")
        copy = directory / f"{role}{path.suffix}"
        write_new(copy, data)
        os.chmod(copy, 0o400)
        copies[role] = copy
    os.chmod(directory / "config.yaml", 0o400)
    split = cfg.split
    if "split" in copies:
        split = dataclasses.replace(split, file=copies["split"])
    return dataclasses.replace(cfg, labels=copies["labels"], split=split)


def snapshot_sources(directory: Path) -> tuple[Path | None, dict[str, Path]]:
    """An attempt's verified copies (configuration, inputs by role), if it made them."""
    base = Path(directory) / SNAPSHOT
    if not base.is_dir():
        return None, {}
    config = base / "config.yaml"
    inputs = {p.stem: p for p in base.iterdir() if p.is_file() and p.stem in ("labels", "split")}
    return (config if config.is_file() else None), inputs
