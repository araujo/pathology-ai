"""Explicit GPU grants of independent researcher instances (SPEC-010 Unit 010-004, F-10-1, D-15;
ADR-010B D2, D3, D8). Used by the SPEC-009 supervisor's instance profile only
(`pathology-ai-orchestrate run|reconcile` with `$PATHOLOGY_AI_INSTANCE_ROOT`); research projects
run on CPU and never import this module.

Two restrictions may exist: the notebook environment's `CUDA_VISIBLE_DEVICES` (an empty value or
`-1` grants none) and the instance grant file `<instance root>/gpu-grant.yaml`
(`pathology-ai.gpu-grant/1`: GPU UUIDs and an optional statement). The effective grant:

* both present: the file must lie inside the environment's set; a GPU outside it is a conflict
  and refused (never dropped silently), so a file can only narrow the environment;
* one present: that one;
* none present: **zero GPUs** (never every GPU `nvidia-smi` lists).

A request is `none`, `all` (the whole effective grant; refused when the grant is empty) or a
count no larger than the grant. Physical indexes and UUIDs in a request are refused: the grant
decides which devices. There is no fallback to CPU. Trust boundary: the notebook's resource
allocator decides what a researcher may use; the grant file is the researcher's statement of that
allocation, not proof of authorization or of exclusive ownership, and is not verified against the
allocator. The framework only narrows what it is given. Inventories come from `nvidia-smi` in a
subprocess (or the `$PATHOLOGY_AI_NVIDIA_SMI` fake); CUDA is never initialized.

Locks: an instance uses its private namespace `<instance root>/locks` (private mode, created 0700);
it coordinates the processes of that instance only, never researchers.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from domain.errors import GpuGrantError, InstancePreflightError, JobSpecError
from domain.orchestration import normalize_gpu_uuid
from infrastructure.gpu_inventory import (
    DEVICE_LOCK_DIR_ENV,
    DeviceLockMode,
    GpuDevice,
    restrict_to_visible,
    validate_namespace,
)
from infrastructure.instance import LOCKS

GRANT_FILE = "gpu-grant.yaml"
GRANT_SCHEMA = "pathology-ai.gpu-grant/1"


def instance_lock_dir(root: Path, environ: Mapping[str, str] | None = None) -> Path:
    """`<root>/locks`. A different `$PATHOLOGY_AI_DEVICE_LOCK_DIR` is a conflict (refused)."""
    env = os.environ if environ is None else environ
    locks = root / LOCKS
    declared = env.get(DEVICE_LOCK_DIR_ENV)
    if declared and Path(declared).resolve() != locks:
        raise InstancePreflightError(
            f"${DEVICE_LOCK_DIR_ENV} points outside the instance ({declared}); an instance uses "
            f"its private namespace {locks} (unset the variable or set it to that path)"
        )
    return locks


def ensure_lock_namespace(root: Path, environ: Mapping[str, str] | None = None) -> Path:
    """The instance's private lock namespace, created 0700 when absent and validated."""
    locks = instance_lock_dir(root, environ)
    validate_namespace(locks, DeviceLockMode.PRIVATE)
    return locks


@dataclass(frozen=True, slots=True)
class GpuGrant:
    devices: tuple[GpuDevice, ...]
    sources: tuple[str, ...]  # "CUDA_VISIBLE_DEVICES", "grant file"; empty: no explicit grant
    statement: str | None = None

    def summary(self) -> dict[str, object]:
        return {
            "granted": len(self.devices),
            "uuids": [d.uuid for d in self.devices],
            "sources": list(self.sources) or ["none: zero GPUs without an explicit grant"],
            "statement": self.statement,
            "note": "a grant records an allocation; it is not proof of authorization or of "
            "exclusive ownership",
        }


def read_grant_file(path: Path) -> tuple[tuple[str, ...], str | None]:
    """The UUIDs a grant file lists (normalized, in order) and its optional statement."""
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise GpuGrantError(f"{path.name} is unreadable: {exc}") from None
    if not isinstance(doc, dict) or set(doc) - {"schema", "gpus", "statement"}:
        raise GpuGrantError(
            f"{path.name} must be a mapping with keys schema, gpus and optional statement"
        )
    if doc.get("schema") != GRANT_SCHEMA:
        raise GpuGrantError(f"{path.name}: schema must be {GRANT_SCHEMA}")
    gpus = doc.get("gpus")
    if not isinstance(gpus, list) or not all(isinstance(g, str) for g in gpus):
        raise GpuGrantError(f"{path.name}: gpus must be a list of GPU UUIDs (may be empty)")
    try:
        uuids = tuple(normalize_gpu_uuid(g) for g in gpus)
    except JobSpecError as exc:
        raise GpuGrantError(
            f"{path.name}: {exc}; list GPU UUIDs (indexes depend on the environment)"
        ) from None
    if len(set(uuids)) != len(uuids):
        raise GpuGrantError(f"{path.name} lists a GPU twice")
    statement = doc.get("statement")
    if statement is not None and not isinstance(statement, str):
        raise GpuGrantError(f"{path.name}: statement must be text")
    return uuids, statement


def effective_grant(
    devices: tuple[GpuDevice, ...], visible: str | None, grant_file: Path | None
) -> GpuGrant:
    """The GPUs this instance may use (module docstring). `devices` is the full inventory."""
    sources: list[str] = []
    allowed: tuple[GpuDevice, ...] | None = None
    if visible is not None:
        try:
            allowed = restrict_to_visible(devices, visible)
        except JobSpecError as exc:
            raise GpuGrantError(f"CUDA_VISIBLE_DEVICES: {exc}") from None
        sources.append("CUDA_VISIBLE_DEVICES")
    statement = None
    if grant_file is not None and grant_file.exists():
        uuids, statement = read_grant_file(grant_file)
        known = {d.uuid: d for d in devices}
        unknown = [u for u in uuids if u not in known]
        if unknown:
            raise GpuGrantError(
                f"{grant_file.name} names GPUs this host does not report: {unknown}"
            )
        if allowed is not None:
            outside = [u for u in uuids if u not in {d.uuid for d in allowed}]
            if outside:
                raise GpuGrantError(
                    f"{grant_file.name} names GPUs outside CUDA_VISIBLE_DEVICES: {outside}; a "
                    "grant file can only narrow the environment's grant, never widen it"
                )
        allowed = tuple(known[u] for u in uuids)
        sources.append("grant file")
    return GpuGrant(allowed or (), tuple(sources), statement)


def select_gpus(grant: GpuGrant, request: str) -> tuple[GpuDevice, ...]:
    """`none`, `all` or a count, within `grant`. Never a physical identifier, never CPU instead."""
    text = request.strip()
    if text == "none":
        return ()
    if text == "all":
        if not grant.devices:
            raise GpuGrantError(
                "--gpus all: no GPU is granted to this instance (set CUDA_VISIBLE_DEVICES from "
                f"the notebook's allocation or write {GRANT_FILE}); request none for CPU-only "
                "work. There is no fallback to CPU"
            )
        return grant.devices
    if text.isdigit():
        n = int(text)
        if n > len(grant.devices):
            raise GpuGrantError(
                f"{n} GPU(s) requested but this instance is granted {len(grant.devices)}; "
                "requests above the grant are refused (no silent downgrade, no CPU fallback)"
            )
        return grant.devices[:n]
    raise GpuGrantError(
        f"GPU request {request!r}: an instance requests none, all or a count; physical GPU "
        "indexes and UUIDs are not accepted (the grant decides which devices)"
    )
