"""The reviewed registry of engineering hardware-validation authorizations (SPEC-009 Q-N1).

`projects/spec009/hardware-validation-authorizations.yaml` is the only source. An authorization
is looked up by id; anything not listed, malformed, or of another purpose is refused. There is no
bypass flag. Authorizations enable *engineering* CUDA validation only (Unit 005); production
scientific CUDA execution stays prohibited until G9-GPU-VALIDATION.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from domain.errors import DomainError, ExecutionProfileUnqualifiedError
from domain.execution import HardwareValidationAuthorization

REGISTRY = Path("projects") / "spec009" / "hardware-validation-authorizations.yaml"
SCHEMA = "pathology-ai.hardware-validation-authorizations/1"


def load_authorizations(root: Path) -> dict[str, HardwareValidationAuthorization]:
    path = Path(root) / REGISTRY
    try:
        doc: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ExecutionProfileUnqualifiedError(
            f"authorization registry unreadable: {exc}"
        ) from None
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise ExecutionProfileUnqualifiedError(f"authorization registry must declare {SCHEMA}")
    entries = doc.get("authorizations")
    if not isinstance(entries, list):
        raise ExecutionProfileUnqualifiedError("authorizations must be a list")
    out: dict[str, HardwareValidationAuthorization] = {}
    for e in entries:
        if not isinstance(e, dict) or set(e) != {
            "id",
            "purpose",
            "device_kinds",
            "approved_by",
            "approved_on",
            "reference",
        }:
            raise ExecutionProfileUnqualifiedError(f"malformed authorization entry {e!r}")
        try:
            auth = HardwareValidationAuthorization(
                authorization_id=str(e["id"]),
                purpose=str(e["purpose"]),
                device_kinds=tuple(str(k) for k in e["device_kinds"]),
                approved_by=str(e["approved_by"]),
                approved_on=str(e["approved_on"]),
                reference=str(e["reference"]),
            )
        except DomainError as exc:
            raise ExecutionProfileUnqualifiedError(f"invalid authorization: {exc}") from None
        if auth.authorization_id in out:
            raise ExecutionProfileUnqualifiedError(
                f"duplicate authorization {auth.authorization_id}"
            )
        out[auth.authorization_id] = auth
    return out


def hardware_validation_authorization(
    root: Path, authorization_id: str
) -> HardwareValidationAuthorization:
    """The approved authorization `authorization_id`, or a typed refusal."""
    found = load_authorizations(root).get(authorization_id)
    if found is None:
        raise ExecutionProfileUnqualifiedError(
            f"hardware-validation authorization {authorization_id!r} is not in the reviewed "
            f"registry {REGISTRY}"
        )
    return found
