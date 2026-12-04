"""The reviewed registry of engineering hardware-validation authorizations (SPEC-009 Q-N1).

`projects/spec009/hardware-validation-authorizations.yaml` is the only source. An authorization
is looked up by id; anything not listed, malformed, or of another purpose is refused. There is no
bypass flag. Authorizations enable *engineering* CUDA validation only (Unit 005); production
scientific CUDA execution stays prohibited until G9-GPU-VALIDATION.

**Campaign binding (Unit 005-A, Q-V2).** An entry may carry a `campaign` mapping that binds the
validation campaign: the approved code revision, permitted execution profiles and devices, input
fixture and encoder checkpoint identities, authorized operations, slide/patch/GPU-hour/storage
limits, a validity window and the artifact retention policy. It never permits scientific cohort
training (`scientific_training: false` is required). Outside its validity window the entry is
refused here; the hardware-validation harness (`tests/hardware_support.py`) enforces the rest
before each hardware test. The domain `HardwareValidationAuthorization` is unchanged.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from domain.errors import DomainError, ExecutionProfileUnqualifiedError
from domain.execution import HardwareValidationAuthorization

REGISTRY = Path("projects") / "spec009" / "hardware-validation-authorizations.yaml"
SCHEMA = "pathology-ai.hardware-validation-authorizations/1"
_ENTRY_KEYS = {"id", "purpose", "device_kinds", "approved_by", "approved_on", "reference"}
_CAMPAIGN_KEYS = {
    "id",
    "code_revision",
    "valid_from",
    "valid_until",
    "execution_profiles",
    "devices",
    "fixtures",
    "encoder_checkpoint",
    "operations",
    "limits",
    "retention",
    "scientific_training",
}
_LIMIT_KEYS = {
    "max_slides",
    "max_patches_per_slide",
    "max_patches_total",
    "max_gpu_hours",
    "max_storage_gib",
}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_REVISION = re.compile(r"^[0-9a-f]{40}$")
# The only operations an engineering campaign may authorize (spec 009-005 §6, report §6).
OPERATIONS = frozenset(
    {
        "runtime-inventory",  # Tier 2 probe: creates a CUDA context, changes nothing
        "fixture-encoder-inference",  # B01, V02, V03 (synthetic tensors, fixture checkpoint)
        "uni-inference",  # B05, B06, B11, B12 (synthetic tiles / synthetic or fixture slides)
        "mil-training-synthetic",  # B07, B09, V05 (synthetic cohorts only)
        "orchestration",  # B13–B17, V01, V04–V13 (synthetic slides, synthetic cohorts)
        "performance-measurement",  # B12, stage metrics
    }
)


@dataclass(frozen=True)
class CampaignBinding:
    """What one engineering hardware-validation campaign may do (never scientific training)."""

    campaign_id: str
    code_revision: str
    valid_from: dt.date
    valid_until: dt.date
    execution_profiles: tuple[str, ...]
    device_models: tuple[str, ...]
    device_uuid_hashes: tuple[str, ...]
    max_gpus: int
    fixtures: tuple[tuple[str, str, int], ...]  # (fixture id, SHA-256, size in bytes)
    encoder_checkpoint: tuple[str, str, int] | None  # (model id, SHA-256, size in bytes)
    operations: frozenset[str]
    limits: tuple[tuple[str, float], ...]
    retention: str

    def limit(self, name: str) -> float:
        return dict(self.limits)[name]

    def valid_on(self, day: dt.date) -> bool:
        return self.valid_from <= day <= self.valid_until


def _refuse(what: str) -> ExecutionProfileUnqualifiedError:
    return ExecutionProfileUnqualifiedError(f"invalid campaign binding: {what}")


def _date(value: Any, name: str) -> dt.date:
    if isinstance(value, dt.date):
        return value
    try:
        return dt.date.fromisoformat(str(value))
    except ValueError:
        raise _refuse(f"{name} must be YYYY-MM-DD") from None


def _strings(value: Any, name: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise _refuse(f"{name} must be a list of strings")
    return tuple(value)


def parse_campaign(doc: Any) -> CampaignBinding:
    """Validate a `campaign` mapping; every field is required and nothing else is allowed."""
    if not isinstance(doc, dict) or set(doc) != _CAMPAIGN_KEYS:
        missing = sorted(_CAMPAIGN_KEYS - set(doc)) if isinstance(doc, dict) else []
        raise _refuse(f"fields must be exactly {sorted(_CAMPAIGN_KEYS)} (missing {missing})")
    if doc["scientific_training"] is not False:
        raise _refuse("an engineering campaign never authorizes scientific training")
    if not _REVISION.match(str(doc["code_revision"])):
        raise _refuse("code_revision must be a full 40-character commit id")
    start, end = _date(doc["valid_from"], "valid_from"), _date(doc["valid_until"], "valid_until")
    if end < start:
        raise _refuse("valid_until precedes valid_from")
    devices = doc["devices"]
    if not isinstance(devices, dict) or set(devices) != {"models", "uuid_hashes", "max_gpus"}:
        raise _refuse("devices must declare models, uuid_hashes and max_gpus")
    max_gpus = devices["max_gpus"]
    if not isinstance(max_gpus, int) or max_gpus < 1:
        raise _refuse("devices.max_gpus must be a positive integer")
    fixtures = []
    for f in doc["fixtures"] if isinstance(doc["fixtures"], list) else [None]:
        if not isinstance(f, dict) or set(f) != {"id", "sha256", "size_bytes", "license"}:
            raise _refuse("each fixture needs id, sha256, size_bytes and license")
        if not _SHA256.match(str(f["sha256"])) or not isinstance(f["size_bytes"], int):
            raise _refuse(f"fixture {f.get('id')!r} needs a SHA-256 and a size")
        fixtures.append((str(f["id"]), str(f["sha256"]), int(f["size_bytes"])))
    ck = doc["encoder_checkpoint"]
    checkpoint = None
    if ck is not None:
        if not isinstance(ck, dict) or set(ck) != {"model", "version", "sha256", "size_bytes"}:
            raise _refuse("encoder_checkpoint needs model, version, sha256 and size_bytes")
        if not _SHA256.match(str(ck["sha256"])) or not isinstance(ck["size_bytes"], int):
            raise _refuse("encoder_checkpoint needs a SHA-256 and a size")
        checkpoint = (str(ck["model"]), str(ck["sha256"]), int(ck["size_bytes"]))
    operations = frozenset(_strings(doc["operations"], "operations"))
    if not operations <= OPERATIONS:
        raise _refuse(f"unknown operations {sorted(operations - OPERATIONS)}")
    limits = doc["limits"]
    if not isinstance(limits, dict) or set(limits) != _LIMIT_KEYS:
        raise _refuse(f"limits must be exactly {sorted(_LIMIT_KEYS)}")
    if not all(isinstance(v, int | float) and v > 0 for v in limits.values()):
        raise _refuse("every limit must be positive")
    profiles = _strings(doc["execution_profiles"], "execution_profiles")
    if set(profiles) != {"strict-fp32@1"}:
        raise _refuse("only strict-fp32@1 (identity version 2) may be validated on CUDA")
    if not isinstance(doc["retention"], str) or not doc["retention"].strip():
        raise _refuse("retention must state the artifact retention policy")
    return CampaignBinding(
        campaign_id=str(doc["id"]),
        code_revision=str(doc["code_revision"]),
        valid_from=start,
        valid_until=end,
        execution_profiles=profiles,
        device_models=_strings(devices["models"], "devices.models"),
        device_uuid_hashes=tuple(devices["uuid_hashes"] or ()),
        max_gpus=max_gpus,
        fixtures=tuple(fixtures),
        encoder_checkpoint=checkpoint,
        operations=operations,
        limits=tuple(sorted((k, float(v)) for k, v in limits.items())),
        retention=doc["retention"].strip(),
    )


def _registry(root: Path) -> list[Any]:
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
    return entries


def _campaigns(root: Path) -> dict[str, CampaignBinding]:
    return {
        str(e["id"]): parse_campaign(e["campaign"])
        for e in _registry(root)
        if isinstance(e, dict) and "campaign" in e
    }


def load_authorizations(root: Path) -> dict[str, HardwareValidationAuthorization]:
    out: dict[str, HardwareValidationAuthorization] = {}
    for e in _registry(root):
        if not isinstance(e, dict) or not (_ENTRY_KEYS <= set(e) <= _ENTRY_KEYS | {"campaign"}):
            raise ExecutionProfileUnqualifiedError(f"malformed authorization entry {e!r}")
        if "campaign" in e:
            parse_campaign(e["campaign"])  # a malformed binding invalidates the registry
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
    root: Path, authorization_id: str, *, today: dt.date | None = None
) -> HardwareValidationAuthorization:
    """The approved authorization `authorization_id`, or a typed refusal (also outside the
    validity window of its campaign binding, when it has one)."""
    found = load_authorizations(root).get(authorization_id)
    if found is None:
        raise ExecutionProfileUnqualifiedError(
            f"hardware-validation authorization {authorization_id!r} is not in the reviewed "
            f"registry {REGISTRY}"
        )
    campaign = _campaigns(root).get(authorization_id)
    day = today or dt.date.today()
    if campaign is not None and not campaign.valid_on(day):
        raise ExecutionProfileUnqualifiedError(
            f"hardware-validation authorization {authorization_id!r} is valid from "
            f"{campaign.valid_from} to {campaign.valid_until}, not on {day}"
        )
    return found


def campaign_binding(
    root: Path, authorization_id: str, *, today: dt.date | None = None
) -> CampaignBinding | None:
    """The campaign binding of a valid registered authorization (None for an entry without
    one)."""
    hardware_validation_authorization(root, authorization_id, today=today)
    return _campaigns(root).get(authorization_id)
