"""Worker-side verification of a device assignment (SPEC-009 Unit 004, N-12).

Runs inside the worker, before any work. The supervisor assigned a slot (physical GPU UUID, or
the host's CPU or MPS device) and set `CUDA_VISIBLE_DEVICES` accordingly. The worker trusts
neither: it observes its device through the runtime observer (Unit 002) and refuses with
`DEVICE_ASSIGNMENT_MISMATCH` unless the observation equals the assignment:
- CUDA: exactly one visible device, `CUDA_VISIBLE_DEVICES` is the slot's UUID, and the UUID that
  torch reports for `cuda:0` is the slot's UUID;
- MPS: MPS is available, on the slot's host;
- CPU: the slot's host.
"""

from __future__ import annotations

import os
from typing import Any

from domain.errors import DeviceAssignmentMismatchError, JobSpecError
from domain.execution import physical_device
from domain.orchestration import DeviceClass, Slot, normalize_gpu_uuid, same_physical_device
from plugins.models.runtime_profile import RuntimeProfileObserver


def _uuid(text: str | None) -> str | None:
    if not text:
        return None
    try:
        return normalize_gpu_uuid(text)
    except JobSpecError:
        return None


def verify_slot(slot: Slot) -> dict[str, Any]:
    """The verified placement summary, or `DeviceAssignmentMismatchError`."""
    import torch

    if slot.kind is DeviceClass.CUDA:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if _uuid(visible) is None or _uuid(visible) != slot.uuid:
            raise DeviceAssignmentMismatchError(
                f"CUDA_VISIBLE_DEVICES is {visible!r}, not the assigned GPU {slot.uuid}"
            )
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise DeviceAssignmentMismatchError(
                "the worker must see exactly one CUDA device (its assigned GPU)"
            )
    elif slot.kind is DeviceClass.MPS and not torch.backends.mps.is_available():
        raise DeviceAssignmentMismatchError("the assigned MPS device is not available")
    profile, placement = RuntimeProfileObserver().observe(slot.device, ("torch",))
    observed = physical_device(placement)
    if not same_physical_device(observed, slot.physical_device):
        raise DeviceAssignmentMismatchError(
            f"the worker observes {observed}, not the assigned {slot.physical_device}"
        )
    return {
        "physical_device": observed,
        "device": placement.device,
        "hostname": placement.hostname,
        "pid": placement.pid,
        "cuda_visible_devices": placement.cuda_visible_devices,
        "accelerator_model": profile.accelerator_model,
    }
