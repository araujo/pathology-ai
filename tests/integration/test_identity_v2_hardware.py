"""SPEC-009 Unit 002, T16: identity checks against real NVIDIA devices.

These run only where the hardware exists. Anywhere else, `tests/conftest.py` reports them as
`BLOCKED BY HARDWARE`, never as passed. They observe only: no flag is changed and nothing is
trained. Execution under v2 on CUDA stays refused until SPEC-009 Unit 003.
"""

from __future__ import annotations

import pytest

from domain.errors import ExecutionProfileUnqualifiedError
from domain.execution import require_qualified
from plugins.models.runtime_profile import RuntimeProfileObserver


@pytest.mark.cuda
def test_real_cuda_profile_is_completely_observed() -> None:
    profile, where = RuntimeProfileObserver().observe("cuda:0", ("torch",))
    assert profile.complete, profile.missing  # model, capability, CUDA, cuDNN, cuBLAS, driver
    assert where.physical_uuid and where.nvidia_driver == profile.nvidia_driver
    with pytest.raises(ExecutionProfileUnqualifiedError):
        require_qualified(profile)  # unenforced numerics: refused before SPEC-009 Unit 003


@pytest.mark.multi_gpu
def test_two_identical_gpus_share_one_profile() -> None:
    import torch

    names = {torch.cuda.get_device_properties(i).name for i in range(torch.cuda.device_count())}
    if len(names) != 1:
        pytest.skip("BLOCKED BY HARDWARE: needs two GPUs of the same model")
    observer = RuntimeProfileObserver()
    (p0, w0), (p1, w1) = (
        observer.observe("cuda:0", ("torch",)),
        observer.observe("cuda:1", ("torch",)),
    )
    assert p0 == p1 and w0.physical_uuid != w1.physical_uuid


@pytest.mark.multi_gpu
def test_different_gpu_models_never_share_a_profile() -> None:
    import torch

    models = [torch.cuda.get_device_properties(i).name for i in range(torch.cuda.device_count())]
    if len(set(models)) < 2:
        pytest.skip("BLOCKED BY HARDWARE: needs two different GPU models")
    observer = RuntimeProfileObserver()
    i, j = models.index(models[0]), next(k for k, m in enumerate(models) if m != models[0])
    pi, _ = observer.observe(f"cuda:{i}", ("torch",))
    pj, _ = observer.observe(f"cuda:{j}", ("torch",))
    assert pi.digest != pj.digest
