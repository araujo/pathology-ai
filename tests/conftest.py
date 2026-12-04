from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from bootstrap import Platform, build_platform
from domain.ids import PipelineId, StageId, Version
from domain.kinds import (
    CLASSIFICATION,
    EMBEDDING_BAG,
    IMAGE_PYRAMIDAL_2D,
    PATCH_SET,
    TISSUE_MASK_2D,
    PortSpec,
)
from domain.modality import SpatialKind
from domain.pipeline import (
    Edge,
    OperationRef,
    PipelineDefinition,
    PortRef,
    ResourceRequirements,
    StageDefinition,
)
from infrastructure.runtime import FixedClock

REPO_ROOT = Path(__file__).resolve().parents[1]


def _cuda_devices() -> int:
    try:
        import torch
    except ModuleNotFoundError:
        return 0
    return int(torch.cuda.device_count()) if torch.cuda.is_available() else 0


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """SPEC-009 §13: hardware-dependent tests are reported as BLOCKED BY HARDWARE, never passed."""
    needs = {
        "cuda": (1, "an NVIDIA CUDA device"),
        "multi_gpu": (2, "two or more NVIDIA CUDA devices"),
    }
    marked = [(i, m) for i in items for m in needs if i.get_closest_marker(m)]
    if not marked:
        return
    available = _cuda_devices()
    for item, marker in marked:
        count, what = needs[marker]
        if available < count:
            reason = f"BLOCKED BY HARDWARE: needs {what} ({available} available)"
            item.add_marker(pytest.mark.skipif(True, reason=reason), append=False)


BLOCKED_CATEGORIES = (
    "BLOCKED BY HARDWARE",
    "BLOCKED BY AUTHORIZATION",
    "BLOCKED BY DEPLOYMENT PREREQUISITES",
    "BLOCKED BY PLATFORM",
)


def pytest_terminal_summary(terminalreporter: Any, exitstatus: int, config: pytest.Config) -> None:
    """SPEC-009 Unit 005-A (C-A5): blocked categories and failures are reported apart. None of
    them is a hardware validation result."""
    counts = dict.fromkeys(BLOCKED_CATEGORIES, 0)
    for report in terminalreporter.stats.get("skipped", []):
        longrepr = report.longrepr
        reason = str(longrepr[2]) if isinstance(longrepr, tuple) else str(longrepr)
        for category in BLOCKED_CATEGORIES:
            if category in reason:
                counts[category] += 1
    if not any(counts.values()):
        return
    terminalreporter.write_sep("-", "SPEC-009 validation status (never counted as passed)")
    for category, n in counts.items():
        terminalreporter.write_line(f"{category}: {n}")
    terminalreporter.write_line(f"FAILED: {len(terminalreporter.stats.get('failed', []))}")


IMG = PortSpec("image", IMAGE_PYRAMIDAL_2D, SpatialKind.PYRAMIDAL_2D)
INVOKE = OperationRef("model.invoke", Version("1"))


def build_wsi_pipeline() -> PipelineDefinition:
    """Programmatic construction of the WSI template (no YAML involved)."""
    s = StageId
    return PipelineDefinition(
        pipeline_id=PipelineId("wsi-patch-embed-aggregate"),
        version=Version("1.0.0"),
        description="Patch encoder followed by a bag-level (MIL-style) aggregator.",
        inputs=(IMG,),
        stages=(
            StageDefinition(
                s("tissue"),
                OperationRef("tissue.threshold", Version("1")),
                (IMG,),
                (PortSpec("mask", TISSUE_MASK_2D),),
                resources=ResourceRequirements(memory_mb=256),
                config=(("max_mean_intensity", 220),),
            ),
            StageDefinition(
                s("patches"),
                OperationRef("patch.grid", Version("1")),
                (IMG, PortSpec("mask", TISSUE_MASK_2D)),
                (PortSpec("patches", PATCH_SET),),
                requires_preprocessing=True,
                resources=ResourceRequirements(memory_mb=512),
                config=(("max_patches", 48), ("min_tissue_fraction", 0.5)),
            ),
            StageDefinition(
                s("encode"),
                INVOKE,
                (PortSpec("patches", PATCH_SET),),
                (PortSpec("embeddings", EMBEDDING_BAG),),
                model_slot="encoder",
                resources=ResourceRequirements(memory_mb=512),
            ),
            StageDefinition(
                s("aggregate"),
                INVOKE,
                (PortSpec("embeddings", EMBEDDING_BAG),),
                (PortSpec("prediction", CLASSIFICATION),),
                model_slot="aggregator",
                resources=ResourceRequirements(memory_mb=256),
                config=(("evidence_top_k", 5),),
            ),
        ),
        edges=(
            Edge(PortRef(None, "image"), PortRef(s("tissue"), "image")),
            Edge(PortRef(None, "image"), PortRef(s("patches"), "image")),
            Edge(PortRef(s("tissue"), "mask"), PortRef(s("patches"), "mask")),
            Edge(PortRef(s("patches"), "patches"), PortRef(s("encode"), "patches")),
            Edge(PortRef(s("encode"), "embeddings"), PortRef(s("aggregate"), "embeddings")),
        ),
        outputs=(("prediction", PortRef(s("aggregate"), "prediction")),),
    )


@pytest.fixture
def platform() -> Platform:
    return build_platform(REPO_ROOT, clock=FixedClock())


@pytest.fixture
def wsi_pipeline() -> PipelineDefinition:
    return build_wsi_pipeline()
