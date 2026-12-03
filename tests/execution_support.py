"""Synthetic execution profiles and observers for SPEC-009 Unit 002 tests (tests only).

Every profile here has `source = synthetic-test`. That field differs from any runtime
observation, so a synthetic profile never compares equal to one, and it enters every digest.
Production code obtains profiles only from `RuntimeProfileObserver`.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import numpy.typing as npt

from domain.embedding import (
    EmbeddingManifestV2,
    EmbeddingRunIdentityV2,
    EmbeddingStoreHeader,
    Precision,
    RecoveryPolicy,
    ResolutionRecord,
    StoreDescriptor,
    StoreLayout,
    StoreState,
    TransformChain,
    patch_ids_digest,
)
from domain.execution import (
    CUDA_NUMERICS,
    EXECUTION_PROFILE_SCHEMA_V2,
    NUMERICS_UNENFORCED,
    STRICT_CUDA_NUMERICS,
    STRICT_FP32,
    STRICT_NUMERICS,
    TORCH_NUMERICS,
    ExecutionPlacement,
    ExecutionProfile,
    NumericsAttestation,
    NumericsProfile,
    NumericsStatus,
    ProfileSource,
)
from domain.foundation import parse_device
from domain.hashing import digest
from domain.ids import ImageId
from domain.manifest import PixelStorage
from domain.provenance import ComponentVersion
from plugins.synthetic.mil import (
    _SPEC,
    CHUNK_ROWS,
    PATCH_PX,
    PLUGIN_VERSION,
    _records,
    synthetic_encoder,
)
from ports import EmbeddingStoreProvider

VERSIONS = {"numpy": "2.5.4", "torch": "2.14.1", "timm": "1.0.30"}
CUDA_FIELDS = {
    "accelerator_model": "NVIDIA A100-SXM4-80GB",
    "compute_capability": "8.0",
    "cuda_runtime": "12.4",
    "cudnn": "90100",
    "cublas": "12.4.5",
    "nvidia_driver": "550.54.15",
}


def numerics(kind: str, torch: bool, *, enforced: bool = False, **values: str) -> NumericsProfile:
    keys = (*(TORCH_NUMERICS if torch else ()), *(CUDA_NUMERICS if kind == "cuda" else ()))
    settings = tuple(sorted((k, values.get(k, "false" if "determin" in k else "x")) for k in keys))
    if enforced:
        return NumericsProfile(STRICT_FP32, NumericsStatus.ENFORCED, settings)
    return NumericsProfile(NUMERICS_UNENFORCED, NumericsStatus.OBSERVED, settings)


def make_profile(
    kind: str = "cpu",
    frameworks: tuple[str, ...] = ("torch",),
    *,
    enforced: bool = False,
    **fields: Any,
) -> ExecutionProfile:
    """A complete synthetic profile; `fields` override any top-level field."""
    torch = "torch" in frameworks
    names = sorted({"numpy", *frameworks})
    cpu, mps, cuda = kind == "cpu", kind == "mps", kind == "cuda"
    base: dict[str, Any] = dict(
        source=ProfileSource.SYNTHETIC,
        device_kind=kind,
        isa="x86_64" if not mps else "arm64",
        isa_features=tuple(
            sorted(
                [("numpy.simd_baseline", "SSE,SSE2"), ("numpy.simd_dispatch", "AVX2,AVX512F")]
                + ([("torch.cpu_capability", "AVX2")] if torch else [])
            )
        ),
        os_family="linux" if not mps else "darwin",
        os_version="27.2.1 (26B131)" if mps else None,
        accelerator_model="Synthetic CPU 9000" if cpu else "Apple M4 Pro",
        compute_capability=None,
        frameworks=tuple((n, VERSIONS.get(n, "1.0")) for n in names),
        blas=tuple(sorted([("numpy", "openblas")] + ([("torch", "mkl")] if torch else [])))
        if cpu
        else (),
        thread_config=tuple(
            sorted(
                [("env.OMP_NUM_THREADS", "unset")]
                + (
                    [("torch.num_interop_threads", "8"), ("torch.num_threads", "8")]
                    if torch
                    else []
                )
            )
        )
        if cpu
        else (),
        cuda_runtime=None,
        cudnn=None,
        cublas=None,
        nvidia_driver=None,
        numerics=numerics(kind, torch, enforced=enforced),
    )
    if cuda:
        base.update(CUDA_FIELDS)
    base.update(fields)
    return ExecutionProfile(**base)


def strict_numerics(kind: str) -> NumericsProfile:
    """Synthetic enforced `strict-fp32@1` numerics with the `execution-profile/2` key set."""
    keys = (*STRICT_NUMERICS, *(STRICT_CUDA_NUMERICS if kind == "cuda" else ()))
    targets = {"float32_matmul_precision": "highest", "cublas_workspace_config": ":4096:8"}
    true = {"deterministic_algorithms", "sdpa_math", "cudnn_deterministic"}
    settings = tuple(
        sorted(
            (
                k,
                targets.get(
                    k, "true" if k in true else "false" if not k.endswith("precision") else "ieee"
                ),
            )
            for k in keys
        )
    )
    return NumericsProfile(STRICT_FP32, NumericsStatus.ENFORCED, settings)


def make_profile_v2(
    kind: str = "cpu",
    frameworks: tuple[str, ...] = ("torch",),
    numerics_profile: NumericsProfile | None = None,
    **fields: Any,
) -> ExecutionProfile:
    """A synthetic enforced profile (`execution-profile/2`)."""
    base = make_profile(kind, frameworks, **fields)
    return dataclasses.replace(
        base,
        numerics=numerics_profile or strict_numerics(kind),
        schema_version=EXECUTION_PROFILE_SCHEMA_V2,
    )


def placement(device: str, **fields: Any) -> ExecutionPlacement:
    kind, index = parse_device(device)
    base: dict[str, Any] = dict(
        device=device,
        physical_uuid=f"GPU-0000000{index or 0}-synthetic" if kind.value == "cuda" else None,
        pci_bus_id=f"0000:{(index or 0) + 1:02x}:00" if kind.value == "cuda" else None,
        cuda_visible_devices=None,
        hostname="synthetic-host",
        worker_id=None,
        pid=4242,
        nvidia_driver=CUDA_FIELDS["nvidia_driver"] if kind.value == "cuda" else None,
    )
    base.update(fields)
    return ExecutionPlacement(**base)


class FakeObserver:
    """Returns synthetic profiles. Tests only; never wired into production composition."""

    def __init__(
        self, profile_fields: dict[str, Any] | None = None, **placement_fields: Any
    ) -> None:
        self.profile_fields = profile_fields or {}
        self.placement_fields = placement_fields
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def observe(
        self,
        device: str,
        frameworks: tuple[str, ...],
        attestation: NumericsAttestation | None = None,
    ) -> tuple[ExecutionProfile, ExecutionPlacement]:
        self.calls.append((device, frameworks))
        kind = parse_device(device)[0].value
        if attestation is not None:  # synthetic, but carrying the real context's attestation
            profile = make_profile_v2(kind, frameworks, attestation.numerics, **self.profile_fields)
        else:
            profile = make_profile(kind, frameworks, **self.profile_fields)
        return profile, placement(device, **self.placement_fields)


def with_profile(profile: ExecutionProfile, **fields: Any) -> ExecutionProfile:
    return dataclasses.replace(profile, **fields)


def write_bag_v2(
    provider: EmbeddingStoreProvider,
    image_id: str,
    rows: npt.NDArray[np.float32],
    profile: ExecutionProfile,
    *,
    variant: str = "a",
) -> str:
    """The v2 twin of `plugins.synthetic.mil.write_bag`: one finalized `embedding-store/2`."""
    n, dim = rows.shape
    records = _records(image_id, n)
    identity = EmbeddingRunIdentityV2(
        image_id=ImageId(image_id),
        source_integrity=None,
        scene=0,
        plan_digest=digest(("synthetic-plan", image_id, n)),
        patch_manifest_digest=digest(("synthetic-patches", image_id, n)),
        records_digest=patch_ids_digest(records),
        encoder=synthetic_encoder(dim, variant),
        input_spec=_SPEC,
        transforms=TransformChain(),
        precision=Precision.FP32,
        device_kind=profile.device_kind,
        execution_profile=profile,
    )
    header = EmbeddingStoreHeader(
        identity.store_id,
        identity,
        StoreLayout(n, dim, "float32", CHUNK_ROWS),
        records,
        schema_version=identity.schema_version,
    )
    store = provider.open(header, recovery=RecoveryPolicy.RESUME_VERIFIED)
    try:
        for index in store.inspect().missing:
            start, stop = header.layout.chunk_range(index)
            store.write_chunk(index, np.ascontiguousarray(rows[start:stop], dtype=np.float32))
            store.commit_chunk(index)
        verified = store.verify()
        component = ComponentVersion("synthetic", "synthetic-mil-bag", PLUGIN_VERSION)
        manifest = EmbeddingManifestV2(
            image_id=identity.image_id,
            source_integrity=None,
            scene=0,
            pipeline=None,
            reader=component,
            backend=component,
            operation=ComponentVersion("operation", "synthetic.mil-bags", "1"),
            plan_digest=identity.plan_digest,
            patch_manifest_digest=identity.patch_manifest_digest,
            patch_manifest_schema="synthetic",
            patch_pixel_storage=PixelStorage.NOT_MATERIALIZED,
            run_identity=identity.value,
            encoder=identity.encoder,
            input_spec=_SPEC,
            transforms=identity.transforms,
            resolution=ResolutionRecord(
                source_spacing_um=None,
                source_spacing_source=None,
                extraction_level=0,
                extraction_downsample=1.0,
                extraction_spacing_um=None,
                requested_spacing_um=None,
                spacing_relative_error=None,
                patch_px=(PATCH_PX, PATCH_PX),
                field_of_view_um=None,
                model_input_px=(PATCH_PX, PATCH_PX),
                model_input_spacing_um=None,
                model_required_spacing_um=None,
                model_accepts_variable_spacing=True,
                resampling="none",
            ),
            precision=Precision.FP32,
            device_kind=profile.device_kind,
            execution_profile=profile,
            embedding_dim=dim,
            embedding_dtype="float32",
            row_count=n,
            records=records,
            store=StoreDescriptor(
                format=provider.format,
                schema_version=header.schema_version,
                store_id=header.store_id,
                chunk_rows=header.layout.chunk_rows,
                chunk_count=header.layout.chunk_count,
                chunks_digest=verified.chunks_digest,
            ),
            content_digest=verified.content_digest,
            status=StoreState.FINALIZED,
            limitations=("synthetic v2 bag (SPEC-009 Unit 002 tests)",),
        )
        if store.inspect().state is not StoreState.FINALIZED:
            store.finalize(manifest)
    finally:
        store.close()
    return identity.store_id
