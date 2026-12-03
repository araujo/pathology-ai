"""`embed.patches@1`: a SPEC-004 patch plan and manifest in, a durable embedding bag out.

The whole batching loop lives inside this one stage (ADR-005 D2). Before any pixel is read the
operation:

1. checks that the manifest belongs to the plan and the opened image, and that it holds no
   pixels (`materialize_pixels: false`);
2. composes the transform chain from the declared channel conversions and resampling plus the
   encoder's `ModelInputSpec`, and validates it (`RESOLUTION_MISMATCH`,
   `CHANNEL_ORDER_MISMATCH`, `MISSING_SPATIAL_METADATA`, `MODEL_INPUT_CONTRACT`);
3. plans the batch budget (`EMBEDDING_BUDGET_EXCEEDED`);
4. derives the run identity and opens the durable store for it, resuming only from verified
   chunks and refusing incompatible stores.

It returns only an `EmbeddingBagPayload`: the finalized manifest, a store reference and bounded
metrics. Embedding rows never pass through the in-memory artifact store.
"""

from __future__ import annotations

import contextlib
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

from domain.capabilities import PreprocessingRequirements, require_capabilities
from domain.embedding import (
    AnyEmbeddingManifest,
    BatchBudget,
    BatchPolicy,
    EmbeddingManifest,
    EmbeddingManifestV2,
    EmbeddingMetrics,
    EmbeddingRecord,
    EmbeddingRunIdentity,
    EmbeddingRunIdentityV2,
    EmbeddingStoreHeader,
    EncoderIdentity,
    ModelInputSpec,
    PixelState,
    Precision,
    PrefetchPolicy,
    RecoveryPolicy,
    ResampleMethod,
    ResolutionRecord,
    StoreDescriptor,
    StoreLayout,
    StoreState,
    StoreVerification,
    TransformChain,
    build_transform_chain,
    itemsize,
    patch_ids_digest,
    records_from_manifest,
    validate_model_input,
)
from domain.errors import (
    DomainError,
    EmbeddingStoreIncompatibleError,
    ExecutionProfileUnqualifiedError,
    ExecutionUnsupportedError,
    ModelInputContractError,
    NumericalContextRestoreError,
    NumericalPolicyError,
    NumericalPolicyViolationError,
    PatchBudgetExceededError,
)
from domain.execution import (
    STRICT_FP32,
    ExecutionPlacement,
    ExecutionProfile,
    ExecutionProvenance,
    HardwareValidationAuthorization,
    ProvenanceOutcome,
    refuse_legacy_cuda,
    refuse_unenforceable,
    require_qualified,
    require_same_device_continuation,
)
from domain.foundation import parse_device
from domain.ids import Version
from domain.image import ChannelOrder
from domain.manifest import PatchManifest, PixelStorage
from domain.patching import PatchPlan
from domain.pipeline import ConfigValue, OperationRef
from domain.provenance import ComponentVersion
from domain.reading import ImageDescription
from plugins.embedding import PLUGIN_VERSION
from plugins.embedding.streaming import LazyPatchSource, encode_into_store
from plugins.embedding.transforms import IMPLEMENTATIONS
from plugins.preprocessing.detection import cfg_int, cfg_str
from ports import (
    EMBEDDING_STORE_EXTRA,
    DataValue,
    EmbeddingBagPayload,
    EmbeddingBagPayloadV2,
    EmbeddingEncoder,
    EmbeddingEncoderFactory,
    EmbeddingStoreProvider,
    OpenedImage,
    PatchManifestPayload,
    ProvenanceRecorder,
    RuntimeObserver,
    StageContext,
)

EMBED_PATCHES = OperationRef("embed.patches", Version("1"))
# Transform temporaries per patch, counted in the working set: the floating copy of the decoded
# patch plus up to two further patch-sized intermediates (e.g. normalize, layout). Encoder-internal
# memory is declared by the encoder (`EmbeddingEncoder.working_bytes`) and counted as well.
SCRATCH_FLOAT_COPIES = 3


def _component() -> ComponentVersion:
    return ComponentVersion("operation", str(EMBED_PATCHES), PLUGIN_VERSION)


def channel_conversions(
    cfg: Mapping[str, ConfigValue],
) -> frozenset[tuple[ChannelOrder, ChannelOrder]]:
    """`"bgr->rgb,rgba->rgb"`; `"none"` declares no conversion."""
    text = cfg_str(cfg, "channel_conversions", "none").strip()
    if text in ("", "none"):
        return frozenset()
    out: set[tuple[ChannelOrder, ChannelOrder]] = set()
    for item in text.split(","):
        src, sep, dst = item.strip().partition("->")
        try:
            if not sep:
                raise ValueError(item)
            out.add((ChannelOrder(src.strip()), ChannelOrder(dst.strip())))
        except ValueError:
            raise ModelInputContractError(
                f"invalid channel conversion {item!r}; use e.g. bgr->rgb"
            ) from None
    return frozenset(out)


def batch_policy(cfg: Mapping[str, ConfigValue]) -> BatchPolicy:
    try:
        prefetch = PrefetchPolicy(cfg_str(cfg, "prefetch", "none"))
        precision = Precision(cfg_str(cfg, "precision", "fp32"))
    except ValueError as exc:
        raise ModelInputContractError(f"invalid embedding configuration: {exc}") from None
    return BatchPolicy(
        max_batch_patches=cfg_int(cfg, "batch_size", 32),
        max_input_batch_bytes=cfg_int(cfg, "max_input_batch_bytes", 32 << 20),
        max_output_batch_bytes=cfg_int(cfg, "max_output_batch_bytes", 1 << 20),
        memory_budget_bytes=cfg_int(cfg, "memory_budget_bytes", 128 << 20),
        max_in_flight_batches=cfg_int(cfg, "max_in_flight_batches", 1),
        prefetch=prefetch,
        device=cfg_str(cfg, "device", "cpu"),
        precision=precision,
    )


def _resample(cfg: Mapping[str, ConfigValue]) -> ResampleMethod | None:
    text = cfg_str(cfg, "resample", "none")
    if text == "none":
        return None
    try:
        return ResampleMethod(text)
    except ValueError:
        raise ModelInputContractError(f"unknown resampling method {text!r}") from None


def identity_version(cfg: Mapping[str, ConfigValue]) -> int:
    """`identity_version`: 1 (the default; unchanged until authorized, I-4) or 2 (SPEC-009)."""
    version = cfg_int(cfg, "identity_version", 1)
    if version not in (1, 2):
        raise ModelInputContractError(f"identity_version must be 1 or 2, got {version}")
    return version


OBSERVED_NUMERICS = "observed"
HARDWARE_VALIDATION_EXTRA = "hardware_validation_authorization"


def validate_identity_config(
    cfg: Mapping[str, ConfigValue], *, declarative: bool = False
) -> tuple[int, str]:
    """Validate `identity_version` and `numerics` (SPEC-009 Unit 003, §8). Returns both.

    Rules:
    - `numerics` is `observed` (the default) or `strict-fp32@1`.
    - A numerical policy needs identity version 2.
    - Declarative definitions (pipeline files, checked when they are loaded) must pair version 2
      with `strict-fp32@1`, and may not name a CUDA device: CUDA v2 is not authorized (I-6).
    """
    version = identity_version(cfg)
    numerics = cfg_str(cfg, "numerics", OBSERVED_NUMERICS)
    if numerics not in (OBSERVED_NUMERICS, STRICT_FP32):
        raise ModelInputContractError(f"unknown numerical policy {numerics!r}")
    if numerics != OBSERVED_NUMERICS and version != 2:
        raise ModelInputContractError("a numerical policy needs identity_version 2")
    if declarative and version == 2:
        if numerics != STRICT_FP32:
            raise ModelInputContractError(
                f"a declarative identity_version 2 definition must declare numerics {STRICT_FP32}"
            )
        if parse_device(cfg_str(cfg, "device", "cpu"))[0].value == "cuda":
            raise ModelInputContractError(
                "a declarative v2 definition may not name a CUDA device (SPEC-009 I-6)"
            )
    return version, numerics


def _require_clean_process() -> None:
    """A process contaminated by a failed numerical restore runs no further workload. The
    context module is consulted only if it was ever loaded (torch stays optional)."""
    module = sys.modules.get("plugins.models.numerics")
    if module is not None:
        module.require_clean_process()


def _frameworks(identity: EncoderIdentity) -> tuple[str, ...]:
    """The packages executing an encoder's numerics, as its identity declares them."""
    return tuple(
        sorted(
            k.removeprefix("runtime.") for k, _ in identity.parameters if k.startswith("runtime.")
        )
    )


def _utc() -> str:
    t = time.time()
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + f".{int(t % 1 * 1e6):06d}Z"


def _recovery(cfg: Mapping[str, ConfigValue]) -> RecoveryPolicy:
    try:
        return RecoveryPolicy(cfg_str(cfg, "recovery", "resume_verified"))
    except ValueError as exc:
        raise ModelInputContractError(f"invalid recovery policy: {exc}") from None


class EmbeddingOperation:
    """Encoders are selected by name (stage config `encoder`), like tissue detectors."""

    def __init__(
        self,
        encoders: Mapping[str, EmbeddingEncoderFactory],
        observer: RuntimeObserver | None = None,
    ) -> None:
        self._encoders = dict(encoders)
        # Identity version 2 takes its execution profile from this observer only (SPEC-009).
        self._observer = observer

    def _runtime_observer(self) -> RuntimeObserver:
        if self._observer is None:
            from plugins.models.runtime_profile import RuntimeProfileObserver

            self._observer = RuntimeProfileObserver()
        return self._observer

    def add_encoder(self, factory: EmbeddingEncoderFactory) -> None:
        if factory.name in self._encoders:
            raise ExecutionUnsupportedError(f"encoder {factory.name!r} is already registered")
        self._encoders[factory.name] = factory

    @property
    def operation(self) -> OperationRef:
        return EMBED_PATCHES

    @property
    def component(self) -> ComponentVersion:
        return _component()

    def _factory(self, cfg: Mapping[str, ConfigValue]) -> EmbeddingEncoderFactory:
        name = cfg_str(cfg, "encoder", "")
        try:
            return self._encoders[name]
        except KeyError:
            known = ", ".join(sorted(self._encoders)) or "none"
            raise ExecutionUnsupportedError(
                f"embedding encoder {name!r} is not registered (known: {known})",
                (f"encoder:{name}",),
            ) from None

    def requirements(self, config: Mapping[str, ConfigValue]) -> PreprocessingRequirements:
        """Region reads, integer pixels, and a channel order the declared conversions reach."""
        spec = self._factory(config).input_spec(config)
        reachable = {spec.channel_order} | {
            src for src, dst in channel_conversions(config) if dst is spec.channel_order
        }
        return PreprocessingRequirements(
            channel_orders=frozenset(reachable),
            dtypes=frozenset({"uint8", "uint16"}),
            needs_regions=True,
            needs_physical_spacing=spec.pixel_spacing_um is not None,
        )

    def run(self, inputs: Mapping[str, DataValue], ctx: StageContext) -> Mapping[str, object]:
        cfg = ctx.stage.config_dict()
        factory = self._factory(cfg)
        conversions = channel_conversions(cfg)
        resample = _resample(cfg)
        policy = batch_policy(cfg)
        recovery = _recovery(cfg)
        _require_clean_process()
        version, numerics = validate_identity_config(cfg)
        kind = parse_device(policy.device)[0].value
        authorization = ctx.extras.get(HARDWARE_VALIDATION_EXTRA)
        if authorization is not None and not isinstance(
            authorization, HardwareValidationAuthorization
        ):
            raise ExecutionUnsupportedError("invalid hardware-validation authorization")
        # Fail closed before the encoder is created or any patch is read.
        if version == 1:
            refuse_legacy_cuda(policy.device, "embedding extraction")  # Q-N6
        else:
            refuse_unenforceable(kind, authorization)
            if kind == "cuda" and numerics != STRICT_FP32:
                raise ExecutionProfileUnqualifiedError(
                    f"CUDA v2 extraction needs numerics {STRICT_FP32}"
                )
        max_patches = cfg_int(cfg, "max_patches", 100_000)
        image, d = self._source(ctx)
        supports = bool(ctx.reader and ctx.reader.capabilities.supports_regions)
        require_capabilities(
            self.requirements(cfg).evaluate(d, supports_regions=supports),
            context=str(EMBED_PATCHES),
        )
        plan, manifest = self._inputs(inputs, d)
        if not 1 <= len(manifest.patches) <= max_patches:
            raise PatchBudgetExceededError(
                f"{len(manifest.patches)} patches; embedding accepts 1..{max_patches}"
            )
        provider = ctx.extras.get(EMBEDDING_STORE_EXTRA)
        if not isinstance(provider, EmbeddingStoreProvider):
            raise ExecutionUnsupportedError(
                f"{EMBED_PATCHES} needs a durable embedding store (ExecutionRequest.extras"
                f"[{EMBEDDING_STORE_EXTRA!r}])",
                ("store:embedding",),
            )
        if version == 2 and not isinstance(provider, ProvenanceRecorder):
            raise ExecutionUnsupportedError(
                "identity version 2 needs a store provider that records execution provenance",
                ("store:provenance",),
            )
        if numerics == STRICT_FP32:
            from plugins.models.numerics import NumericalContext

            numerical: Any = NumericalContext(policy.device, STRICT_FP32)
        else:
            numerical = None
        pending: list[ExecutionProvenance] = []
        try:
            # Context first: the model is loaded and probed under the enforced settings.
            with numerical if numerical is not None else contextlib.nullcontext():
                encoder = factory.create(cfg)
                try:
                    payload = self._embed(
                        ctx,
                        image,
                        d,
                        plan,
                        manifest,
                        encoder,
                        provider,
                        policy,
                        recovery,
                        conversions,
                        resample,
                        version,
                        numerical,
                        authorization,
                        pending,
                    )
                finally:
                    encoder.close()
        except (NumericalContextRestoreError, NumericalPolicyViolationError) as exc:
            # A restore failure, or a violation found at release after the validated store was
            # published: the store stays valid, the worker is contaminated (G9-NUMERICS).
            if pending and isinstance(provider, ProvenanceRecorder):
                provider.record_provenance(
                    replace(
                        pending[0],
                        outcome=ProvenanceOutcome.CONTAMINATED,
                        error_code=exc.code,
                        finished_at=_utc(),
                    )
                )
            raise
        if pending and isinstance(provider, ProvenanceRecorder):
            provider.record_provenance(pending[0])
        return {"embeddings": payload}

    @staticmethod
    def _source(ctx: StageContext) -> tuple[OpenedImage, ImageDescription]:
        if ctx.source is None:
            raise ExecutionUnsupportedError(
                f"{EMBED_PATCHES} needs an opened real image (ExecutionRequest.source)",
                ("source:opened_image",),
            )
        return ctx.source, ctx.source.describe()

    @staticmethod
    def _inputs(
        inputs: Mapping[str, DataValue], d: ImageDescription
    ) -> tuple[PatchPlan, PatchManifest]:
        plan, payload = inputs["plan"].payload, inputs["manifest"].payload
        if not isinstance(plan, PatchPlan) or not isinstance(payload, PatchManifestPayload):
            raise ExecutionUnsupportedError(f"{EMBED_PATCHES} needs a PatchPlan and a manifest")
        m = payload.manifest
        if m.plan_digest != plan.plan_digest:
            raise ExecutionUnsupportedError("the patch manifest was not produced from this plan")
        if (m.image_id, m.scene, m.source_integrity) != (
            d.image_id,
            d.scene,
            d.asset.source_checksum,
        ):
            raise ExecutionUnsupportedError("the patch manifest belongs to another image or scene")
        if m.pixel_storage is not PixelStorage.NOT_MATERIALIZED or payload.artifacts:
            raise ExecutionUnsupportedError(
                f"{EMBED_PATCHES} reads pixels lazily; produce the manifest with "
                "materialize_pixels: false so no stage retains every patch's pixels",
                ("manifest:not_materialized",),
            )
        return plan, m

    def _embed(
        self,
        ctx: StageContext,
        image: OpenedImage,
        d: ImageDescription,
        plan: PatchPlan,
        manifest: PatchManifest,
        encoder: EmbeddingEncoder,
        provider: EmbeddingStoreProvider,
        policy: BatchPolicy,
        recovery: RecoveryPolicy,
        conversions: frozenset[tuple[ChannelOrder, ChannelOrder]],
        resample: ResampleMethod | None,
        version: int = 1,
        numerical: Any = None,
        authorization: HardwareValidationAuthorization | None = None,
        pending: list[ExecutionProvenance] | None = None,
    ) -> EmbeddingBagPayload | EmbeddingBagPayloadV2:
        spec, identity = encoder.input_spec, encoder.identity
        r = manifest.resolved
        source_state = PixelState.of_patch(
            r.width_px,
            r.height_px,
            d.channel_order,
            d.samples_per_pixel,
            d.dtype,
            r.effective_spacing_um,
        )
        # Everything below up to the store is validated without reading a pixel.
        chain = build_transform_chain(
            source_state,
            spec,
            channel_conversions=conversions,
            resample=resample,
            implementations=IMPLEMENTATIONS,
        )
        model_input = validate_model_input(source_state, spec, chain, policy.precision)
        resolution = ResolutionRecord.of(
            d.geometry.pixel_spacing, d.spacing_source, r, model_input, spec, chain
        )
        float_patch = r.width_px * r.height_px * d.samples_per_pixel * itemsize(spec.dtype)
        budget = policy.plan(
            patches=len(manifest.patches),
            decoded_patch_bytes=source_state.nbytes,
            model_input_patch_bytes=spec.patch_bytes,
            output_row_bytes=identity.output_dim * itemsize(identity.output_dtype),
            scratch_bytes=source_state.nbytes
            + SCRATCH_FLOAT_COPIES * float_patch
            + encoder.working_bytes(min(policy.max_batch_patches, len(manifest.patches))),
        )
        records = records_from_manifest(manifest)
        started = _utc()
        observed: tuple[ExecutionProfile, ExecutionPlacement] | None = None
        profile_notes: tuple[str, ...] = ()
        if version == 2:
            attestation = None
            if numerical is not None:
                verify = getattr(encoder, "verify_numerics", None)
                if verify is None:
                    raise NumericalPolicyError(
                        f"{STRICT_FP32} needs an encoder that verifies its dtypes (a torch encoder)"
                    )
                verify()
                attestation = numerical.attestation()
            observed = self._runtime_observer().observe(
                policy.device, _frameworks(identity), attestation
            )
            # Incomplete, unqualified or unauthorized profiles are refused here.
            profile_notes = require_qualified(observed[0], authorization)
        run: EmbeddingRunIdentity | EmbeddingRunIdentityV2 = EmbeddingRunIdentity(
            image_id=d.image_id,
            source_integrity=d.asset.source_checksum,
            scene=d.scene,
            plan_digest=plan.plan_digest,
            patch_manifest_digest=manifest.manifest_digest,
            records_digest=patch_ids_digest(records),
            encoder=identity,
            input_spec=spec,
            transforms=chain,
            precision=policy.precision,
            device=policy.device,
        )
        if observed is not None:
            profile = observed[0]
            run = EmbeddingRunIdentityV2(
                image_id=d.image_id,
                source_integrity=d.asset.source_checksum,
                scene=d.scene,
                plan_digest=plan.plan_digest,
                patch_manifest_digest=manifest.manifest_digest,
                records_digest=patch_ids_digest(records),
                encoder=identity,
                input_spec=spec,
                transforms=chain,
                precision=policy.precision,
                device_kind=profile.device_kind,
                execution_profile=profile,
            )
        header = EmbeddingStoreHeader(
            store_id=run.store_id,
            identity=run,
            layout=StoreLayout(
                len(records), identity.output_dim, identity.output_dtype, budget.batch_patches
            ),
            records=records,
            schema_version=run.schema_version,
        )
        source = LazyPatchSource(image, d, r.width_px, r.height_px)
        prior: tuple[ExecutionProvenance, ...] = ()
        if observed is not None and isinstance(provider, ProvenanceRecorder):
            prior = provider.provenance(header.store_id)  # before this session's records
            if numerical is not None:  # STARTED survives SIGKILL: it names this session's device
                provider.record_provenance(
                    ExecutionProvenance(
                        "embedding-store",
                        header.store_id,
                        run.value,
                        observed[0].ref,
                        observed[1],
                        ProvenanceOutcome.STARTED,
                        None,
                        started,
                        _utc(),
                    )
                )
        try:
            payload, outcome = self._embed_into_store(
                ctx,
                d,
                plan,
                manifest,
                encoder,
                provider,
                policy,
                recovery,
                budget,
                records,
                spec,
                identity,
                chain,
                resolution,
                run,
                header,
                source,
                observed,
                profile_notes,
                prior,
                None if numerical is None else numerical.check,
                None if numerical is None else numerical.mark_published,
            )
        except BaseException as exc:
            if observed is not None and isinstance(provider, ProvenanceRecorder):
                code = exc.code if isinstance(exc, DomainError) else type(exc).__name__
                try:
                    provider.record_provenance(
                        ExecutionProvenance(
                            "embedding-store",
                            header.store_id,
                            run.value,
                            observed[0].ref,
                            observed[1],
                            ProvenanceOutcome.FAILED,
                            code,
                            started,
                            _utc(),
                        )
                    )
                except Exception as secondary:  # never mask the original failure
                    exc.add_note(f"execution provenance could not be recorded: {secondary}")
            raise
        if observed is not None and isinstance(provider, ProvenanceRecorder):
            record = ExecutionProvenance(
                "embedding-store",
                header.store_id,
                run.value,
                observed[0].ref,
                observed[1],
                outcome,
                None,
                started,
                _utc(),
            )
            if pending is not None and numerical is not None:
                pending.append(record)  # written after the context has been released
            else:
                provider.record_provenance(record)
        return payload

    def _embed_into_store(
        self,
        ctx: StageContext,
        d: ImageDescription,
        plan: PatchPlan,
        manifest: PatchManifest,
        encoder: EmbeddingEncoder,
        provider: EmbeddingStoreProvider,
        policy: BatchPolicy,
        recovery: RecoveryPolicy,
        budget: BatchBudget,
        records: tuple[EmbeddingRecord, ...],
        spec: ModelInputSpec,
        identity: EncoderIdentity,
        chain: TransformChain,
        resolution: ResolutionRecord,
        run: EmbeddingRunIdentity | EmbeddingRunIdentityV2,
        header: EmbeddingStoreHeader,
        source: LazyPatchSource,
        observed: tuple[ExecutionProfile, ExecutionPlacement] | None,
        profile_notes: tuple[str, ...],
        prior: tuple[ExecutionProvenance, ...] = (),
        check: Callable[[], None] | None = None,
        published: Callable[[], None] | None = None,
    ) -> tuple[EmbeddingBagPayload | EmbeddingBagPayloadV2, ProvenanceOutcome]:
        store = provider.open(header, recovery=recovery)
        try:
            inspection = store.inspect()
            if (
                observed is not None
                and inspection.committed
                and inspection.state is not StoreState.FINALIZED
            ):
                # Q-N7: continuing a partially written store on another physical device is not
                # authorized. Enforced from provenance; the identity never binds placement.
                require_same_device_continuation(prior, observed[1])
            if check is not None:
                check()  # before protected work
            reused = inspection.state is StoreState.FINALIZED
            counters = None
            if not reused:
                counters = encode_into_store(
                    source=source,
                    chain=chain,
                    encoder=encoder,
                    store=store,
                    header=header,
                    budget=budget,
                    policy=policy,
                    skip=inspection.committed_indices,
                    before_commit=check,
                )
            verified = store.verify()
            # Limitations are deterministic statements of the configured encoder; they must not
            # depend on whether this run encoded or reused the store.
            report = encoder.runtime_report()
            limitations = (
                _limitations(identity.synthetic, resolution, chain.names) + report.limitations
            )
            out: AnyEmbeddingManifest = (
                EmbeddingManifest(
                    image_id=d.image_id,
                    source_integrity=d.asset.source_checksum,
                    scene=d.scene,
                    pipeline=ctx.pipeline,
                    reader=d.reader,
                    backend=d.backend,
                    operation=self.component,
                    plan_digest=plan.plan_digest,
                    patch_manifest_digest=manifest.manifest_digest,
                    patch_manifest_schema=manifest.schema_version,
                    patch_pixel_storage=manifest.pixel_storage,
                    run_identity=run.value,
                    encoder=identity,
                    input_spec=spec,
                    transforms=chain,
                    resolution=resolution,
                    precision=policy.precision,
                    device=policy.device,
                    embedding_dim=identity.output_dim,
                    embedding_dtype=identity.output_dtype,
                    row_count=len(records),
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
                    limitations=limitations,
                )
                if observed is None
                else self._manifest_v2(
                    ctx,
                    d,
                    plan,
                    manifest,
                    run,
                    identity,
                    spec,
                    chain,
                    resolution,
                    policy,
                    records,
                    provider,
                    header,
                    verified,
                    observed[0],
                    limitations + profile_notes,
                )
            )
            if reused:
                if inspection.finalized_manifest_digest != out.manifest_digest:
                    raise EmbeddingStoreIncompatibleError(
                        "the store was finalized with different provenance; it is not overwritten"
                    )
            else:
                if check is not None:
                    check()  # immediately before publication
                store.finalize(out)
            if published is not None:
                published()  # validated store established (created, resumed or reused)
            reference = store.reference
        finally:
            store.close()
        metrics = EmbeddingMetrics(
            patches=len(records),
            patches_encoded=counters.patches_encoded if counters else 0,
            patches_resumed=counters.patches_resumed if counters else len(records),
            batches_encoded=counters.batches_encoded if counters else 0,
            chunks_committed=counters.chunks_committed if counters else 0,
            chunks_resumed=counters.chunks_resumed if counters else header.layout.chunk_count,
            region_reads=source.reads,
            partially_acquired_reads=source.partially_acquired,
            max_live_regions=source.max_live,
            budget=budget,
            reused_finalized_store=reused,
            encoder_resources=report.resources
            + (() if observed is None else _placement_resources(observed[1])),
        )
        outcome = (
            ProvenanceOutcome.REUSED
            if reused
            else ProvenanceOutcome.RESUMED
            if inspection.committed
            else ProvenanceOutcome.CREATED
        )
        payload: EmbeddingBagPayload | EmbeddingBagPayloadV2 = (
            EmbeddingBagPayloadV2(out, reference, metrics)
            if isinstance(out, EmbeddingManifestV2)
            else EmbeddingBagPayload(out, reference, metrics)
        )
        return payload, outcome

    def _manifest_v2(
        self,
        ctx: StageContext,
        d: ImageDescription,
        plan: PatchPlan,
        manifest: PatchManifest,
        run: EmbeddingRunIdentity | EmbeddingRunIdentityV2,
        identity: EncoderIdentity,
        spec: ModelInputSpec,
        chain: TransformChain,
        resolution: ResolutionRecord,
        policy: BatchPolicy,
        records: tuple[EmbeddingRecord, ...],
        provider: EmbeddingStoreProvider,
        header: EmbeddingStoreHeader,
        verified: StoreVerification,
        profile: ExecutionProfile,
        limitations: tuple[str, ...],
    ) -> EmbeddingManifestV2:
        """The v2 manifest: no placement, no ordinal (they would reach dataset digests)."""
        return EmbeddingManifestV2(
            image_id=d.image_id,
            source_integrity=d.asset.source_checksum,
            scene=d.scene,
            pipeline=ctx.pipeline,
            reader=d.reader,
            backend=d.backend,
            operation=self.component,
            plan_digest=plan.plan_digest,
            patch_manifest_digest=manifest.manifest_digest,
            patch_manifest_schema=manifest.schema_version,
            patch_pixel_storage=manifest.pixel_storage,
            run_identity=run.value,
            encoder=identity,
            input_spec=spec,
            transforms=chain,
            resolution=resolution,
            precision=policy.precision,
            device_kind=profile.device_kind,
            execution_profile=profile,
            embedding_dim=identity.output_dim,
            embedding_dtype=identity.output_dtype,
            row_count=len(records),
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
            limitations=limitations,
        )


def _placement_resources(p: ExecutionPlacement) -> tuple[tuple[str, ConfigValue], ...]:
    """Placement as volatile run resources (operational; never part of a manifest)."""
    return tuple(
        (f"placement.{k}", v)
        for k, v in (
            ("device", p.device),
            ("physical_uuid", p.physical_uuid),
            ("pci_bus_id", p.pci_bus_id),
            ("cuda_visible_devices", p.cuda_visible_devices),
            ("hostname", p.hostname),
            ("worker_id", p.worker_id),
            ("pid", p.pid),
        )
        if v is not None
    )


def _limitations(
    synthetic: bool, resolution: ResolutionRecord, transforms: tuple[str, ...]
) -> tuple[str, ...]:
    out: list[str] = []
    if synthetic:
        out.append(
            "synthetic reference encoder: embeddings are an architectural test fixture with no "
            "biological or clinical meaning"
        )
    else:
        out.append(
            "pretrained encoder: successful inference establishes technical integration only, "
            "not clinical validity, biomarker accuracy or diagnostic use"
        )
    if resolution.extraction_spacing_um is None:
        out.append("physical spacing unknown: field of view is defined in pixels only")
    if resolution.spacing_relative_error:
        out.append(
            f"extraction spacing differs from the requested {resolution.requested_spacing_um} "
            f"µm/px by {resolution.spacing_relative_error:.2%} (no resampling performed)"
        )
    if "drop_alpha" in transforms:
        out.append("alpha dropped by declared transform; validity was taken from the patch plan")
    return tuple(out)
