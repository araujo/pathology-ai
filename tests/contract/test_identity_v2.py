"""SPEC-009 Unit 002: v2 identities, `exact@2`, version dispatch and provenance (synthetic).

Hardware-dependent cases use synthetic profiles from `tests.execution_support`. The same
assertions against real NVIDIA devices are in `test_identity_v2_hardware.py` and are reported as
BLOCKED BY HARDWARE when no such devices exist.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from domain.embedding import (
    EMBEDDING_STORE_SCHEMA_V2,
    EmbeddingRunIdentity,
    EmbeddingRunIdentityV2,
    EmbeddingStoreHeader,
)
from domain.errors import (
    CheckpointIncompatibleError,
    EmbeddingCompatibilityError,
    EmbeddingStoreCorruptError,
    EmbeddingStoreIncompatibleError,
    InvalidManifestError,
    ModelInputContractError,
)
from domain.execution import ExecutionProvenance, ProvenanceOutcome
from domain.hashing import digest, to_canonical
from domain.ids import Version
from domain.mil import (
    EXACT,
    EXACT_ANY_DEVICE,
    EXACT_V2,
    EmbeddingCompatibility,
    EmbeddingCompatibilityV2,
    compatibility_of,
)
from domain.mil_training import CheckpointDescriptorV2, ExperimentSpecV2, index_tensors
from infrastructure.embedding_store import (
    HEADER,
    NumpyEmbeddingStoreProvider,
    _read_document,
    header_from_body,
)
from infrastructure.mil_artifacts import DESCRIPTOR, DirectoryCheckpointStore
from infrastructure.mil_bags import NumpyBagSource
from plugins.synthetic.mil import write_bag
from tests.contract.test_embedding_store import make_header
from tests.contract.test_mil_checkpoints import TENSORS, _descriptor, _experiment
from tests.execution_support import (
    FakeObserver,
    make_profile,
    placement,
    with_profile,
    write_bag_v2,
)
from tests.mil_support import BINARY, cohort

_V1 = make_header().identity
assert isinstance(_V1, EmbeddingRunIdentity)
V1: EmbeddingRunIdentity = _V1


def v2_of(profile: Any, v1: EmbeddingRunIdentity = V1) -> EmbeddingRunIdentityV2:
    return EmbeddingRunIdentityV2(
        image_id=v1.image_id,
        source_integrity=v1.source_integrity,
        scene=v1.scene,
        plan_digest=v1.plan_digest,
        patch_manifest_digest=v1.patch_manifest_digest,
        records_digest=v1.records_digest,
        encoder=v1.encoder,
        input_spec=v1.input_spec,
        transforms=v1.transforms,
        precision=v1.precision,
        device_kind=profile.device_kind,
        execution_profile=profile,
    )


def experiment_v2(profile: Any) -> ExperimentSpecV2:
    v1 = _experiment()
    return ExperimentSpecV2(
        name=v1.name,
        task=v1.task,
        model=v1.model,
        training=replace(v1.training, device=profile.device_kind),
        dataset_ref=v1.dataset_ref,
        dataset_digest=v1.dataset_digest,
        split_digest=v1.split_digest,
        compatibility_policy="exact@2",
        compatibility_key=v1.compatibility_key,
        loss=v1.loss,
        execution_profile=profile,
    )


# --------------------------------------------------------------------------- T1 equivalent GPUs


def test_equivalent_gpus_with_different_ordinals_share_every_identity(tmp_path: Path) -> None:
    observer = FakeObserver()
    (p0, where0), (p1, where1) = (
        observer.observe("cuda:0", ("torch",)),
        observer.observe("cuda:1", ("torch",)),
    )
    assert where0 != where1  # placement differs: ordinal, UUID, PCI bus
    assert p0 == p1 and p0.digest == p1.digest
    a, b = v2_of(p0), v2_of(p1)
    assert a.store_id == b.store_id and a.value == b.value
    assert EmbeddingCompatibilityV2.of(a).key == EmbeddingCompatibilityV2.of(b).key
    e0, e1 = experiment_v2(p0), experiment_v2(p1)
    assert e0.identity == e1.identity
    # the Unit 001 claim is keyed by the experiment identity: one lock for both workers
    from infrastructure.locking import lock_path

    assert lock_path(tmp_path, e0.identity) == lock_path(tmp_path, e1.identity)


# --------------------------------------------------------------------------- T2/T3/T4 differences


@pytest.mark.parametrize(
    "field,value",
    [
        ("accelerator_model", "NVIDIA H100 80GB HBM3"),
        ("accelerator_model", "NVIDIA A100-PCIE-40GB"),
        ("compute_capability", "9.0"),
        ("nvidia_driver", "550.90.07"),
        ("cuda_runtime", "12.1"),
        ("cudnn", "90300"),
        ("cublas", "12.1.3"),
    ],
)
def test_any_cuda_profile_difference_separates_identities_and_keys(field: str, value: str) -> None:
    a = make_profile("cuda")
    b = with_profile(a, **{field: value})
    ia, ib = v2_of(a), v2_of(b)
    assert ia.store_id != ib.store_id
    assert EmbeddingCompatibilityV2.of(ia).key != EmbeddingCompatibilityV2.of(ib).key
    assert experiment_v2(a).identity != experiment_v2(b).identity


def test_cpu_mps_and_cuda_never_share_identities() -> None:
    ids = {v2_of(make_profile(k)).store_id for k in ("cpu", "mps", "cuda")}
    keys = {EmbeddingCompatibilityV2.of(v2_of(make_profile(k))).key for k in ("cpu", "mps", "cuda")}
    assert len(ids) == 3 and len(keys) == 3


def _dataset(root: Path, stores: dict[str, str], policy: Any) -> Any:
    from application.mil_dataset import MILDatasetService
    from tests.mil_support import Cohort

    c = cohort(root / "v1", BINARY, groups_per_class=2, seed=3)
    labels = Cohort(c.task, c.slides, stores, root).labels()
    return MILDatasetService(NumpyBagSource([root / "v1", root / "v2"])).build(
        dataset_id=c.dataset().dataset_id,
        version=Version("1"),
        task=BINARY,
        policy=policy,
        labels=labels,
        stores=stores,
    )


def _v2_stores(root: Path, profiles: list[Any]) -> tuple[Any, dict[str, str]]:
    c = cohort(root / "v1", BINARY, groups_per_class=2, seed=3)
    provider = NumpyEmbeddingStoreProvider(root / "v2")
    stores = {
        s.slide_id: write_bag_v2(provider, s.slide_id, s.rows, profiles[i % len(profiles)])
        for i, s in enumerate(c.slides)
    }
    return c, stores


def test_a_v2_dataset_builds_from_equivalent_profiles(tmp_path: Path) -> None:
    observer = FakeObserver()
    p0, p1 = observer.observe("cuda:0", ("torch",))[0], observer.observe("cuda:1", ("torch",))[0]
    _, stores = _v2_stores(tmp_path, [p0, p1])
    d = _dataset(tmp_path, stores, EXACT_V2)
    assert d.compatibility_policy == "exact@2" and d.schema_version.endswith("mil-dataset/1")


@pytest.mark.parametrize(
    "other,named",
    [
        (lambda p: with_profile(p, accelerator_model="NVIDIA H100 80GB HBM3"), "accelerator_model"),
        (lambda p: with_profile(p, nvidia_driver="550.90.07"), "nvidia_driver"),
        (lambda p: make_profile("mps"), "device kind"),
        (lambda p: make_profile("cpu"), "device kind"),
    ],
)
def test_mixed_profiles_never_form_a_dataset(tmp_path: Path, other: Any, named: str) -> None:
    base = make_profile("cuda")
    _, stores = _v2_stores(tmp_path, [base, other(base)])
    with pytest.raises(EmbeddingCompatibilityError, match=named):
        _dataset(tmp_path, stores, EXACT_V2)


# --------------------------------------------------------------------------- T9 v1/v2 never mix


@pytest.mark.parametrize("policy", [EXACT, EXACT_ANY_DEVICE, EXACT_V2])
def test_mixed_v1_v2_datasets_are_rejected_under_every_policy(tmp_path: Path, policy: Any) -> None:
    c, stores = _v2_stores(tmp_path, [make_profile("cpu")])
    first = c.slides[0]
    stores[first.slide_id] = write_bag(
        NumpyEmbeddingStoreProvider(tmp_path / "v1"), first.slide_id, first.rows
    )
    with pytest.raises(EmbeddingCompatibilityError, match="bags only"):
        _dataset(tmp_path, stores, policy)


def test_policies_refuse_the_other_version_directly() -> None:
    v2 = v2_of(make_profile("cpu"))
    for policy in (EXACT, EXACT_ANY_DEVICE):
        with pytest.raises(EmbeddingCompatibilityError):
            compatibility_of(v2, policy)
        with pytest.raises(EmbeddingCompatibilityError):
            EmbeddingCompatibility.of(v2, policy)
    with pytest.raises(EmbeddingCompatibilityError):
        compatibility_of(V1, EXACT_V2)
    assert compatibility_of(V1, EXACT) == EmbeddingCompatibility.of(V1, EXACT)  # v1 unchanged


# --------------------------------------------------------------------------- version domains


def test_v2_digests_are_domain_separated_from_v1() -> None:
    v2 = v2_of(make_profile("cpu"))
    assert v2.value != digest(v2) and v2.value == digest(
        {"domain": "pathology-ai.embedding-run-identity/2", "identity": to_canonical(v2)}
    )
    assert V1.value == digest(V1)  # v1 unchanged
    assert to_canonical(v2)["schema_version"] == EMBEDDING_STORE_SCHEMA_V2
    exp = experiment_v2(make_profile("cpu"))
    assert exp.identity != _experiment().identity
    assert exp.identity.startswith("pai-milexp-")  # prefix preserved (Q-A1)


def test_header_and_identity_versions_must_agree() -> None:
    v2 = v2_of(make_profile("cpu"))
    h = make_header()
    with pytest.raises(InvalidManifestError, match="never mixed"):
        EmbeddingStoreHeader(v2.store_id, v2, h.layout, h.records)  # v1 schema, v2 identity
    with pytest.raises(InvalidManifestError, match="never mixed"):
        EmbeddingStoreHeader(V1.store_id, V1, h.layout, h.records, EMBEDDING_STORE_SCHEMA_V2)


def test_v2_experiments_refuse_ordinals_and_v1_policies() -> None:
    p = make_profile("cuda")
    with pytest.raises(ModelInputContractError, match="device kind"):
        replace(experiment_v2(p), training=replace(_experiment().training, device="cuda:1"))
    with pytest.raises(ModelInputContractError, match="exact@2"):
        replace(experiment_v2(p), compatibility_policy="exact@1")
    with pytest.raises(ModelInputContractError, match="another device kind"):
        replace(experiment_v2(p), execution_profile=make_profile("cpu"))


# --------------------------------------------------------------------------- T12 dispatch


def _v2_store(root: Path) -> tuple[str, Path]:
    store_id = write_bag_v2(
        NumpyEmbeddingStoreProvider(root), "s", np.ones((10, 8), np.float32), make_profile("cpu")
    )
    return store_id, root / store_id


def test_store_headers_dispatch_on_their_schema(tmp_path: Path) -> None:
    store_id, d = _v2_store(tmp_path)
    body = _read_document(d / HEADER)
    assert isinstance(header_from_body(body).identity, EmbeddingRunIdentityV2)
    with pytest.raises(EmbeddingStoreIncompatibleError, match="unsupported store schema"):
        header_from_body({**body, "schema_version": "pathology-ai.embedding-store/3"})
    with pytest.raises(EmbeddingStoreCorruptError):  # a v2 body presented as v1
        header_from_body({**body, "schema_version": "pathology-ai.embedding-store/1"})
    v1_body = to_canonical(make_header())
    with pytest.raises(EmbeddingStoreCorruptError):  # a v1 body presented as v2
        header_from_body({**v1_body, "schema_version": EMBEDDING_STORE_SCHEMA_V2})
    assert isinstance(header_from_body(v1_body).identity, EmbeddingRunIdentity)


def test_manifest_and_store_versions_must_agree(tmp_path: Path) -> None:
    store_id, d = _v2_store(tmp_path)
    doc = json.loads((d / "manifest.json").read_text())
    body = {**doc["body"], "schema_version": "pathology-ai.embedding-manifest/1"}
    (d / "manifest.json").write_text(json.dumps({"body": body, "digest": digest(body)}))
    reader = NumpyEmbeddingStoreProvider(tmp_path).open_existing(store_id)
    with pytest.raises(EmbeddingStoreCorruptError, match="does not match the store schema"):
        reader.finalized_manifest()


def _descriptor_v2(profile: Any) -> CheckpointDescriptorV2:
    exp = experiment_v2(profile)
    entries, sha, size = index_tensors([(t.name, t.dtype, t.shape, t.data) for t in TENSORS])
    d1 = _descriptor()
    return CheckpointDescriptorV2(
        experiment=exp,
        experiment_identity=exp.identity,
        tensors=entries,
        weights_sha256=sha,
        weights_bytes=size,
        history=d1.history,
        parameter_count=d1.parameter_count,
        limitations=d1.limitations,
    )


def test_checkpoints_dispatch_on_their_schema(tmp_path: Path) -> None:
    store = DirectoryCheckpointStore(tmp_path)
    d2, d1 = _descriptor_v2(make_profile("cpu")), _descriptor()
    store.save(d2, TENSORS)
    store.save(d1, TENSORS)
    assert isinstance(store.load(d2.experiment_identity)[0], CheckpointDescriptorV2)
    assert store.load(d1.experiment_identity)[0] == d1
    assert d2.checkpoint_id != d1.checkpoint_id
    path = tmp_path / d2.experiment_identity / DESCRIPTOR
    doc = json.loads(path.read_text())
    body = {**doc["body"], "schema_version": "pathology-ai.mil-checkpoint/9"}
    path.write_text(json.dumps({"body": body, "digest": digest(body)}))
    with pytest.raises(CheckpointIncompatibleError, match="unsupported checkpoint schema"):
        store.find(d2.experiment_identity)


# --------------------------------------------------------------------------- provenance records


def _record(identity: str, device: str, outcome: ProvenanceOutcome) -> ExecutionProvenance:
    return ExecutionProvenance(
        "embedding-store",
        identity,
        None,
        make_profile("cuda").ref,
        placement(device),
        outcome,
        "X" if outcome is ProvenanceOutcome.FAILED else None,
        "2026-11-30T00:00:00.000000Z",
        "2026-11-30T00:00:01.000000Z",
    )


def test_provenance_is_append_only_and_linked_to_its_identity(tmp_path: Path) -> None:
    provider = NumpyEmbeddingStoreProvider(tmp_path)
    sid = v2_of(make_profile("cuda")).store_id
    outcomes = [ProvenanceOutcome.FAILED, ProvenanceOutcome.CREATED, ProvenanceOutcome.REUSED]
    for i, outcome in enumerate(outcomes * 10):
        provider.record_provenance(_record(sid, f"cuda:{i % 2}", outcome))
    records = provider.provenance(sid)
    assert len(records) == 30 and len(list((tmp_path / ".provenance" / sid).iterdir())) == 30
    assert {r.placement.device for r in records} == {"cuda:0", "cuda:1"}
    assert all(r.artifact_identity == sid for r in records)
    other = v2_of(make_profile("cpu")).store_id
    assert provider.provenance(other) == ()
    assert not (tmp_path / sid).exists()  # nothing written into (or as) an artifact directory


def test_tampered_or_misfiled_provenance_is_refused(tmp_path: Path) -> None:
    provider = NumpyEmbeddingStoreProvider(tmp_path)
    sid = v2_of(make_profile("cuda")).store_id
    path = Path(provider.record_provenance(_record(sid, "cuda:0", ProvenanceOutcome.CREATED)))
    doc = json.loads(path.read_text())
    doc["body"]["placement"]["hostname"] = "elsewhere"
    path.write_text(json.dumps(doc))
    with pytest.raises(InvalidManifestError, match="integrity"):
        provider.provenance(sid)
