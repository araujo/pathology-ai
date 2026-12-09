"""C-F2 (TASK-010-004 §2): reader corrections versus embedding identity and cache reuse.

The Unit 010-003 reader corrections change, for some pyramids, the level downsample the domain
sees (R-1: smaller axis ratio instead of OpenSlide's mean), every level-0 rectangle derived from
it, and the read provenance (R-2: `DECODE_SUBPIXEL`). None of them changes the pixels returned
for given level coordinates (reads are located with OpenSlide's downsample before and after).

These values enter the run identity through content, not through a reader version
(`ADAPTER_VERSION` is shared with the CZI adapter and was not changed, so CZI and SurGen
identities are untouched): `PatchPlan.plan_digest` (resolved downsample, candidate level-0
rectangles, mask digest), `PatchManifest` → `patch_manifest_digest` (per patch: downsample,
level-0 rectangle, effective spacing, decoder transformations, read-provenance digest), then
`EmbeddingRunIdentity.store_id`. A store is reused only when a run derives exactly its header
(`CachedStoreProvider`), so a store written under the old geometry is never reused.

A "historical" project is produced by emulating the 2b592ef adapter on a pyramid whose level
ratios differ per axis; a second project that reads it as its embedding cache re-extracts
every slide. The control (same pyramid, both projects on the current adapter) reuses every
store, so the refusal is caused by the identity, not by the cache mechanism.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("openslide", reason="optional extra pathology-ai[openslide]")
pytest.importorskip("torch", reason="optional extra pathology-ai[embedding]")
pytest.importorskip("PIL", reason="installed with the openslide extra")

import tests.project_support as project_support  # noqa: E402
from domain.geometry import PyramidLevel  # noqa: E402
from plugins.imaging.openslide.reader import DECODE_SUBPIXEL, OpenSlideImage  # noqa: E402
from tests.project_support import EXAMPLES, edit, materialize, run, tree, variant  # noqa: E402
from tests.tiff_support import write_variant  # noqa: E402

pytestmark = pytest.mark.filterwarnings("error")
STAGES = ("init", "validate", "plan", "extract")


def _odd_slide(path: Path, bgr: Any, image_format: str) -> None:
    """Aperio JPEG/RGB pyramid at 0.25 µm/px, 768 x 761 at level 0, so level 1 (384 x 381) has
    the size ratios 2.0 and 761/381: the domain downsample is the smaller one, OpenSlide's the
    mean. No 64-px level-1 patch reaches the far edge (the 2b592ef geometry refused those)."""
    assert image_format == "aperio-svs"
    rgb = np.ascontiguousarray(bgr[..., ::-1])
    level0 = np.ascontiguousarray(rgb.repeat(2, axis=0).repeat(2, axis=1)[:761])
    write_variant(path, "aperio-jpeg", level0, mpp=0.25)


def _historical_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    """The 2b592ef geometry and provenance: OpenSlide's mean downsample per level and no
    sub-pixel decoder note (read locations, hence pixels, were already the same)."""
    describe = OpenSlideImage._describe
    read_region = OpenSlideImage.read_region

    def old_describe(self: Any, *args: Any) -> Any:
        d = describe(self, *args)
        g = d.geometry
        levels = tuple(
            PyramidLevel(lv.index, lv.width, lv.height, 1.0 if lv.index == 0 else ds)
            for lv, ds in zip(g.levels, self._native_downsamples, strict=True)
        )
        geometry = dataclasses.replace(g, levels=levels)
        asset = dataclasses.replace(d.asset, spatial_reference=geometry)
        return dataclasses.replace(d, asset=asset)

    def old_read_region(self: Any, request: Any) -> Any:
        region = read_region(self, request)
        p = region.provenance
        kept = tuple(t for t in p.decoder_transformations if t != DECODE_SUBPIXEL)
        return dataclasses.replace(
            region, provenance=dataclasses.replace(p, decoder_transformations=kept)
        )

    monkeypatch.setattr(OpenSlideImage, "_describe", old_describe)
    monkeypatch.setattr(OpenSlideImage, "read_region", old_read_region)


def _extract(project: Path) -> dict[str, Any]:
    body: dict[str, Any] = {}
    for stage in STAGES:
        code, out = run(stage, "--project", str(project))
        assert code == 0, f"{stage}: {out}"
        assert isinstance(out, dict)
        body = out
    return body


def _header(store: Path) -> dict[str, Any]:
    body: dict[str, Any] = json.loads((store / "header.json").read_text("utf-8"))["body"]
    return body


def _by_image(project: Path, store_ids: set[str]) -> dict[str, dict[str, Any]]:
    out = {}
    for store_id in store_ids:
        header = _header(project / "artifacts" / "stores" / store_id)
        image = header["identity"]["image_id"]
        out[str(image["value"] if isinstance(image, dict) else image)] = header
    return out


def _pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, historical: bool) -> Any:
    monkeypatch.setattr(project_support, "write_slide", _odd_slide)
    owner = materialize(EXAMPLES / "synthetic-multiclass", tmp_path / "owner",
                        image_format="aperio-svs")  # fmt: skip
    # Tissue mask at level 0: a full read of a reduced level was refused by the 2b592ef geometry
    # (R-1), so historical stores of such pyramids can only have come from a level-0 mask.
    mask0 = {"stage": "tissue", "key": "mask_level", "value": 0}
    edit(owner, lambda d: d["extraction"]["overrides"].append(mask0))
    with monkeypatch.context() as m:
        if historical:
            _historical_adapter(m)
        first = _extract(owner)
    cache = owner / "artifacts" / "stores"
    before = tree(cache)

    def reader(d: dict[str, Any]) -> None:
        d["project"]["id"] = "cache-reader"
        d["artifacts"]["embedding_cache"] = str(Path("..") / "owner" / "artifacts" / "stores")

    second = _extract(variant(owner, tmp_path / "reader", reader))
    assert tree(cache) == before  # the cache is read-only either way
    return owner, first, tmp_path / "reader", second


def test_unchanged_geometry_reuses_every_cached_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, first, _, second = _pair(tmp_path, monkeypatch, historical=False)
    assert second["stores"] == {"reused_from_cache": first["slides"]}


def test_stores_written_under_the_old_geometry_are_never_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, first, reader, second = _pair(tmp_path, monkeypatch, historical=True)
    assert second["stores"] == {"created": first["slides"]}  # nothing reused from the cache
    old = {p.name for p in (owner / "artifacts" / "stores").iterdir()} - {".locks"}
    new = {p.name for p in (reader / "artifacts" / "stores").iterdir()} - {".locks"}
    assert len(old) == len(new) == first["slides"] and not old & new
    # What differs is what the corrections changed: the level-0 rectangles and effective
    # spacing derived from the level downsample (and, in the patch manifest, the downsample and
    # the decoder note), hence plan and manifest digests. Planned level rectangles are the same.
    before, after = _by_image(owner, old), _by_image(reader, new)
    assert set(before) == set(after)
    for image_id, o in before.items():
        n = after[image_id]
        assert o["identity"]["plan_digest"] != n["identity"]["plan_digest"]
        assert o["identity"]["patch_manifest_digest"] != n["identity"]["patch_manifest_digest"]
        ro, rn = o["records"], n["records"]
        assert [r["level_rect"] for r in ro] == [r["level_rect"] for r in rn]
        assert all(a["level0"] != b["level0"] for a, b in zip(ro, rn, strict=True))
        assert all(
            a["effective_spacing_um"][1] > b["effective_spacing_um"][1]
            for a, b in zip(ro, rn, strict=True)
        )
