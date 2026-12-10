"""SPEC-010 Unit 010-004 (D4, D-13; TASK-010-004 §6, A8–A10): filesystem and storage preflight.

Filesystem types and capacities are injected: the policy is tested without mounting network or
ephemeral filesystems. One integration case runs `pathology-ai-project` on this host.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import infrastructure.instance as instance
from domain.errors import InstancePreflightError
from infrastructure.filesystems import Capacity
from infrastructure.instance import (
    ENGINEERING_HOST,
    EPHEMERAL_ACK,
    INSTANCE_ROOT_ENV,
    REFUSED,
    STORAGE_RESERVE_ENV,
    SUPPORTED,
    classify,
    preflight,
)

GiB = 2**30


def _space(free: int, total: int = 1000 * GiB) -> object:
    return lambda _p: Capacity("1", free, total)


def _types(mapping: dict[str, str | None], default: str | None = "ext4") -> object:
    def kind(path: Path) -> str | None:
        for key, value in mapping.items():
            if key in str(path):
                return value
        return default

    return kind


def _run(tmp_path: Path, types: dict[str, str | None], **kw: object) -> instance.Preflight:
    for name in ("artifacts", "dataset", "wsi", "cache"):
        (tmp_path / name).mkdir(exist_ok=True)
    args: dict[str, object] = {
        "artifact_root": tmp_path / "artifacts",
        "read_roots": {
            "dataset": tmp_path / "dataset",
            "wsi root wsi": tmp_path / "wsi",
            "embedding cache": tmp_path / "cache",
        },  # fmt: skip
        "ephemeral_ack": False,
        "estimate_bytes": 10 * GiB,
        "instance": None,
        "environ": {},
        "system": "Linux",
        "fs_type": _types(types),
        "space": _space(500 * GiB),
    }
    args.update(kw)
    return preflight(**args)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("system", "kind", "ack", "verdict"),
    [
        ("Linux", "ext4", False, SUPPORTED),
        ("Linux", "xfs", False, SUPPORTED),
        ("Linux", "tmpfs", False, REFUSED),
        ("Linux", "overlay", False, REFUSED),
        ("Linux", "tmpfs", True, EPHEMERAL_ACK),
        ("Linux", "overlay", True, EPHEMERAL_ACK),
        ("Linux", "nfs4", True, REFUSED),
        ("Linux", "lustre", False, REFUSED),
        ("Linux", "fuse.sshfs", False, REFUSED),
        ("Linux", "fuse.juicefs", False, REFUSED),  # an unlisted FUSE type: not assumed safe
        ("Linux", "btrfs", False, REFUSED),  # local, but not the supported deployment policy
        ("Linux", "zfs", False, REFUSED),
        ("Linux", None, False, REFUSED),  # undeterminable: fail closed
        ("Darwin", "apfs", False, ENGINEERING_HOST),
        ("Darwin", "hfs", False, ENGINEERING_HOST),
        ("Darwin", "smbfs", False, REFUSED),
        ("Darwin", "exfat", False, REFUSED),
        ("Windows", "ntfs", False, REFUSED),
    ],
)
def test_filesystem_policy(system: str, kind: str | None, ack: bool, verdict: str) -> None:
    """A8: ext4/XFS supported on Linux; tmpfs/overlay only acknowledged (engineering); network,
    cluster, FUSE, other and unknown types refused; macOS kept as the engineering host."""
    check = classify("artifact root", Path("/x"), kind, system, ephemeral_ack=ack, remote="r")
    assert check.verdict == verdict, check.reason


def test_a_supported_host_passes_with_no_refusal(tmp_path: Path) -> None:
    pf = _run(tmp_path, {})
    assert pf.refusals == [] and pf.warnings == []
    assert {c.role for c in pf.checks} == {"artifact root", "dataset", "wsi root wsi",
                                            "embedding cache"}  # fmt: skip
    assert pf.storage["extraction_estimate_bytes"] == 10 * GiB
    pf.require()


def test_remote_sources_and_network_artifacts_are_refused(tmp_path: Path) -> None:
    """A8: remote WSI sources stay refused in R1 (D-13); writable roots never on network or
    cluster filesystems."""
    pf = _run(tmp_path, {"wsi": "nfs", "artifacts": "gpfs"})
    joined = " | ".join(pf.refusals)
    assert "remote WSI sources and caches are refused in R1 (D-13)" in joined
    assert "network and cluster filesystems are refused for writable artifacts" in joined
    with pytest.raises(InstancePreflightError, match="2 preflight refusal"):
        pf.require()


def test_ephemeral_storage_needs_an_acknowledgement_and_stays_a_warning(tmp_path: Path) -> None:
    refused = _run(tmp_path, {"artifacts": "overlay"})
    assert any("ephemeral_storage_acknowledged: true" in r for r in refused.refusals)
    accepted = _run(tmp_path, {"artifacts": "overlay"}, ephemeral_ack=True)
    assert accepted.refusals == []
    assert any("not a deployment certification" in w for w in accepted.warnings)


def test_storage_reserve_and_estimates(tmp_path: Path) -> None:
    """A9: below the reserve, refused with what to do; an estimate above the usable space is a
    warning (an upper bound, not a quota); the reserve is configurable."""
    low = _run(tmp_path, {}, space=_space(5 * GiB))  # default reserve: max(10 GiB, 5 %)
    assert any(STORAGE_RESERVE_ENV in r and "reserve" in r for r in low.refusals)
    tight = _run(tmp_path, {}, space=_space(60 * GiB), estimate_bytes=100 * GiB)
    assert tight.refusals == [] and any("upper-bound estimate" in w for w in tight.warnings)
    configured = _run(tmp_path, {}, space=_space(5 * GiB), environ={STORAGE_RESERVE_ENV: "1024"},
                      estimate_bytes=None)  # fmt: skip
    assert configured.refusals == [] and configured.storage["reserve_bytes"] == 1024
    bad = _run(tmp_path, {}, environ={STORAGE_RESERVE_ENV: "ten"})
    assert any("whole number of bytes" in r for r in bad.refusals)
    assert "not a quota" in str(tight.storage["note"])


@pytest.mark.parametrize(
    ("value", "reserve"),
    [("0", 0), ("1", 1), ("5368709120", 5 * GiB), ("0005", 5), (str(2**70), 2**70)],
)
def test_valid_reserve_overrides_replace_both_default_terms(value: str, reserve: int) -> None:
    """C-I2: the override is exactly that many bytes, replacing max(10 GiB, 5 %)."""
    r = instance.storage_reserve({STORAGE_RESERVE_ENV: value})
    assert r.floor(10**6 * GiB) == r.floor(1) == reserve


@pytest.mark.parametrize(
    "value", ["", " ", "-1", "+5", "1.5", "1e9", "10GiB", "10 GiB", " 10", "10\n", "0x10",
              "\u00b2", "\u0661\u0662", "1_000"],
)  # fmt: skip
def test_invalid_and_negative_reserve_overrides_are_refused_with_the_rule(value: str) -> None:
    """C-I2: never a crash, never a silent default; the message states the unit and the syntax
    (non-ASCII digits such as a superscript two once reached int() unguarded)."""
    with pytest.raises(InstancePreflightError) as err:
        instance.storage_reserve({STORAGE_RESERVE_ENV: value})
    message = str(err.value)
    assert STORAGE_RESERVE_ENV in message and "whole number of bytes" in message
    assert "non-negative" in message and "no sign, unit or spaces" in message


def test_the_reserve_boundary_and_volume_sizes(tmp_path: Path) -> None:
    """C-I2: refused at exactly the reserve, accepted one byte above; the default is 10 GiB on
    volumes up to 200 GiB and 5 % above; a volume smaller than the reserve gets its own reason;
    the report states capacity, free space, the reserve and its source in bytes."""
    at = _run(tmp_path, {}, space=_space(10 * GiB, 100 * GiB), estimate_bytes=None)
    assert len(at.refusals) == 1 and "at or below the reserve" in at.refusals[0]
    assert "10737418240 bytes (10.00 GiB)" in at.refusals[0]
    above = _run(tmp_path, {}, space=_space(10 * GiB + 1, 100 * GiB), estimate_bytes=None)
    assert above.refusals == []
    assert above.storage["reserve_bytes"] == 10 * GiB
    assert above.storage["capacity_bytes"] == 100 * GiB
    assert above.storage["free_bytes"] == 10 * GiB + 1
    assert str(above.storage["reserve_source"]).startswith("default: max(10 GiB, 5 %")
    assert _run(tmp_path, {}, space=_space(50 * GiB, 200 * GiB)).storage["reserve_bytes"] == (
        10 * GiB
    )
    large = _run(tmp_path, {}, space=_space(50 * GiB, 1000 * GiB), estimate_bytes=None)
    assert large.storage["reserve_bytes"] == 50 * GiB and len(large.refusals) == 1
    # Small notebook volume: the default reserve exceeds the whole filesystem.
    small = _run(tmp_path, {}, space=_space(7 * GiB, 8 * GiB), estimate_bytes=None)
    assert len(small.refusals) == 1
    assert "not smaller than the capacity" in small.refusals[0]
    assert STORAGE_RESERVE_ENV in small.refusals[0] and "8.00 GiB" in small.refusals[0]
    fitted = _run(tmp_path, {}, space=_space(7 * GiB, 8 * GiB), estimate_bytes=None,
                  environ={STORAGE_RESERVE_ENV: str(GiB)})  # fmt: skip
    assert fitted.refusals == [] and fitted.storage["reserve_bytes"] == GiB
    assert fitted.storage["reserve_source"] == f"${STORAGE_RESERVE_ENV}"
    # An override of 0 disables the margin; only a full filesystem is then refused.
    assert _run(tmp_path, {}, space=_space(1), environ={STORAGE_RESERVE_ENV: "0"},
                estimate_bytes=None).refusals == []  # fmt: skip
    assert _run(tmp_path, {}, space=_space(0), environ={STORAGE_RESERVE_ENV: "0"},
                estimate_bytes=None).refusals != []  # fmt: skip


def test_no_storage_guarantee_is_claimed(tmp_path: Path) -> None:
    """C-I2: the reserve is a threshold, the estimate an upper bound; neither is a reservation
    or a quota, and quotas are not seen by statvfs."""
    report = _run(tmp_path, {}, space=_space(60 * GiB), estimate_bytes=100 * GiB).report()
    storage = report["storage"]
    assert isinstance(storage, dict)
    assert "not a reservation" in storage["reserve_note"]
    assert "quotas" in storage["reserve_note"]
    assert "not a quota" in storage["note"]
    warnings = report["warnings"]
    assert isinstance(warnings, list)
    text = " ".join(str(v) for v in [*storage.values(), *warnings]).lower()
    assert "guarantee" not in text and "reserved for" not in text


def test_the_reserve_is_measured_on_the_artifact_filesystem(tmp_path: Path) -> None:
    """C-I2: the real host lookup (no injected capacity) reports consistent byte counts."""
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    pf = preflight(artifact_root=tmp_path / "artifacts" / "not-yet", read_roots={},
                   ephemeral_ack=False, estimate_bytes=None, instance=None,
                   environ={STORAGE_RESERVE_ENV: "0"})  # fmt: skip
    s = pf.storage
    assert isinstance(s["capacity_bytes"], int) and isinstance(s["free_bytes"], int)
    assert 0 <= s["free_bytes"] <= s["capacity_bytes"] and s["reserve_bytes"] == 0


def test_permissions_and_ownership_are_refused_with_reasons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A9, A10: unwritable artifact root, unreadable source root, roots owned by another
    account."""
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts").chmod(0o500)
    (tmp_path / "wsi").mkdir()
    (tmp_path / "wsi").chmod(0o000)
    try:
        pf = _run(tmp_path, {})
    finally:
        (tmp_path / "artifacts").chmod(0o700)
        (tmp_path / "wsi").chmod(0o700)
    joined = " | ".join(pf.refusals)
    assert "artifact root" in joined and "not writable by this user" in joined
    assert "wsi root wsi" in joined and "not a readable directory" in joined
    other = os.geteuid() + 1
    monkeypatch.setattr(os, "geteuid", lambda: other)
    foreign = _run(tmp_path, {})
    assert any("owned by another account" in r for r in foreign.refusals)


def test_the_instance_root_and_its_lock_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "instance"
    root.mkdir(mode=0o700)
    monkeypatch.setenv(INSTANCE_ROOT_ENV, str(root))
    assert instance.instance_root() == root.resolve()
    pf = _run(tmp_path, {}, instance=root)
    assert pf.refusals == [] and "does not coordinate researchers" in str(pf.instance)
    (root / "locks").mkdir(mode=0o700)
    (root / "locks").chmod(0o775)
    bad = _run(tmp_path, {}, instance=root)
    assert any("lock namespace" in r for r in bad.refusals)
    (root / "locks").rmdir()
    (root / "locks").symlink_to(tmp_path)
    assert any("real directory" in r for r in _run(tmp_path, {}, instance=root).refusals)
    ephemeral = _run(tmp_path, {"instance": "tmpfs"}, instance=root)
    assert any("instance root" in r for r in ephemeral.refusals)
