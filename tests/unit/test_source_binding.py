"""SPEC-009 Unit 005-A, work package A: bound WSI sources (`infrastructure.source_binding`).

Mechanism-level acceptance A01–A05, A07 and A08 for every binding mechanism available on this
host (spec 009-005 §13). The orchestrated, end-to-end versions are in
`tests/integration/test_orchestration_source_integrity.py`.

What each test proves: the bytes a reader obtains through the bound view are the verified bytes,
whatever happens to the job's path afterwards; and `check()` refuses (`JOB_INPUT_INTEGRITY`) once
the source was replaced, substituted or modified.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pytest

from domain.errors import JobInputIntegrityError
from infrastructure.source_binding import (
    BOUND_DIRECTORY,
    CLONE,
    DESCRIPTOR,
    SourceUnavailableError,
    bind_source,
    default_mechanisms,
    discard_bound_sources,
)

VERIFIED = b"PAI-VERIFIED-SOURCE\n" + bytes(range(256)) * 64
OTHER = b"PAI-OTHER-SOURCE\n" + bytes(reversed(range(256))) * 64


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _available(mechanism: str, tmp: Path) -> bool:
    src = tmp / "probe.bin"
    src.write_bytes(b"probe")
    try:
        with bind_source(src, _sha(b"probe"), tmp, what="probe", mechanisms=(mechanism,)):
            return True
    except JobInputIntegrityError:
        return False
    finally:
        src.unlink()


@pytest.fixture(params=[CLONE, DESCRIPTOR])
def mechanism(request: pytest.FixtureRequest, tmp_path: Path) -> str:
    m = str(request.param)
    if m not in default_mechanisms() or not _available(m, tmp_path):
        pytest.skip(f"BLOCKED BY PLATFORM: the {m} binding is not available on {sys.platform}")
    return m


def _consume(path: Path, mechanism: str) -> bytes | None:
    """What a reader obtains from the view: the verified bytes, or (macOS `/.vol` descriptor
    view of an unlinked inode only) nothing at all, because the open itself is refused."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        assert mechanism == DESCRIPTOR and sys.platform == "darwin"
        return None


def _source(tmp: Path, data: bytes = VERIFIED, name: str = "slide.svs") -> Path:
    path = tmp / "data" / name
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(data)
    return path


def _workspace(tmp: Path, name: str = "attempt") -> Path:
    path = tmp / name
    path.mkdir(mode=0o700)
    return path


def test_a01_an_unchanged_source_is_bound_and_verified(tmp_path: Path, mechanism: str) -> None:
    src = _source(tmp_path)
    ws = _workspace(tmp_path)
    bound = bind_source(src, _sha(VERIFIED), ws, what="slide", mechanisms=(mechanism,))
    try:
        assert bound.mechanism == mechanism and bound.evidence() == {"source_binding": mechanism}
        if mechanism == CLONE:  # a private read-only snapshot in the attempt directory
            assert bound.reader_path.parent == ws / BOUND_DIRECTORY
            assert oct((ws / BOUND_DIRECTORY).stat().st_mode & 0o777) == "0o700"
            assert oct(bound.reader_path.stat().st_mode & 0o777) == "0o400"
        else:  # the verified inode, by descriptor or inode path; never the job's path
            assert bound.reader_path != src and src.name not in str(bound.reader_path)
        assert bound.reader_path.read_bytes() == VERIFIED
        bound.check()
    finally:
        bound.close()
    assert not (ws / BOUND_DIRECTORY).exists()  # nothing is left behind
    assert src.read_bytes() == VERIFIED  # the original is never touched


def test_a02_a_source_replaced_after_verification_never_reaches_the_reader(
    tmp_path: Path, mechanism: str
) -> None:
    src = _source(tmp_path)
    with bind_source(
        src, _sha(VERIFIED), _workspace(tmp_path), what="s", mechanisms=(mechanism,)
    ) as b:
        other = _source(tmp_path, OTHER, "other.svs")
        os.replace(other, src)  # atomic path replacement
        assert _consume(b.reader_path, mechanism) in (VERIFIED, None)  # never OTHER
        with pytest.raises(JobInputIntegrityError, match="replaced or modified"):
            b.check()


def test_a03_a_source_replaced_and_restored_never_feeds_unverified_bytes(
    tmp_path: Path, mechanism: str
) -> None:
    """The Unit 004 residual: swap the path, let the reader open, restore before the check."""
    src = _source(tmp_path)
    with bind_source(
        src, _sha(VERIFIED), _workspace(tmp_path), what="s", mechanisms=(mechanism,)
    ) as b:
        aside = tmp_path / "data" / "aside"
        os.replace(src, aside)
        _source(tmp_path, OTHER, "slide.svs")  # the swapped file at the job's path
        consumed = _consume(b.reader_path, mechanism)  # the reader opens during the swap
        os.replace(aside, src)  # restored before the first check
        assert consumed == VERIFIED  # the inode is still linked (aside): always reachable
        # Same inode back at the path. The renames changed its ctime, so the check refuses.
        with pytest.raises(JobInputIntegrityError):
            b.check()


def test_a04_symlink_substitution_is_isolated_and_refused(tmp_path: Path, mechanism: str) -> None:
    src = _source(tmp_path)
    with bind_source(
        src, _sha(VERIFIED), _workspace(tmp_path), what="s", mechanisms=(mechanism,)
    ) as b:
        other = _source(tmp_path, OTHER, "other.svs")
        link = tmp_path / "data" / "link"
        os.symlink(other, link)
        os.replace(link, src)
        assert _consume(b.reader_path, mechanism) in (VERIFIED, None)  # never OTHER
        with pytest.raises(JobInputIntegrityError):
            b.check()


def test_a04_a_symlinked_locator_is_accepted_only_for_the_bound_bytes(
    tmp_path: Path, mechanism: str
) -> None:
    real = _source(tmp_path)
    link = tmp_path / "data" / "link.svs"
    os.symlink(real, link)
    with bind_source(
        link, _sha(VERIFIED), _workspace(tmp_path), what="s", mechanisms=(mechanism,)
    ) as b:
        assert b.reader_path.read_bytes() == VERIFIED
        b.check()
    with pytest.raises(JobInputIntegrityError, match="differ from the checksum"):
        bind_source(
            link, _sha(OTHER), _workspace(tmp_path, "w2"), what="s", mechanisms=(mechanism,)
        )


def test_a05_in_place_mutation_is_isolated_or_detected(tmp_path: Path, mechanism: str) -> None:
    src = _source(tmp_path)
    with bind_source(
        src, _sha(VERIFIED), _workspace(tmp_path), what="s", mechanisms=(mechanism,)
    ) as b:
        with open(src, "r+b") as f:  # same inode, same size
            f.seek(100)
            f.write(b"\xff")
        if mechanism == CLONE:
            assert b.reader_path.read_bytes() == VERIFIED  # isolated: copy-on-write snapshot
        with pytest.raises(JobInputIntegrityError):
            b.check()  # clone: the input changed; descriptor: the consumed inode changed


def test_a05_mutation_of_the_bound_view_itself_is_detected(tmp_path: Path, mechanism: str) -> None:
    src = _source(tmp_path)
    with bind_source(
        src, _sha(VERIFIED), _workspace(tmp_path), what="s", mechanisms=(mechanism,)
    ) as b:
        target = b.reader_path.resolve() if mechanism == CLONE else src
        os.chmod(target, 0o600)
        with open(target, "r+b") as f:
            f.write(b"Z")
        with pytest.raises(JobInputIntegrityError):
            b.check()


def test_a07_concurrent_bindings_of_one_source_are_independent(
    tmp_path: Path, mechanism: str
) -> None:
    src = _source(tmp_path)
    first = bind_source(
        src, _sha(VERIFIED), _workspace(tmp_path, "a"), what="s", mechanisms=(mechanism,)
    )
    second = bind_source(
        src, _sha(VERIFIED), _workspace(tmp_path, "b"), what="s", mechanisms=(mechanism,)
    )
    try:
        if mechanism == CLONE:
            assert first.reader_path != second.reader_path  # one private snapshot each
        assert first.reader_path.read_bytes() == second.reader_path.read_bytes() == VERIFIED
        first.close()  # one worker ending never disturbs another
        second.check()
        assert second.reader_path.read_bytes() == VERIFIED
    finally:
        first.close()
        second.close()


def test_a08_a_view_left_by_a_killed_worker_is_discarded_on_recovery(
    tmp_path: Path, mechanism: str
) -> None:
    src = _source(tmp_path)
    ws = _workspace(tmp_path)
    b = bind_source(src, _sha(VERIFIED), ws, what="s", mechanisms=(mechanism,))
    # SIGKILL: no close(); the supervisor discards the view once termination is confirmed.
    # (A descriptor view dies with the process: nothing is left on disk.)
    assert discard_bound_sources(ws) is (mechanism == CLONE)
    assert not (ws / BOUND_DIRECTORY).exists()
    assert discard_bound_sources(ws) is False  # idempotent
    assert src.read_bytes() == VERIFIED
    b.close()


# --------------------------------------------------------------------------- refusals


def test_a_checksum_mismatch_is_refused_and_nothing_remains(tmp_path: Path) -> None:
    src = _source(tmp_path)
    ws = _workspace(tmp_path)
    with pytest.raises(JobInputIntegrityError, match="differ from the checksum"):
        bind_source(src, _sha(OTHER), ws, what="s")
    assert not (ws / BOUND_DIRECTORY).exists()


def test_a_missing_source_is_unavailable_not_an_integrity_failure(tmp_path: Path) -> None:
    with pytest.raises(SourceUnavailableError):
        bind_source(tmp_path / "missing.svs", _sha(VERIFIED), _workspace(tmp_path), what="s")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_a_non_regular_source_is_refused_as_unsafe_without_blocking(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe.svs"
    os.mkfifo(fifo)
    with pytest.raises(JobInputIntegrityError, match="not a regular file"):
        bind_source(fifo, _sha(VERIFIED), _workspace(tmp_path), what="s")


def test_no_available_mechanism_is_unverifiable(tmp_path: Path) -> None:
    src = _source(tmp_path)
    ws = _workspace(tmp_path)
    with pytest.raises(JobInputIntegrityError, match="unverifiable"):
        bind_source(src, _sha(VERIFIED), ws, what="s", mechanisms=())
    assert not (ws / BOUND_DIRECTORY).exists()


def test_the_platform_defaults_are_documented() -> None:
    expected = {"darwin": (CLONE, DESCRIPTOR), "linux": (DESCRIPTOR,)}
    platform = "linux" if sys.platform.startswith("linux") else sys.platform
    assert default_mechanisms() == expected.get(platform, ())


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="BLOCKED BY PLATFORM: Linux")
def test_linux_descriptor_binding_reopens_the_verified_inode(tmp_path: Path) -> None:
    """V14 (Linux certification): `/proc/self/fd/<n>` gives an independent file description."""
    src = _source(tmp_path)
    with bind_source(src, _sha(VERIFIED), _workspace(tmp_path), what="s") as b:
        assert b.mechanism == DESCRIPTOR
        assert str(b.reader_path).startswith("/proc/self/fd/")
        with open(b.reader_path, "rb") as one, open(b.reader_path, "rb") as two:
            one.seek(1000)
            assert two.read(20) == VERIFIED[:20]  # offsets are not shared


# --------------------------------------------------------------------------- C-A1 (005-A review)


def test_a05_mutation_followed_by_restoration_is_detected(tmp_path: Path, mechanism: str) -> None:
    """Write a byte, then write the original byte back: the content is restored, the change is
    not (ctime advanced on both writes), so the binding refuses."""
    src = _source(tmp_path)
    with bind_source(
        src, _sha(VERIFIED), _workspace(tmp_path), what="s", mechanisms=(mechanism,)
    ) as b:
        with open(src, "r+b") as f:
            f.seek(100)
            f.write(b"\xff")
            f.flush()
            f.seek(100)
            f.write(VERIFIED[100:101])
        assert src.read_bytes() == VERIFIED  # restored content
        with pytest.raises(JobInputIntegrityError):
            b.check()


def test_protected_policy_refuses_sources_the_worker_could_modify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from infrastructure.source_binding import PROTECTED_ENV, protection_problems

    src = _source(tmp_path)
    os.chmod(src, 0o444)
    assert any("owned by the worker" in p for p in protection_problems(src))
    with pytest.raises(JobInputIntegrityError, match="not on protected storage"):
        bind_source(src, _sha(VERIFIED), _workspace(tmp_path), what="s", require_protected=True)
    monkeypatch.setenv(PROTECTED_ENV, "required")  # the deployment setting reaches every binding
    with pytest.raises(JobInputIntegrityError, match="not on protected storage"):
        bind_source(src, _sha(VERIFIED), _workspace(tmp_path, "w2"), what="s")
    monkeypatch.setenv(PROTECTED_ENV, "yes")
    with pytest.raises(JobInputIntegrityError, match="must be 'required' or unset"):
        bind_source(src, _sha(VERIFIED), _workspace(tmp_path, "w3"), what="s")


def test_protected_policy_flags_group_writable_ancestors(tmp_path: Path) -> None:
    from infrastructure.source_binding import protection_problems

    shared = tmp_path / "shared"
    shared.mkdir()
    os.chmod(shared, 0o775)
    src = shared / "slide.svs"
    src.write_bytes(VERIFIED)
    problems = protection_problems(src, euid=os.geteuid() + 12345)  # as another account
    assert any(str(shared) in p and "writable by its group" in p for p in problems)


@pytest.mark.skipif(not Path("/etc/hosts").is_file(), reason="needs a root-owned system file")
def test_a_source_owned_by_another_account_and_not_writable_is_accepted(tmp_path: Path) -> None:
    from infrastructure.source_binding import protection_problems

    hosts = Path("/etc/hosts")
    if os.geteuid() == 0 or protection_problems(hosts):
        pytest.skip("/etc/hosts is not protected from this account here")
    data = hosts.read_bytes()
    with bind_source(
        hosts, _sha(data), _workspace(tmp_path), what="hosts", require_protected=True
    ) as b:
        assert b.reader_path.read_bytes() == data
        b.check()


def _real_read(path: Path, image_id: str) -> tuple[str, str]:
    """(backend, SHA-256 of an 8 x 8 region's pixels) through the production reader registry."""
    import numpy as np

    from bootstrap import build_image_backends
    from domain.ids import ImageId
    from domain.modality import KNOWN_MODALITIES
    from domain.reading import ReadLimits, RegionReadRequest
    from ports import ImageSource

    registry = build_image_backends()
    src = ImageSource(ImageId(image_id), path, KNOWN_MODALITIES["wsi"])
    backend = registry.resolve(src)
    with backend.open(src, scene=None, limits=ReadLimits(), integrity=None) as image:
        region = image.read_region(RegionReadRequest(0, 0, 0, 8, 8))
    pixels = np.ascontiguousarray(np.asarray(region.pixels))
    return backend.name, hashlib.sha256(pixels.tobytes()).hexdigest()


def test_real_czi_reader_consumes_the_bound_view(tmp_path: Path, mechanism: str) -> None:
    pytest.importorskip("pylibCZIrw.czi", reason="optional extra pathology-ai[czi]")
    from tests.imaging_support import solid, write_czi

    src = write_czi(tmp_path / "tiny.czi", [(0, 0, solid(16, 16, (10, 20, 30)))])
    data = src.read_bytes()
    with bind_source(
        src, _sha(data), _workspace(tmp_path), what="czi", mechanisms=(mechanism,)
    ) as b:
        assert _real_read(b.reader_path, "czi") == _real_read(src, "czi")
        b.check()


def test_real_openslide_reader_consumes_the_bound_view(tmp_path: Path, mechanism: str) -> None:
    pytest.importorskip("openslide", reason="optional extra pathology-ai[openslide]")
    from tests.imaging_support import SVS_FIXTURE_ENV

    value = os.environ.get(SVS_FIXTURE_ENV)
    if not value:
        pytest.skip(f"real fixture not configured: set {SVS_FIXTURE_ENV}")
    src = Path(value)
    data = src.read_bytes()
    with bind_source(
        src, _sha(data), _workspace(tmp_path), what="svs", mechanisms=(mechanism,)
    ) as b:
        # A descriptor view has no file extension: detection is by content (Aperio TIFF tags).
        assert _real_read(b.reader_path, "svs") == _real_read(src, "svs")
        b.check()
