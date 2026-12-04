"""SPEC-009 Unit 005-C: Linux acceptance of the WSI integrity contract (C-A1, spec 009-005 §13).

They run on the Linux target only (`/proc/self/fd` descriptor binding); elsewhere they are
BLOCKED BY HARDWARE (the Linux target host). No GPU is needed. L07 additionally needs the
operator-provisioned protected source root (`PATHOLOGY_AI_HW_PROTECTED_SOURCE_ROOT`, runbook §3):
a directory and a fixture file owned by the operator's data account, not writable by the
validation user or its group; otherwise BLOCKED BY DEPLOYMENT PREREQUISITES.

The contract being certified: the reader consumes only the verified inode (path replacement and
symlink substitution are isolated); in-place writes, including a write followed by restoration,
are detected before any commit or finalization; and in managed deployments the protected
namespace makes such writes impossible for researchers. A descriptor alone never makes bytes
immutable.
"""

from __future__ import annotations

import errno
import hashlib
import os
import sys
from pathlib import Path

import pytest

from domain.errors import JobInputIntegrityError
from infrastructure.source_binding import DESCRIPTOR, bind_source, protection_problems

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="BLOCKED BY HARDWARE: needs the Linux target host (Unit 005-C)",
)
PROTECTED_ROOT_ENV = "PATHOLOGY_AI_HW_PROTECTED_SOURCE_ROOT"
DATA = b"PAI-LINUX-SOURCE\n" + bytes(range(256)) * 256
OTHER = b"PAI-OTHER\n" + bytes(range(255, -1, -1)) * 256


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def test_l01_replacement_and_unlink_never_reach_the_reader(tmp_path: Path) -> None:
    src = tmp_path / "s.svs"
    src.write_bytes(DATA)
    b = bind_source(src, _sha(DATA), tmp_path, what="s")
    try:
        assert b.mechanism == DESCRIPTOR and str(b.reader_path).startswith("/proc/self/fd/")
        (tmp_path / "o").write_bytes(OTHER)
        os.replace(tmp_path / "o", src)  # the verified inode is now unlinked
        assert b.reader_path.read_bytes() == DATA  # still served from the held inode
        with pytest.raises(JobInputIntegrityError, match="replaced or modified"):
            b.check()
    finally:
        b.close()


def test_l02_symlink_substitution_never_reaches_the_reader(tmp_path: Path) -> None:
    src = tmp_path / "s.svs"
    src.write_bytes(DATA)
    with bind_source(src, _sha(DATA), tmp_path, what="s") as b:
        (tmp_path / "o").write_bytes(OTHER)
        os.symlink(tmp_path / "o", tmp_path / "l")
        os.replace(tmp_path / "l", src)
        assert b.reader_path.read_bytes() == DATA
        with pytest.raises(JobInputIntegrityError):
            b.check()


@pytest.mark.parametrize("restore", [False, True])
def test_l03_l04_in_place_writes_are_detected_even_when_restored(
    tmp_path: Path, restore: bool
) -> None:
    """The descriptor does not make bytes immutable: a reader may observe the write. The check
    refuses before any commit or finalization, including after a restoration."""
    src = tmp_path / "s.svs"
    src.write_bytes(DATA)
    with bind_source(src, _sha(DATA), tmp_path, what="s") as b:
        with open(src, "r+b") as f:
            f.seek(1000)
            f.write(b"\xee")
            if restore:
                f.flush()
                f.seek(1000)
                f.write(DATA[1000:1001])
        observed = b.reader_path.read_bytes()
        assert observed == (DATA if restore else DATA[:1000] + b"\xee" + DATA[1001:])
        with pytest.raises(JobInputIntegrityError, match="modified"):
            b.check()


def test_l05_real_readers_open_the_descriptor_path(tmp_path: Path) -> None:
    """CZI (synthetic file) and, if configured, the SVS fixture: identical pixels through
    `/proc/self/fd/<n>` (no file extension; detection is by content)."""
    pytest.importorskip("pylibCZIrw.czi", reason="optional extra pathology-ai[czi]")
    from tests.imaging_support import SVS_FIXTURE_ENV, solid, write_czi
    from tests.unit.test_source_binding import _real_read

    sources = [write_czi(tmp_path / "tiny.czi", [(0, 0, solid(16, 16, (10, 20, 30)))])]
    if os.environ.get(SVS_FIXTURE_ENV):
        sources.append(Path(os.environ[SVS_FIXTURE_ENV]))
    for src in sources:
        data = src.read_bytes()
        ws = tmp_path / f"ws-{src.stem}"
        ws.mkdir()
        with bind_source(src, _sha(data), ws, what=src.name) as b:
            assert b.mechanism == DESCRIPTOR
            assert _real_read(b.reader_path, src.stem) == _real_read(src, src.stem)


def test_l06_descriptor_views_have_independent_offsets(tmp_path: Path) -> None:
    src = tmp_path / "s.svs"
    src.write_bytes(DATA)
    with bind_source(src, _sha(DATA), tmp_path, what="s") as b:
        with open(b.reader_path, "rb") as one, open(b.reader_path, "rb") as two:
            one.seek(5000)
            assert two.read(16) == DATA[:16] and one.read(16) == DATA[5000:5016]


def test_l07_protected_namespace_prevents_researcher_writes(tmp_path: Path) -> None:
    root = os.environ.get(PROTECTED_ROOT_ENV)
    if not root:
        pytest.skip(f"BLOCKED BY DEPLOYMENT PREREQUISITES: set {PROTECTED_ROOT_ENV} (runbook §3)")
    files = sorted(p for p in Path(root).iterdir() if p.is_file())
    assert files, "the protected source root holds no fixture file"
    src = files[0]
    assert protection_problems(src) == [], protection_problems(src)
    for target in (src, src.parent / "new-file"):  # the filesystem itself refuses the user
        with pytest.raises(PermissionError) as err:
            with open(target, "ab"):
                pass
        assert err.value.errno in (errno.EACCES, errno.EPERM)
    data = src.read_bytes()
    with bind_source(src, _sha(data), tmp_path, what=src.name, require_protected=True) as b:
        b.check()
    mine = tmp_path / "mine.svs"
    mine.write_bytes(DATA)
    os.chmod(mine, 0o444)
    ws = tmp_path / "ws-mine"
    ws.mkdir()
    with pytest.raises(JobInputIntegrityError, match="not on protected storage"):
        bind_source(mine, _sha(DATA), ws, what="mine", require_protected=True)
