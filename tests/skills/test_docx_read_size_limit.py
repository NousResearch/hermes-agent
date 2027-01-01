"""The Word reader of the microsoft-office skill never unpacks a part without a bound.

python-docx is not in the test environment, so it is stubbed: the modes that scan the package
themselves run for real, and for the others the test pins that the document library is not reached.
The skill's own suite covers the other scripts with the real library.
"""
import copy
import json
import sys
import tracemalloc
import types
import zipfile
import zlib
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "skills/productivity/microsoft-office/scripts"
MIB = 2**20


@pytest.fixture
def read(monkeypatch, capsys):
    """Run ``docx_read.py`` in process; returns (parsed stdout, peak bytes allocated)."""
    opened = []
    monkeypatch.setitem(sys.modules, "docx", types.SimpleNamespace(Document=opened.append))
    monkeypatch.syspath_prepend(str(SCRIPTS))
    for name in ("docx_common", "docx_read"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import docx_read

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["docx_read.py", *map(str, argv)])
        tracemalloc.start()
        try:
            docx_read.main()
        finally:
            run.peak = tracemalloc.get_traced_memory()[1]
            tracemalloc.stop()
        return json.loads(capsys.readouterr().out)

    run.opened = opened
    yield run
    for name in ("docx_common", "docx_read"):
        sys.modules.pop(name, None)


def package(path, part, mib, *, declared=None, method=zipfile.ZIP_DEFLATED):
    with zipfile.ZipFile(path, "w", method) as zf:
        with zf.open(part, "w") as f:
            for _ in range(mib):
                f.write(b" " * MIB)
        if declared is not None:  # written to the directory on close
            info = zf.getinfo(part)
            info.file_size, info.CRC = declared, zlib.crc32(b" " * declared)
    return path


@pytest.mark.parametrize("mode", [["--revisions"], ["--images", "media"], ["--text"]])
@pytest.mark.parametrize("mib, extra, reason", [
    (257, {}, "limit is"),
    (64, {"declared": 10}, "more than the 10 bytes it declares"),
    (64, {"declared": 0}, "more than the 0 bytes it declares"),
    (1, {"method": zipfile.ZIP_BZIP2}, "method other than stored or deflate"),
])
def test_part_past_the_limit_is_refused_in_bounded_memory(read, tmp_path, monkeypatch, mode, mib, extra, reason):
    monkeypatch.chdir(tmp_path)
    doc = package(tmp_path / "big.docx", "word/media/a.xml", mib, **extra)
    with pytest.raises(ValueError, match=reason):
        read(doc, *mode)
    assert read.peak < 16 * MIB
    assert not read.opened and not Path("media").exists()


def test_packed_size_past_the_end_of_the_file_is_refused(read, tmp_path):
    """Reading in pieces runs out of input there, while ZipFile.read() still unpacks the whole part. The
    second entry at the same place is what makes newer zipfile versions accept the packed size."""
    doc = tmp_path / "short.docx"
    with zipfile.ZipFile(doc, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", b" " * (64 * MIB))
        info = zf.getinfo("word/document.xml")
        info.file_size, info.CRC, info.compress_size = 2 * MIB, zlib.crc32(b" " * (2 * MIB)), 64 * MIB
        twin = copy.copy(info)
        twin.filename = "word/twin.xml"
        zf.filelist.append(twin)
    with pytest.raises((ValueError, zipfile.BadZipFile)):  # BadZipFile: older versions refuse it on their own
        read(doc, "--text")
    assert read.peak < 16 * MIB


def test_large_part_under_the_limit_is_read_in_pieces(read, tmp_path):
    doc = package(tmp_path / "large.docx", "word/media/a.xml", 64)
    assert read(doc, "--revisions")["has_tracked_changes"] is False
    assert read.peak < 16 * MIB
    [image] = read(doc, "--images", tmp_path / "media")["images"]
    assert read.peak < 16 * MIB
    assert Path(image).stat().st_size == 64 * MIB


@pytest.mark.parametrize("before", range(MIB - 8, MIB + 1))
def test_marker_across_two_pieces_is_found(read, tmp_path, before):
    doc = tmp_path / "marked.docx"
    with zipfile.ZipFile(doc, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", b" " * before + b"<w:ins " + b" " * MIB)
    assert read(doc, "--revisions")["insertions"] is True
