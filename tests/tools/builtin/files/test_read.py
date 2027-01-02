"""Behavior contracts and Hypothesis properties for read_file, pagination, encoding, dedup, and guards."""

import json
import os
import re
import unicodedata
from pathlib import Path
from unittest.mock import patch

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from agent.file_safety import get_read_block_error, is_blocked_device_path
from terminal_backends.local import LocalEnvironment
from tools.builtin.files import tool as file_tools, tracking as file_tools_read_tracking
from tools.builtin.files.operations import (
    ExecuteResult, ShellFileOperations, describe_binary_file, identify_binary_bytes)
from tools.builtin.files.models import count_conflict_blocks, normalize_read_pagination
from tools.builtin.files.tool import read_file_tool, write_file_tool
from tools.builtin.files.tracking import notify_other_tool_call
from tools.skill_provenance import BACKGROUND_REVIEW, reset_current_write_origin, set_current_write_origin


def _j(raw: str) -> dict:
    return json.loads(raw)


def test_missing_folder_note_is_not_repeated_after_the_folder_appears(tmp_path, monkeypatch):
    """The short-lived miss cache rechecks only the file, so it must not replay a claim about its folder."""
    _bind_local(monkeypatch, tmp_path)
    wanted = tmp_path / "gone" / "a.py"
    assert "does not exist" in _j(read_file_tool(str(wanted), task_id="folder-note"))["error"]
    wanted.parent.mkdir()
    (wanted.parent / "ab.py").write_text("x = 1\n", encoding="utf-8")
    again = _j(read_file_tool(str(wanted), task_id="folder-note"))
    assert "does not exist" not in again["error"], again
    assert again["similar_files"] == [str(wanted.parent / "ab.py")]


@pytest.mark.parametrize("search", [False, True])
def test_compaction_restarts_only_the_target_tasks_repeat_guard(tmp_path, monkeypatch, search):
    _bind_local(monkeypatch, tmp_path)
    path = tmp_path / "moving.txt"

    def retrieve(task):
        if search:
            return _j(file_tools.search_tool("flag", path=str(path), task_id=task))
        return _j(read_file_tool(str(path), limit=1, task_id=task))

    for size in range(1, 4):
        path.write_text("flag" * size if search else "flag-new\n" + "x" * size, encoding="utf-8")
        for task in ("compact", "control"):
            assert ("flag" * size if search else "flag-new") in json.dumps(retrieve(task))
    file_tools_read_tracking.reset_file_dedup("compact")
    path.write_text("flag-new" if search else "flag-new\nxxxx", encoding="utf-8")
    fresh = retrieve("compact")
    assert "flag-new" in json.dumps(fresh) and "_warning" not in fresh
    assert "BLOCKED" in retrieve("control")["error"]


def _bind_local(monkeypatch, tmp_path):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))


@pytest.mark.parametrize("width, tail", [(58, "next"), (59, "next"), (59, "")])
def test_read_budget_distinguishes_clipping_from_paging(monkeypatch, tmp_path, width, tail):
    _bind_local(monkeypatch, tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir(exist_ok=True)
    (home / "config.yaml").write_text("file_read_max_chars: 60\n", encoding="utf-8")
    path = tmp_path / "boundary.txt"
    path.write_text("x" * width + "\n" + tail, encoding="utf-8")
    result = _j(read_file_tool(str(path), task_id=tmp_path.name))
    assert result["content"] == "1|" + "x" * 58
    assert bool(result.get("truncated_lines")) == (width > 58)
    assert result.get("next_offset") == (2 if tail else None)
    assert ("Use offset=" in result["hint"]) == bool(tail)


def test_cell_can_follow_line_pages_without_skipping_or_looping(monkeypatch, tmp_path):
    _bind_local(monkeypatch, tmp_path)
    path = tmp_path / "array.json"
    path.write_text(json.dumps(list(range(7)), indent=2), encoding="utf-8")
    assert "next_offset" not in _j(read_file_tool(str(path), limit=3))
    chunks = []
    pos = 1
    with file_tools_read_tracking.programmatic_file_read():
        while pos:
            page = _j(read_file_tool(str(path), offset=pos, limit=3))
            chunks.append(page["text"])
            pos = page.get("next_offset")
            assert not pos or pos == 1 + 3 * len(chunks) <= 9
    assert json.loads("\n".join(chunks)) == list(range(7))


def test_extracted_notebook_pages_keep_blank_rows_and_flag_clipped_lines(monkeypatch, tmp_path):
    """Paging an extracted .ipynb must rebuild it exactly: a blank last row of a page
    (or a blank-only page) was dropped while next_offset moved past it (#170199)."""
    from tools.builtin.files.extract import extract_document_bytes
    from tools.results import get_max_line_length
    _bind_local(monkeypatch, tmp_path)
    nb = tmp_path / "nb.ipynb"
    nb.write_text(json.dumps({"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": ["alpha\n", "\n", "beta\n", "gamma\n", "\n", "last"]}]}))
    expected = extract_document_bytes(nb.read_bytes(), str(nb)).splitlines()
    assert _j(read_file_tool(str(nb), offset=6, limit=1))["content"] == "6|"
    chunks, pos = [], 1
    with file_tools_read_tracking.programmatic_file_read():
        while pos:
            page = _j(read_file_tool(str(nb), offset=pos, limit=2))
            chunks.append(page["text"])
            pos = page.get("next_offset")
    assert "\n".join(chunks).split("\n") == expected

    long_nb = tmp_path / "long.ipynb"
    long_nb.write_text(json.dumps({"nbformat": 4, "cells": [
        {"cell_type": "markdown", "source": ["x" * (get_max_line_length() + 10)]}]}))
    assert _j(read_file_tool(str(long_nb)))["truncated_lines"] is True


@settings(max_examples=12)
@given(
    lines=st.lists(st.text(alphabet="abcdefghij012345 ", min_size=0, max_size=24), min_size=1, max_size=25),
    page_size=st.integers(min_value=1, max_value=8),
    trailing_nl=st.booleans(),
    native=st.booleans(),
)
def test_pagination_reconstructs_file_across_transports(tmp_path_factory, lines, page_size, trailing_nl, native):
    body = "\n".join(lines) + ("\n" if trailing_nl else "")
    expected_lines = body.splitlines()
    assume(bool(expected_lines))
    root = tmp_path_factory.mktemp("pg")
    target = root / "sample.txt"
    target.write_text(body, encoding="utf-8")

    ops = ShellFileOperations(LocalEnvironment(cwd=str(root)), cwd=str(root))
    with patch.object(ops.shell, "native_read_enabled", return_value=native):
        reconstructed: list[str] = []
        offset = 1
        while True:
            r = ops.read_file(str(target), offset=offset, limit=page_size)
            assert r.error is None
            assert r.total_lines == len(expected_lines)
            page_lines = [ln.split("|", 1)[1] for ln in r.content.split("\n")] if r.content else []
            reconstructed.extend(page_lines)
            if not r.truncated:
                break
            offset += page_size
            assert offset <= len(expected_lines) + 1
    assert reconstructed == expected_lines


def test_native_deep_page_skips_whole_chunks_and_matches_shell(tmp_path):
    """A page deep in a big file must not walk every earlier line one ``find`` at a
    time, and skipping whole chunks must keep the page, counts and snapshot equal to
    the ``sed | cut`` transport around chunk edges and lines spanning chunks."""
    from tools.builtin.files import operations as ops_mod

    finds = [0]
    full_counts = []

    class _Counted(bytes):
        def count(self, sub, *args):
            if not args:
                full_counts.append(len(self))
            return super().count(sub, *args)

        def find(self, *a):
            finds[0] += 1
            return super().find(*a)

    class _Fh:
        def __init__(self, fh):
            self._fh = fh

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._fh.close()

        def read(self, n=-1):
            return _Counted(self._fh.read(n))

        def seek(self, *a):
            return self._fh.seek(*a)

    def counting_open(path, mode="r", *a, **kw):
        return _Fh(open(path, mode, *a, **kw))

    mib = 1 << 20
    short = tmp_path / "short.txt"  # 3 MiB of 2-byte lines: 1.5M lines, newline on each chunk edge
    short.write_bytes(b"x\n" * (3 * mib // 2) + b"tail")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    with patch.object(ops.shell, "native_read_enabled", return_value=True), \
            patch.object(ops_mod, "open", counting_open, create=True):
        deep = ops.read_file(str(short), offset=mib + 7, limit=10)
        full_counts.clear()
        sparse = tmp_path / "sparse.txt"
        sparse.write_bytes((b"a" * 8191 + b"\n") * 256 + b"answer")
        assert ops.read_file(str(sparse), offset=257, limit=1).content.startswith("257|answer")
        assert mib not in full_counts
    assert deep.total_lines == 3 * mib // 2 + 1 and deep.content.startswith(f"{mib + 7}|x")
    assert finds[0] < mib // 4, finds[0]  # per-line walk would be ~1M finds

    spanning = tmp_path / "spanning.txt"  # one line crosses two chunk edges; no trailing newline
    spanning.write_bytes(b"a\n" * (mib // 2 - 1) + b"Z" * (2 * mib) + b"\nend\nlast")
    edge = mib // 2
    for path in (short, spanning):
        for offset in (edge - 1, edge, edge + 1, edge + 2, mib - 1, mib, mib + 1, 3 * mib // 2, 3 * mib // 2 + 1, 10**7):
            got = {}
            for native in (True, False):
                with patch.object(ops.shell, "native_read_enabled", return_value=native):
                    r = ops.read_file(str(path), offset=offset, limit=3)
                got[native] = (r.content, r.total_lines, r.truncated, r.error, r.hint)
            assert got[True] == got[False], (path.name, offset)


@pytest.mark.platforms("posix")
def test_tail_of_a_log_that_grows_after_every_scan_still_answers(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    log = tmp_path / "live.log"
    log.write_text("".join(f"row-{i}\n" for i in range(1, 21)), encoding="utf-8")
    scan = ShellFileOperations._read_file_native

    def scan_then_grow(self, *args, **kwargs):
        result = scan(self, *args, **kwargs)
        with log.open("a", encoding="utf-8") as fh:
            fh.write("later\n")
        return result

    monkeypatch.setattr(ShellFileOperations, "_read_file_native", scan_then_grow)
    got = _j(read_file_tool(str(log), offset=-3, task_id="tgrow"))
    assert got.get("content") == "18|row-18\n19|row-19\n20|row-20", got
    assert got["total_lines"] == 20 and not got.get("truncated")


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("replacement", [b"aaaa\nxx\ny\n", b"aaaaa\nx\n\n\n", b"replacement\nlog\nregrew\n"])
def test_tail_relocates_after_rewrite(tmp_path, monkeypatch, replacement):
    from tools.builtin.files import models

    _bind_local(monkeypatch, tmp_path)
    log = tmp_path / "rewrite.log"
    log.write_bytes(b"aaaaa\nx\ny\n")
    locate = models.tail_start_byte

    def rewrite(*args):
        start = locate(*args)
        log.write_bytes(replacement)
        return start

    monkeypatch.setattr(models, "tail_start_byte", rewrite)
    result = _j(read_file_tool(str(log), offset=-2, task_id="rewrite"))
    lines = replacement.decode().splitlines()
    assert result["content"] == f"{len(lines)-1}|{lines[-2]}\n{len(lines)}|{lines[-1]}"


@pytest.mark.platforms("posix")
def test_small_tail_accepts_append_after_sampling(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    log = tmp_path / "tiny.log"
    log.write_bytes(b"a\nb\nc\n")
    original = ShellFileOperations._page_stat

    def append_after_sample(*args):
        with log.open("ab") as stream:
            stream.write(b"d\n")
        return original(*args)

    monkeypatch.setattr(ShellFileOperations, "_page_stat", staticmethod(append_after_sample))
    result = _j(read_file_tool(str(log), offset=-2, task_id="short-log"))
    assert result.get("content") == "3|c\n4|d"


@pytest.mark.platforms("posix")
def test_tail_dedup_after_append(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    log = tmp_path / "append.log"
    log.write_bytes(b"a\nb\nc\n")
    read_file_tool(str(log), offset=2, limit=3, task_id="append")
    metadata = file_tools._file_metadata

    def grow(path):
        version = metadata(path)
        monkeypatch.setattr(file_tools, "_file_metadata", metadata)
        with log.open("ab") as stream:
            stream.write(b"d\n")
        return version

    monkeypatch.setattr(file_tools, "_file_metadata", grow)
    result = _j(read_file_tool(str(log), offset=-3, limit=3, task_id="append"))
    assert result["content"] == "2|b\n3|c\n4|d"


@pytest.mark.platforms("posix")
def test_native_tail_matches_counted_read(tmp_path, monkeypatch):
    """The one-snapshot tail returns what counting and then reading that offset returns."""
    mib = 1 << 20
    bodies = [b"", b"\n", b"a", b"a\n", b"\n\n\n", b"a\r\nb\r\nc", b"\xef\xbb\xbfa\nb\n",
              b"x" * (mib - 1) + b"\nend\n", b"x" * mib + b"\nend", b"a\n" + b"y" * (2 * mib + 5) + b"\nz\n",
              "\u20ac\n".encode() * 300_000]
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))
    for n, body in enumerate(bodies):
        path = tmp_path / f"t{n}.log"
        path.write_bytes(body)
        total = ops.read_file(str(path), 1, 1).total_lines
        for lines in (1, 2, 3, 2000, 262_144, 10**9):
            limit = min(lines, 2000)
            start = max(1, total - lines + 1)
            counted = ops.read_file(str(path), start, limit)
            offset, page = ops.read_tail(str(path), lines, limit)
            assert (offset, page.to_dict(), page._snapshot) == (start, counted.to_dict(), counted._snapshot), (n, lines)


@pytest.mark.parametrize("native", [True, False], ids=["native", "shell"])
def test_mostly_ascii_columnar_data_is_refused_and_text_with_that_suffix_still_reads(tmp_path, monkeypatch, native):
    """A plain-encoded string column has no NUL in its first KB, so only the format's magic keeps read_file from
    paging raw column bytes as text. A text file with the same suffix (a git-lfs pointer) must keep reading."""
    _bind_local(monkeypatch, tmp_path)
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "1" if native else "0")
    rows = b"".join(f"user_{i:05d},a@example.com;".encode() for i in range(200))
    for name, magic in (("u.parquet", b"PAR1"), ("nul.parquet", b"PAR1\x15\0\x15\0"), ("u.parq", b"PAR1"), ("u.orc", b"ORC"), ("u.feather", b"FEA1")):
        (tmp_path / name).write_bytes(magic + rows + magic)
        refused = _j(read_file_tool(str(tmp_path / name), task_id=f"bin-{name}"))
        assert not refused["content"] and "Binary file" in refused["error"], refused
    for name in ("lfs.parquet", "lfs.avif", "lfs.whl", "synth.orc"):
        (tmp_path / name).write_text("version https://git-lfs.github.com/spec/v1\nsize 12\n", encoding="utf-8")
        assert _j(read_file_tool(str(tmp_path / name), task_id=f"text-{name}"))["content"].startswith("1|version")


@settings(max_examples=20)
@given(
    prefix_len=st.integers(min_value=995, max_value=1002),
    glyph=st.sampled_from(["漢", "Ж", "🚀", "é"]),
)
def test_utf8_boundary_cut_never_classified_as_binary(tmp_path_factory, prefix_len, glyph):
    root = tmp_path_factory.mktemp("u8")
    target = root / "utf8.txt"
    content = ("a" * prefix_len) + (glyph * 20) + "\n"
    target.write_text(content, encoding="utf-8")

    ops = ShellFileOperations(LocalEnvironment(cwd=str(root)), cwd=str(root))
    r = ops.read_file(str(target))
    assert r.error is None and glyph in r.content
    raw = ops.read_file_raw(str(target))
    assert raw.error is None and raw.content == content


@pytest.mark.parametrize("native", [True, False], ids=["native", "shell"])
def test_utf16_and_binary_disclosure_and_raw_read_cap(tmp_path, monkeypatch, native):
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "1" if native else "0")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))

    # UTF-16 LE BOM, BE BOM, BOMless LE, CRLF normalized, mixed CJK.
    for name, raw_bytes, expected in (
        ("le.txt", "Hello\r\n世界\n".encode("utf-16-le"), "1|Hello\n2|世界"),
        ("le_bom.txt", b"\xff\xfe" + "Line1\r\nLine2\n".encode("utf-16-le"), "1|Line1\n2|Line2"),
        ("be_bom.txt", b"\xfe\xff" + "Line1\nLine2\n".encode("utf-16-be"), "1|Line1\n2|Line2"),
    ):
        p = tmp_path / name
        p.write_bytes(raw_bytes)
        r = ops.read_file(str(p))
        assert r.error is None, (name, r.error)
        assert r.content == expected, (name, r.content)
        assert r.total_lines == 2 and not r.truncated, (name, r.total_lines)  # final newline is no phantom row

    # A selected blank last row keeps its gutter, like the UTF-8 read paths (#170199).
    blank_tail = tmp_path / "blank_tail.txt"
    blank_tail.write_bytes("a\nb\n\n".encode("utf-16"))
    page = ops.read_file(str(blank_tail), offset=2, limit=2)
    assert (page.content, page.total_lines) == ("2|b\n3|", 3)

    # Binary magic detection & lying extension disclosure.
    assert "PNG" in identify_binary_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    assert "ELF" in identify_binary_bytes(b"\x7fELF" + b"\x00" * 16)
    assert identify_binary_bytes(b"\x00\x00\x00\x18ftypisom") != "unknown binary"
    assert identify_binary_bytes(b"\x00\x00\x00\x18notf") == "unknown binary"
    assert identify_binary_bytes(b"") == "unknown binary"
    assert describe_binary_file(None, 512) and describe_binary_file(b"\x89PNG\r\n\x1a\n", 5 * 1024 * 1024)

    lying = tmp_path / "photo.txt"
    lying.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    r_bin = ops.read_file(str(lying))
    assert r_bin.error and "PNG" in r_bin.error

    extless = tmp_path / "blob"
    extless.write_bytes(b"\x7fELF" + b"\x00" * 64)
    assert ops.read_file(str(extless)).error

    # Raw read cap enforced on both native and shell transports.
    import tools.builtin.files.operations as fo_mod
    big = tmp_path / "big.log"
    big.write_text("a" * 4096, encoding="utf-8")
    small = tmp_path / "small.log"
    small.write_text("ok\n", encoding="utf-8")
    monkeypatch.setattr(fo_mod, "_RAW_READ_MAX_BYTES", 64)
    r_cap = ops.read_file_raw(str(big))
    assert r_cap.error and "too large" in r_cap.error and not r_cap.content
    # A size probe that went stale (the file grew after it) must not let the transfer past the cap:
    # the native read stops one byte past it and the shell read runs behind `head -c`.
    with patch.object(ops, "_probe_regular_file", lambda path: (1, "ok")):
        r_stale = ops.read_file_raw(str(big))
    assert r_stale.error and "too large" in r_stale.error and not r_stale.content
    r_ok = ops.read_file_raw(str(small))
    assert r_ok.error is None and r_ok.content == "ok\n"


@pytest.mark.parametrize("native", [True, False], ids=["native", "shell"])
def test_utf16_empty_and_past_eof_read_like_utf8(tmp_path, monkeypatch, native):
    """A BOM-only UTF-16 file reads as empty (no U+FFFD line), and a past-EOF offset
    names the recovery offset, like the UTF-8 path."""
    _bind_local(monkeypatch, tmp_path)
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "1" if native else "0")
    for name, data in (("le.txt", b"\xff\xfe"), ("be.txt", b"\xfe\xff")):
        (tmp_path / name).write_bytes(data)
        r = _j(read_file_tool(str(tmp_path / name), task_id=f"empty-{name}"))
        assert (r["content"], r["total_lines"], r.get("error")) == ("", 0, None), r
        assert "empty" in r["hint"]
    two = tmp_path / "two.txt"
    two.write_bytes("a\nb\n".encode("utf-16"))
    r = _j(read_file_tool(str(two), offset=9, task_id="eof"))
    assert (r["content"], r["total_lines"]) == ("", 2)
    assert "Retry with offset <= 2" in r["hint"] and "Transcoded from" in r["hint"]


def test_shell_monster_line_clamp_utf8_safe_and_past_eof_note(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))

    # Monster line is clamped with truncation suffix and zero U+FFFD mojibake; raw read is unclamped.
    monster = tmp_path / "monster.txt"
    monster.write_text(("漢" * 5000) + "\nnormal-line\n", encoding="utf-8")
    r_m = ops.read_file(str(monster), offset=1, limit=1)
    assert r_m.error is None and "\ufffd" not in r_m.content and "truncated" in r_m.content.lower()
    r_next = ops.read_file(str(monster), offset=2, limit=1)
    assert r_next.error is None and "normal-line" in r_next.content
    r_raw = ops.read_file_raw(str(monster))
    assert r_raw.error is None and len(r_raw.content) > 5000

    # Past-EOF offset names recovery; empty file says so; offset at last line reads cleanly.
    short = tmp_path / "short.txt"
    short.write_text("a\nb\n", encoding="utf-8")
    r_eof = ops.read_file(str(short), offset=99, limit=10)
    assert r_eof.error is None and r_eof.total_lines == 2
    r_last = ops.read_file(str(short), offset=2, limit=10)
    assert r_last.error is None and "2|b" in r_last.content
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    r_empty = ops.read_file(str(empty))
    assert r_empty.error is None and r_empty.total_lines == 0

    # normalize_read_pagination clamps invalid inputs; conflict block counter counts only balanced blocks.
    assert normalize_read_pagination(0, -5) == (1, 1)
    assert count_conflict_blocks("1|<<<<<<< HEAD\n2|a\n3|=======\n4|b\n5|>>>>>>> main\n") == 1
    assert count_conflict_blocks("1|<<<<<<< HEAD\n2|a\n") == 0


def test_a_change_within_one_step_of_the_file_clock_is_served(tmp_path, monkeypatch):
    """Two writes of the same size can leave every timestamp as it was."""
    live = tmp_path / "colors.txt"
    live.write_text("cyan\n", encoding="utf-8")
    frozen = file_tools_read_tracking._file_metadata(str(live))
    real_read = ShellFileOperations.read_file

    def read(self, *args, **kwargs):
        result = real_read(self, *args, **kwargs)
        result._snapshot = (*frozen, result._snapshot[-1])
        return result

    # However slow the machine is, the file counts as just written.
    monkeypatch.setattr(file_tools_read_tracking, "_FILE_CLOCK_STEP_NS", 10**18)
    monkeypatch.setattr(ShellFileOperations, "read_file", read)
    monkeypatch.setattr(file_tools_read_tracking.os, "stat", lambda path, _stat=os.stat, _first=os.stat(live), **kw:
                        _first if str(path) == str(live) else _stat(path, **kw))
    monkeypatch.setattr(file_tools_read_tracking.os, "fstat", lambda fd, _fstat=os.fstat, _first=os.stat(live):
                        _first if _fstat(fd).st_ino == _first.st_ino else _fstat(fd))
    for color in ("cyan", "gold", "pink"):
        live.write_text(f"{color}\n", encoding="utf-8")
        assert f"1|{color}" in _j(read_file_tool(str(live), task_id="tick")).get("content", "")
    assert _j(read_file_tool(str(live), task_id="tick"))["status"] == "unchanged"


def test_read_views_tail_directory_unicode_retry_and_dedup_loop(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    log = tmp_path / "app.log"
    log.write_text("".join(f"row-{i}\n" for i in range(1, 21)), encoding="utf-8")

    # Negative offset reads the last N lines with real line numbers.
    tail = _j(read_file_tool(str(log), offset=-3, limit=10, task_id="tv"))
    assert not tail.get("error")
    assert "18|row-18" in tail["content"] and "20|row-20" in tail["content"]

    # Directory path returns listing instead of error.
    listing = _j(read_file_tool(str(tmp_path), task_id="tv"))
    assert not listing.get("error") and "app.log" in json.dumps(listing)

    # Unicode NFC/NBSP filename repair & AGENT.md -> AGENTS.md suggestion.
    nbsp_file = tmp_path / "caf\u00e9\u00a0notes.txt"
    nbsp_file.write_text("espresso\n", encoding="utf-8")
    repaired = _j(read_file_tool(str(tmp_path / (unicodedata.normalize("NFD", "caf\u00e9") + " notes.txt")), task_id="tu"))
    assert not repaired.get("error") and "espresso" in repaired["content"]

    (tmp_path / "AGENTS.md").write_text("# rules\n", encoding="utf-8")
    miss_agent = _j(read_file_tool(str(tmp_path / "AGENT.md"), task_id="tu"))
    assert miss_agent.get("error") and any("AGENTS.md" in s for s in miss_agent.get("similar_files", []))

    # Dedup stub -> 3rd read blocked -> other tool / file change / reset_file_dedup clears block.
    target = tmp_path / "dedup.txt"
    target.write_text("v1\n", encoding="utf-8")
    r1 = _j(read_file_tool(str(target), task_id="td"))
    assert "1|v1" in r1["content"]
    r2 = _j(read_file_tool(str(target), task_id="td"))
    assert "1|v1" not in r2.get("content", "") and not r2.get("error")
    r3 = _j(read_file_tool(str(target), task_id="td"))
    assert r3.get("error") or "BLOCKED" in json.dumps(r3)

    # Background review fork sharing parent task_id gets real content, never stub.
    tok = set_current_write_origin(BACKGROUND_REVIEW)
    try:
        r_fork = _j(read_file_tool(str(target), task_id="td"))
        assert "1|v1" in r_fork.get("content", "")
    finally:
        reset_current_write_origin(tok)

    # Intervening tool call or file modification or compaction reset restores full read.
    notify_other_tool_call("td")
    target.write_text("v2\n", encoding="utf-8")
    r4 = _j(read_file_tool(str(target), task_id="td"))
    assert "1|v2" in r4["content"]
    file_tools_read_tracking.reset_file_dedup("td")
    r5 = _j(read_file_tool(str(target), task_id="td"))
    assert "1|v2" in r5["content"]

    # Reads the dedup stub never answers (the review fork) still loop-guard: the 3rd identical read
    # warns with content, the 4th is BLOCKED without it.
    tok = set_current_write_origin(BACKGROUND_REVIEW)
    try:
        loop = [_j(read_file_tool(str(target), task_id="tloop")) for _ in range(4)]
    finally:
        reset_current_write_origin(tok)
    assert all("1|v2" in r["content"] for r in loop[:3]) and "_warning" in loop[2]
    assert "BLOCKED" in (loop[3].get("error") or "") and "content" not in loop[3]

    # A region whose content changes between reads (an external writer, same size) is not a loop:
    # every read serves the new content with no "unchanged" warning and no block.
    live = tmp_path / "colors.txt"
    changing = []
    for color in ("cyan", "gold", "pink", "mint"):
        live.write_text(f"{color}\nblue\n", encoding="utf-8")
        changing.append(_j(read_file_tool(str(live), task_id="tchange")))
    assert [f"1|{c}" in r.get("content", "") for c, r in zip(("cyan", "gold", "pink", "mint"), changing)] == [True] * 4
    assert not any("_warning" in r or r.get("error") for r in changing)

    # Negative cache: a repeated miss is served from the cache without touching the backend, per task;
    # out-of-band creation then defeats the cache immediately.
    ghost = tmp_path / "ghost.txt"
    backend_reads: list[str] = []
    real_read = ShellFileOperations.read_file

    def counting_read(self, path, *args, **kwargs):
        backend_reads.append(path)
        return real_read(self, path, *args, **kwargs)

    monkeypatch.setattr(ShellFileOperations, "read_file", counting_read)
    first_miss = _j(read_file_tool(str(ghost), task_id="tneg"))
    assert "File not found" in (first_miss.get("error") or "") and len(backend_reads) == 1
    assert _j(read_file_tool(str(ghost), task_id="tneg")) == first_miss and len(backend_reads) == 1
    assert "File not found" in (_j(read_file_tool(str(ghost), task_id="tneg-other")).get("error") or "")
    assert len(backend_reads) == 2  # another task's miss is its own
    ghost.write_text("appeared\n", encoding="utf-8")
    r_found = _j(read_file_tool(str(ghost), task_id="tneg"))
    assert not r_found.get("error") and "appeared" in r_found["content"]

    # Char-budget truncation (multi-line & single-line clamping) via config.yaml.
    home = tmp_path / ".hermes"
    home.mkdir(exist_ok=True)
    (home / "config.yaml").write_text(json.dumps({"file_read_max_chars": 60}), encoding="utf-8")
    big_txt = tmp_path / "budget.txt"
    big_txt.write_text("".join(f"line-{i:03d} payload\n" for i in range(1, 20)), encoding="utf-8")
    r_bud = _j(read_file_tool(str(big_txt), task_id="tbud"))
    assert r_bud.get("truncated") is True and r_bud.get("truncated_by") == "bytes" and r_bud.get("next_offset", 0) > 1

    one_long = tmp_path / "onelong.txt"
    one_long.write_text("Z" * 120 + "\n", encoding="utf-8")
    r_long = _j(read_file_tool(str(one_long), task_id="tbud"))
    assert r_long.get("truncated") is True and r_long.get("truncated_lines") is True

    # Consecutive identical search loop blocks on 4th repeat; paginating offset does not block.
    from tools.builtin.files.tool import search_tool
    for i in range(1, 4):
        sr = _j(search_tool(pattern="v2", path=str(tmp_path), task_id="tsloop"))
        assert not sr.get("error"), f"call {i} unexpectedly blocked: {sr}"
    sr4 = _j(search_tool(pattern="v2", path=str(tmp_path), task_id="tsloop"))
    assert sr4.get("error") or "BLOCKED" in json.dumps(sr4)
    sr_page = _j(search_tool(pattern="v2", path=str(tmp_path), offset=1, task_id="tsloop"))
    assert not sr_page.get("error")


def test_secret_file_read_redaction_and_source_policy(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir(exist_ok=True)

    # Quoted YAML under HERMES_HOME masks secrets while keeping non-secret code examples;
    # outside HERMES_HOME preserves plain examples.
    secret_cfg = home / "config.yaml"
    synth = "3JcQ1UqZ8mNp4Rt6vWx2Yb9Ad0Ef7Gh5Ij2kS"
    secret_cfg.write_text(
        f'password: "shortsecret"\nADS_API_TOKEN: {synth}\napi_key: "os.getenv(\'OPENAI_API_KEY\')"\n',
        encoding="utf-8",
    )
    r_home = _j(read_file_tool(str(secret_cfg), task_id="tsec"))
    assert not r_home.get("error")
    assert synth not in r_home["content"]
    assert 'password: "shortsecret"' not in r_home["content"]
    assert 'api_key: "os.getenv(\'OPENAI_API_KEY\')"' in r_home["content"]

    plain_cfg = tmp_path / "config.yaml"
    plain_cfg.write_text('password: "shortsecret"\n', encoding="utf-8")
    r_plain = _j(read_file_tool(str(plain_cfg), task_id="tsec"))
    assert 'password: "shortsecret"' in r_plain["content"]

    # Credential stores (.netrc, .pgpass, .aws/credentials) mask stored passwords.
    secret = "hunter2weak"
    for rel, body in (
        (".netrc", f"machine api.example.com login bob password {secret}\n"),
        (".pgpass", f"db.example.com:5432:app:bob:{secret}\n"),
        (".aws/credentials", f"[default]\naws_secret_access_key = {secret}\n"),
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")
        r_cred = _j(read_file_tool(str(p), task_id="tcred"))
        assert not r_cred.get("error") and secret not in r_cred["content"]


@pytest.mark.platforms("linux")
def test_linux_device_and_proc_read_guards(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    for blocked in ("/dev/zero", "/dev/urandom", "/proc/self/environ", "/proc/self/cmdline",
                    "/proc/self/maps", "/proc/self/fd/0", "/proc/1/task/1/environ"):
        assert is_blocked_device_path(blocked) or get_read_block_error(blocked)
    assert not is_blocked_device_path("/proc/cpuinfo")
    assert not is_blocked_device_path("/dev/null")

    link = tmp_path / "link_zero"
    link.symlink_to("/dev/zero")
    assert _j(read_file_tool(str(link), task_id="tdev")).get("error")

    # Every symlink hop is checked, not only the final target: /dev/stdin -> /proc/self/fd/0 is blocked
    # mid-chain while its realpath (a pty, pipe or /dev/null) is not. Relative to the task cwd, not
    # the process cwd.
    (tmp_path / "stdin-link").symlink_to("/dev/../dev/stdin")
    elsewhere = tmp_path / "process-cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    hop = _j(read_file_tool("stdin-link", task_id="tdev-hop"))
    assert "device file" in (hop.get("error") or ""), hop


@pytest.mark.platforms("posix")
def test_read_file_on_fifo_errors_without_blocking(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    res = _j(read_file_tool(str(fifo), task_id="tfifo"))
    assert res.get("success") is False and "block" in res.get("note", "").lower()


# --- A probe answer the backend lost is not an answer of zero ---------------------------------

_READ_PROBE_MARK = "__HERMES_RF_"


class _LossyShell:
    """Backend whose replies are scripted per probe: the six-segment compound reply, then the
    one-question-per-call probes. ``None`` in ``compound`` drops the whole reply."""

    cwd = "/work"

    def __init__(self, compound, size="", page="", lines="", tail="1", cut_nl="1"):
        self.compound, self.size, self.page, self.lines, self.tail = compound, size, page, lines, tail
        self.cut_nl = cut_nl
        self.commands = []

    def execute(self, command, **_kwargs):
        self.commands.append(command)
        if _READ_PROBE_MARK in command:
            if self.compound is None:
                return {"output": "", "returncode": 1}
            separator = re.search(_READ_PROBE_MARK + r"[0-9a-f]+__", command).group() + "\n"
            return {"output": separator.join(self.compound), "returncode": 0}
        if "head -c 1000" in command:
            return {"output": "YWxwaGE=\n" if "base64" in command else "alpha\n", "returncode": 0}
        if "printf x | cut -b1-1" in command:
            return {"output": self.cut_nl + "\n", "returncode": 0}
        page_reply = _page_command_reply(command, self.page)
        if page_reply is not None:
            return page_reply
        if command.startswith("tail -c 1"):
            return {"output": self.tail + "\n", "returncode": 0}
        if command.startswith("wc -l"):
            return {"output": self.lines, "returncode": 0}
        return {"output": self.size, "returncode": 0}


def _page_command_reply(command, page, returncode=0):
    """Unfenced ``sed -n`` reply, or a fenced one when the sequential page is read through ``_fenced_read``."""
    if "sed -n" not in command:
        return None
    if "__HERMES_RB_" in command:
        mark = re.search(r"__HERMES_RB_[0-9a-f]+__", command).group()
        return {"output": f"{mark}\n{page}{mark}\n{returncode}\n", "returncode": 0}
    return {"output": page, "returncode": returncode}


_SAMPLE = "YWxwaGE=\n"


def _lossy_read(shell, **page):
    return ShellFileOperations(shell, cwd="/work").read_file("/work/notes.txt", **page)


@pytest.mark.parametrize("compound", [
    ["", _SAMPLE, "alpha\nbeta\n", "2\n", "1\n", "0 0\n"],
    ["11\n", _SAMPLE, "alpha\nbeta\n", "", "1\n", "0 0\n"],
    ["fork: Resource temporarily unavailable\n", _SAMPLE, "", "", "1\n", "0 0\n"],
    ["11\n", _SAMPLE, "", "2\n", "1\n", "0 0\n"],
    ["11\n", _SAMPLE, "alpha\n", "2\n", "1\n", "0 0\n"],
    ["11\n", _SAMPLE, "alpha\nbe", "2\n", "1\n", "0 0\n"],
    ["11\n", _SAMPLE, "alpha\nbeta\n", "2\n", "", "0 0\n"],
], ids=["size", "line-count", "size-page-and-count", "page", "second-line", "torn-second-line", "last-byte"])
def test_a_probe_answer_lost_once_is_asked_again(compound):
    shell = _LossyShell(compound, size="11\n", page="alpha\nbeta\n", lines="2\n")
    result = _lossy_read(shell)
    assert result.error is None and result.content == "1|alpha\n2|beta"
    assert (result.file_size, result.total_lines) == (11, 2)


def test_a_size_lost_twice_still_returns_the_content_without_a_made_up_size():
    shell = _LossyShell(["", _SAMPLE, "alpha\n", "1\n", "1\n", "0 0\n"], page="alpha\n", lines="1\n")
    result = _lossy_read(shell)
    assert result.error is None and result.content == "1|alpha"
    assert result.file_size is None and "file_size" not in result.to_dict()


@pytest.mark.parametrize("answers", [
    {"size": "", "page": "", "lines": ""},
    {"size": "", "page": "", "lines": "0\n"},
    {"size": "11\n", "page": "", "lines": "2\n"},
    {"size": "11\n", "page": "alpha\nbeta\n", "lines": ""},
    {"size": "11\n", "page": "alpha\n", "lines": "2\n"},
    {"size": "10\n", "page": "alpha\n", "lines": "1\n", "tail": "0"},
    {"size": "10\n", "page": "alpha\n", "lines": "1\n", "tail": ""},
], ids=["everything", "size-and-page", "page", "line-count", "second-line", "unterminated-second-line",
        "second-line-and-last-byte"])
def test_an_incomplete_reply_is_an_error_and_never_an_empty_file(answers):
    result = _lossy_read(_LossyShell(None, **answers))
    assert result.error and "does not mean the file is empty" in result.error
    assert result.hint is None and result.content == "" and not result.not_found


@pytest.mark.parametrize("size, lines, torn, whole, expected", [
    ("10\n", "1\n", "alpha\nbe", "alpha\nbeta\n", "1|alpha\n2|beta"),
    ("5\n", "0\n", "alp", "alpha\n", "1|alpha"),
], ids=["second-line", "only-line"])
def test_a_torn_unterminated_last_line_is_read_again_and_never_returned(size, lines, torn, whole, expected):
    compound = [size, _SAMPLE, torn, lines, "0\n", "0 0\n"]
    result = _lossy_read(_LossyShell(compound, size=size, page=whole, lines=lines, tail="0"))
    assert result.error is None and result.content == expected
    result = _lossy_read(_LossyShell(compound, size=size, page=torn, lines=lines, tail="0"))
    assert result.error and "does not mean the file is empty" in result.error and result.content == ""


def test_the_error_text_of_a_failed_second_read_is_never_file_content():
    shell = _LossyShell(None, size="6\n", lines="1\n")
    execute, pages = shell.execute, iter([{"output": "", "returncode": 0},
                                          {"output": "cut: read error\n", "returncode": 1}])
    def failed_page(command, **kwargs):
        if "sed -n" not in command:
            return execute(command, **kwargs)
        reply = next(pages)
        return _page_command_reply(command, reply["output"], reply["returncode"])

    shell.execute = failed_page
    result = _lossy_read(shell)
    assert result.error and "cut: read error" in result.error and result.content == ""


def test_an_empty_file_with_a_lost_size_is_uncertain_and_never_gains_a_line():
    result = _lossy_read(_LossyShell(["", "", "", "0\n", "0\n", "0 0\n"], page="", lines="0\n", tail="0"), offset=2)
    assert result.error and "does not mean the file is empty" in result.error
    assert result.hint is None


@pytest.mark.parametrize("page, size, lines, tail, expected", [
    ("\n\n", "2\n", "2\n", "1", "1|\n2|"),
    ("alpha\n", "5\n", "0\n", "0", "1|alpha"),
    ("alpha\nbeta\n", "10\n", "1\n", "0", "1|alpha\n2|beta"),
], ids=["blank-lines", "one-unterminated-line", "unterminated-last-line"])
def test_a_complete_page_takes_one_round_trip(page, size, lines, tail, expected):
    shell = _LossyShell([size, _SAMPLE, page, lines, tail + "\n", "0 0\n"])
    result = _lossy_read(shell)
    assert result.error is None and result.content == expected and len(shell.commands) == 1


def test_a_page_that_stops_at_the_limit_is_complete():
    shell = _LossyShell(["11\n", _SAMPLE, "alpha\n", "2\n", "1\n", "0 0\n"])
    result = _lossy_read(shell, limit=1)
    assert result.error is None and result.truncated and "offset=2" in result.hint and len(shell.commands) == 1


def test_a_file_that_grows_between_the_page_and_the_count_is_read_again():
    shell = _LossyShell(["4\n", _SAMPLE, "one\n", "2\n", "1\n", "0 0\n"], size="8\n", lines="2\n")
    execute, pages = shell.execute, iter(["one\n", "one\ntwo\n"])

    def growing(command, **kwargs):
        if "sed -n" in command:
            shell.page = next(pages)
        return execute(command, **kwargs)

    shell.execute = growing
    result = _lossy_read(shell)
    assert result.error is None and result.content == "1|one\n2|two"


@pytest.mark.parametrize("compound", [["0\n", "", "", "0\n", "0\n", "0 0\n"], None], ids=["compound", "sequential"])
def test_an_empty_file_is_still_reported_as_empty(compound):
    result = _lossy_read(_LossyShell(compound, size="0\n", page="", lines="0\n", tail="0"))
    assert result.error is None and result.content == "" and "File is empty" in result.hint


def test_an_offset_past_one_unterminated_line_is_past_the_end_not_a_lost_page():
    shell = _LossyShell(None, size="5\n", page="", lines="0\n", tail="0")
    result = _lossy_read(shell, offset=9)
    assert result.error is None and "beyond the end" in result.hint and "1 lines" in result.hint


def test_a_binary_file_with_a_lost_size_does_not_claim_zero_bytes():
    assert "size unknown" in describe_binary_file(b"\x89PNG\r\n\x1a\n", None)


# --- Review 2026-12-29: BSD cut, UTF-16 with a lost size, ssh noise in front of the page ---

_SSH_NOISE = "mux_client_request_session: session request failed: Session open refused by peer\n"


@pytest.mark.parametrize("compound, page, size, lines, kwargs, expected, total", [
    (["3\n", _SAMPLE, "a\nb", "1\n", "0\n", "0 0 0\n"], "a\nb", "3\n", "1\n", {}, "1|a\n2|b", 2),
    (["4\n", _SAMPLE, "solo", "0\n", "0\n", "0 0 0\n"], "solo", "4\n", "0\n", {}, "1|solo", 1),
    (["13\n", _SAMPLE, "three", "2\n", "0\n", "0 0 0\n"], "three", "13\n", "2\n",
     {"offset": 3}, "3|three", 3),
], ids=["a-b", "solo", "offset-3"])
def test_a_bsd_cut_page_without_a_final_newline_is_complete(
        compound, page, size, lines, kwargs, expected, total):
    """BSD ``cut`` does not newline-terminate an unterminated last line; that page is complete."""
    result = _lossy_read(_LossyShell(compound, size=size, page=page, lines=lines, tail="0", cut_nl="0"), **kwargs)
    assert result.error is None and result.content == expected and result.total_lines == total
    sequential = _lossy_read(_LossyShell(None, size=size, page=page, lines=lines, tail="0", cut_nl="0"), **kwargs)
    assert sequential.error is None and sequential.content == expected


@pytest.mark.parametrize("page, size, lines, expected", [
    ("a\nb", "3\n", "1\n", "1|a\n2|b"),
    ("solo", "4\n", "0\n", "1|solo"),
    ("\n", "1\n", "1\n", "1|"),
    ("last", "4\n", "0\n", "1|last"),
], ids=["no_trailing_newline", "single_no_newline", "only_newline", "eof_midline"])
def test_bsd_cut_parity_pages_match_the_gnu_read(page, size, lines, expected):
    """The macOS cases in test_file_ops_single_roundtrip.py and the native/shell parity
    read of an unterminated last line, fed a BSD-style ``cut`` reply."""
    tail = "1" if page.endswith("\n") else "0"
    status = "0 0 1\n" if tail == "1" else "0 0 0\n"
    result = _lossy_read(_LossyShell([size, _SAMPLE, page, lines, tail + "\n", status],
                                     size=size, page=page, lines=lines, tail=tail, cut_nl="0" if tail == "0" else "1"))
    assert result.error is None and result.content == expected


def test_utf16_with_a_size_lost_twice_is_still_transcoded(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")
    path = tmp_path / "notes.txt"
    path.write_bytes("Hello\n世界\n".encode("utf-16-le"))
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    real = ops._exec

    def lost_size(command, *args, **kwargs):
        if _READ_PROBE_MARK in command or "wc -c" in command:
            return ExecuteResult(stdout="not-a-size\n", exit_code=0)
        return real(command, *args, **kwargs)

    with patch.object(ops, "_exec", side_effect=lost_size):
        result = ops.read_file(str(path))
    assert result.error is None and result.content == "1|Hello\n2|世界"


def test_ssh_noise_in_front_of_the_reply_and_the_page_is_not_file_content(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")
    path = tmp_path / "notes.txt"
    path.write_bytes(b"alpha\nbeta\n")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    real = ops.shell.env.execute

    def noisy(command, cwd="", **kwargs):
        result = real(command, cwd=cwd, **kwargs)
        output = result.get("output", "")
        if _READ_PROBE_MARK in command or "sed -n" in command:
            output = _SSH_NOISE + output
        return {**result, "output": output}

    ops.shell.env.execute = noisy
    try:
        result = ops.read_file(str(path))
    finally:
        ops.shell.env.execute = real
    assert result.error is None
    assert result.content == "1|alpha\n2|beta" and result.total_lines == 2
    assert "mux_client_request_session" not in result.content


def test_raw_read_with_an_unusable_size_reports_unknown_not_zero_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")
    blob = tmp_path / "blob.bin"
    blob.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    image = tmp_path / "pic.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    with patch.object(ops, "_probe_regular_file", lambda path: (0, "bad_size")):
        raw_bin = ops.read_file_raw(str(blob))
        raw_img = ops.read_file_raw(str(image))
    assert raw_bin.file_size is None and "0 bytes" not in (raw_bin.error or "")
    assert "size unknown" in (raw_bin.error or "")
    assert raw_img.file_size is None


def test_an_empty_file_whose_page_is_only_fence_noise_is_still_empty():
    noise = "\x1b]0;title\x07__HERMES_FENCE_abc123__\x07"
    result = _lossy_read(_LossyShell(["0\n", "", noise, "0\n", "0\n", "0 0\n"],
                                     size="0\n", page=noise, lines="0\n", tail="0"))
    assert result.error is None and result.content == "" and "File is empty" in (result.hint or "")


@pytest.mark.platforms("posix")
def test_a_remote_folder_reads_exactly_like_a_local_one(tmp_path, monkeypatch):
    """Docker, SSH and device backends answer read_file on a folder with the host's own listing, through
    the real shell and this OS's own ``stat``. What is neither file nor folder is still refused unopened."""
    _bind_local(monkeypatch, tmp_path)
    folder = tmp_path / "work dir"
    (folder / "zeta sub").mkdir(parents=True)
    for name in ("alpha.txt", "-rf", ".hidden", "sp ace", "new\nline", "it's", "*", "$HOME"):
        (folder / name).write_text("hello\n", encoding="utf-8")
    (folder / "link").symlink_to("zeta sub")
    (folder / "dangling").symlink_to("../no/such")
    os.mkfifo(folder / "pipe")
    (tmp_path / "empty").mkdir()
    (tmp_path / "bundle.docx").mkdir()
    (tmp_path / "Tool.app").mkdir()
    denied = tmp_path / ".hermes" / "mcp-tokens"
    denied.mkdir(parents=True)
    folders = [folder, tmp_path / "empty", tmp_path / "bundle.docx", tmp_path / "Tool.app", denied]

    local = [_j(read_file_tool(str(p), task_id="tremotedir")) for p in folders]
    monkeypatch.setattr("tools.builtin.files.tool._file_ops_uses_host_paths", lambda _ops: False)
    monkeypatch.setattr(ShellFileOperations, "_native_read_enabled", lambda _self: False)
    remote = [_j(read_file_tool(str(p), task_id="tremotedir")) for p in folders]

    assert remote == local
    assert local[0]["total_entries"] == 12 and "Access denied" in local[-1]["error"]
    for special in ("pipe", "dangling"):
        assert "not a regular file" in _j(read_file_tool(str(folder / special), task_id="tremotedir"))["error"]
