"""Behavior contracts and Hypothesis properties for patch_replace, V4A patches, and fuzzy matching."""

import json
import os
import subprocess
from unittest.mock import Mock, patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from terminal_backends.device import DeviceEnvironment
from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ShellFileOperations
from tools.builtin.files.tool import patch_tool, read_file_tool
from tools.builtin.files.fuzzy import fuzzy_find_and_replace
from tools.builtin.files.v4a import (
    PATCH_SHAPE_ERROR,
    PatchShape,
    apply_v4a_operations,
    parse_v4a_patch,
    patch_shape,
)
from tui_gateway.ws import _sanitize_ws_text


def _j(raw: str) -> dict:
    return json.loads(raw)


def _bind_local(monkeypatch, tmp_path):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))


def _make_v4a_update(path: str, old_lines: list[str], new_lines: list[str]) -> str:
    body = ["*** Begin Patch", f"*** Update File: {path}", "@@"]
    body.extend(f"-{ln}" for ln in old_lines)
    body.extend(f"+{ln}" for ln in new_lines)
    body.append("*** End Patch")
    return "\n".join(body) + "\n"


def _anchored_line(alphabet: str, anchors: str) -> st.SearchStrategy[str]:
    """A line holding at least one ``anchors`` character, anywhere in it."""
    return st.builds(lambda head, anchor, tail: head + anchor + tail,
                     st.text(alphabet=alphabet, max_size=9), st.sampled_from(anchors), st.text(alphabet=alphabet, max_size=9))


# Only hunks the matcher can place: the matcher (correctly) refuses a whitespace-only or ambiguous old
# block. Every removed line carries a letter from g-l, which no prefix, suffix or added line contains,
# so the old block is never blank and occurs exactly once (any other occurrence would have to put
# those letters at shifted offsets inside the block itself). Digits still overlap across regions.
V4A_PREFIX = st.lists(st.text(alphabet="abcdef012345 ", min_size=1, max_size=20), min_size=1, max_size=4)
V4A_OLD_MID = st.lists(_anchored_line("ghijkl6789 ", "ghijkl"), min_size=1, max_size=3)
V4A_NEW_MID = st.lists(st.text(alphabet="mnopqr0123 ", min_size=1, max_size=20), min_size=1, max_size=3)
V4A_SUFFIX = st.lists(st.text(alphabet="stuvwx4567 ", min_size=1, max_size=20), min_size=1, max_size=4)


@settings(max_examples=8)
@given(prefix=V4A_PREFIX, old_mid=V4A_OLD_MID, new_mid=V4A_NEW_MID, suffix=V4A_SUFFIX)
# Bear's filtered-out counterexamples, made placeable: digit overlap with both neighbours, a removed
# line that is mostly whitespace, and a whitespace-only added line.
@example(prefix=["a"], old_mid=["6g"], new_mid=["m"], suffix=["66"])
@example(prefix=["a 6"], old_mid=["6 h"], new_mid=["m"], suffix=["s"])
@example(prefix=["a"], old_mid=[" i "], new_mid=[" "], suffix=["s"])
def test_v4a_generate_parse_apply_roundtrip(tmp_path_factory, prefix, old_mid, new_mid, suffix):
    root = tmp_path_factory.mktemp("v4a")
    target = root / "doc.txt"
    original = "\n".join(prefix + old_mid + suffix) + "\n"
    expected = "\n".join(prefix + new_mid + suffix) + "\n"
    assert original.count("\n".join(old_mid)) == 1  # the generator's own premise
    target.write_text(original, encoding="utf-8")

    patch_text = _make_v4a_update(str(target), old_mid, new_mid)
    ops_list, err = parse_v4a_patch(patch_text)
    assert err is None and len(ops_list) == 1

    fops = ShellFileOperations(LocalEnvironment(cwd=str(root)), cwd=str(root))
    res = apply_v4a_operations(ops_list, fops)
    assert res.success is True, res.error
    assert target.read_text(encoding="utf-8") == expected


@settings(max_examples=25)
@given(
    drive=st.sampled_from(["C:", "D:"]),
    folder=st.sampled_from(["reports", "temp", "notes", "backups", "files"]),
    leaf=st.sampled_from(["report.txt", "tab.csv", "new.log"]),
)
def test_crlf_backslash_new_string_never_unescapes(drive, folder, leaf):
    """Replays b0f46378c97: CRLF match must not unescape \\r/\\t/\\n in new_string."""
    replacement = f"{drive}\\{folder}\\{leaf}"
    new_content, count, _strategy, err = fuzzy_find_and_replace(
        "path = OLD_PATH\r\nend = 1\r\n",
        "path = OLD_PATH\nend = 1",
        f"path = {replacement}\nend = 1",
    )
    assert err is None and count == 1
    # The untouched terminator belongs to the file, not the replacement.
    assert new_content == f"path = {replacement}\nend = 1\r\n"


def test_crlf_backslash_end_to_end_preserves_bytes(tmp_path):
    target = tmp_path / "paths.txt"
    target.write_bytes(b"path = OLD_PATH\r\nend = 1\r\n")
    replacement = r"C:\reports\tab.csv"
    fops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    res = fops.patch_replace(str(target), "path = OLD_PATH", f"path = {replacement}")
    assert res.success is True
    assert target.read_bytes() == f"path = {replacement}\r\nend = 1\r\n".encode()


# An edit writes the whole file back, so the ending of a line it did not touch is the
# file's own data: a CRLF inside a fixture, a lone CR in a captured progress bar, the
# LF lines of a file that mixes both. (Cases from #125519 by @jonpol01.)
_UNTOUCHED_ENDINGS = {
    "lf_file_one_crlf_line": b"HEADER\nfixture = 'a\r\nb'\nkeep\nx = 1\n",
    "lf_file_crlf_past_the_sample": b"HEADER\n# " + b"y" * 5000 + b"\nfixture = 'a\r\nb'\nx = 1\n",
    "lf_file_lone_cr": b"HEADER\nbar 10%\rbar 100%\nx = 1\n",
    "crlf_file_lf_line": b"HEADER\r\nkeep\nalso\r\nx = 1\r\n",
    "crlf_file_lone_cr": b"HEADER\r\nbar 10%\rbar 100%\r\nx = 1\r\n",
    "bom_lf_file_crlf_suffix": b"\xef\xbb\xbfHEADER\nx = 1\nunchanged\r\n",
    "bom_crlf_file_lf_suffix": b"\xef\xbb\xbfHEADER\r\nx = 1\r\nunchanged\n",
}


def _edit(mode, target, old, new):
    fops = ShellFileOperations(LocalEnvironment(cwd=str(target.parent)), cwd=str(target.parent))
    if mode.startswith("replace"):
        res = fops.patch_replace(str(target), old, new, replace_all=mode == "replace_all")
    else:
        ops_list, err = parse_v4a_patch(_make_v4a_update(str(target), old.split("\n"), new.split("\n")))
        assert err is None
        res = apply_v4a_operations(ops_list, fops)
    assert res.success is True, res.error


@pytest.mark.parametrize("mode", ["replace", "replace_all", "v4a"])
@pytest.mark.parametrize("case", sorted(_UNTOUCHED_ENDINGS))
def test_one_line_edit_changes_only_that_lines_ending(tmp_path, mode, case):
    original = _UNTOUCHED_ENDINGS[case]
    target = tmp_path / "f.txt"
    target.write_bytes(original)
    _edit(mode, target, "x = 1", "x = 2")
    assert target.read_bytes() == original.replace(b"x = 1", b"x = 2")


@pytest.mark.parametrize("mode", ["replace", "v4a"])
def test_new_lines_take_the_ending_of_the_lines_they_replace(tmp_path, mode):
    target = tmp_path / "f.txt"
    target.write_bytes(b"keep\nx = 1\r\ny = 2\r\nlast")
    _edit(mode, target, "x = 1\ny = 2", "x = 9\nnew\ny = 8")
    assert target.read_bytes() == b"keep\nx = 9\r\nnew\r\ny = 8\r\nlast"


@pytest.mark.parametrize("mode", ["replace", "replace_all", "v4a"])
def test_patch_beginning_on_lf_borrows_the_preceding_cr(tmp_path, mode):
    target = tmp_path / "f.txt"
    copies = 2 if mode == "replace_all" else 1
    target.write_bytes(b"a\r\nb\r\nc\r\n" * copies)
    replacement = "\r\nx\r\nb" if mode == "replace_all" else "\nx\nb"
    _edit(mode, target, "\nb", replacement)
    assert target.read_bytes() == b"a\r\nx\r\nb\r\nc\r\n" * copies


@pytest.mark.parametrize("mode", ["replace", "replace_all", "v4a"])
@pytest.mark.parametrize("replacement", ["x", ""])
def test_removing_leading_newline_consumes_both_crlf_bytes(tmp_path, mode, replacement):
    target = tmp_path / "f.txt"
    copies = 2 if mode == "replace_all" else 1
    target.write_bytes(b"a\r\nb\r\nc\r\n" * copies)
    _edit(mode, target, "\nb", replacement)
    assert target.read_bytes() == (b"a" + replacement.encode() + b"\r\nc\r\n") * copies


@pytest.mark.parametrize(("replacement", "expected"), [
    ("XYZ", b"aXYZXYZXYZ\r\nc\r\n"),
    ("\nx\r", b"a\r\nx\r\nx\r\nx\r\nc\r\n"),
    ("\nx\r\r", b"a\r\nx\r\r\nx\r\r\nx\r\r\nc\r\n"),
])
def test_adjacent_replacements_share_a_crlf_without_eating_inserted_text(tmp_path, replacement, expected):
    target = tmp_path / "f.txt"
    target.write_bytes(b"a\r\nb\r\nb\r\nb\r\nc\r\n")
    _edit("replace_all", target, "\nb\r", replacement)
    assert target.read_bytes() == expected


@pytest.mark.parametrize("mode", ["replace", "v4a"])
@pytest.mark.parametrize("endings", [("\n", "\r\n", "\n"), ("\r\n", "\n", "\r\n")])
def test_text_added_after_context_keeps_the_contexts_own_ending(tmp_path, mode, endings):
    """The match stops before its last line's ending: that line keeps it, and the
    added line takes it (#170634 review: the context line was rewritten)."""
    head, ctx, tail = endings
    target = tmp_path / "f.txt"
    target.write_bytes(f"header{head}B{ctx}C{tail}".encode())
    _edit(mode, target, "header\nB", "header\nB\nnew")
    assert target.read_bytes() == f"header{head}B{ctx}new{ctx}C{tail}".encode()


@pytest.mark.parametrize(("original", "hunk", "expected"), [
    (b"A\nX\r\nX\nB\n", " A\n-X\n X\n B", b"A\nX\nB\n"),
    (b"A\nX\r\nX\nB\n", " A\n X\n-X\n B", b"A\nX\r\nB\n"),
    (b"A\n\r\n\nB\n", " A\n-\n \n B", b"A\n\nB\n"),
    # Tolerant match: context keeps its own whitespace, the +/- lines stay as written.
    (b"A  \nX\r\nX\nB\n", " A\n-X\n X\n B", b"A  \nX\nB\n"),
    (b"if x:\t\n    y = 1\n    z = 2\n", " if x:\n-    y = 1\n-    z = 2\n+    y = 1\n+z = 2",
     b"if x:\t\n    y = 1\nz = 2\n"),
    # Deleting the last matched row takes its own ending; kept rows keep theirs.
    (b"A\nX\r\nX\nB\n", " A\n X\n-X", b"A\nX\r\nB\n"),
    (b"A  \nX\nB\n", " A\n-X", b"A  \nB\n"),
    (b"A\r\nX\r\n\r\nB\r\n", " A\n-X\n ", b"A\r\n\r\nB\r\n"),
    (b"A  \nX", " A\n-X", b"A  "),
    (b"prefixX\r\nB\n", "-X", b"prefix\r\nB\n"),
    (b"prefixA\nX\r\nB\n", " A\n-X", b"prefixA\nB\n"),
    (b"prefixA\r\nX\nB\n", "-A\n-X", b"prefix\r\nB\n"),
    (b"A\n    X\nB\n", "-X", b"A\nB\n"),
])
def test_v4a_context_line_keeps_its_bytes_beside_an_identical_removed_line(
        tmp_path, original, hunk, expected):
    target = tmp_path / "f.txt"
    target.write_bytes(original)
    ops, err = parse_v4a_patch(f"*** Begin Patch\n*** Update File: {target}\n@@\n{hunk}\n*** End Patch\n")
    assert err is None
    fops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    assert apply_v4a_operations(ops, fops).success
    assert target.read_bytes() == expected


_DISTANT_V4A = """*** Begin Patch
*** Update File: {path}
@@
-MARK
+UPDATED
+insert
 one
@@
 padding
-MARK
+UPDATED
+insert
*** End Patch
"""


@pytest.mark.parametrize("mode", ["replace_all", "v4a"])
def test_edits_far_apart_leave_the_lines_between_untouched(tmp_path, mode):
    """Two edits with a long, line-shifting gap between them: the CRLF line next to the
    first edit keeps its ending (Greptile on #170634: whole-file pairing past its size
    limit lined the shifted lines up by position)."""
    original = b"MARK\none\nspecial\r\n" + b"padding\n" * 20_001 + b"MARK\n"
    target = tmp_path / "f.txt"
    target.write_bytes(original)
    fops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    if mode == "replace_all":
        res = fops.patch_replace(str(target), "MARK", "UPDATED\ninsert", replace_all=True)
    else:
        ops_list, err = parse_v4a_patch(_DISTANT_V4A.format(path=target))
        assert err is None
        res = apply_v4a_operations(ops_list, fops)
    assert res.success is True, res.error
    assert target.read_bytes() == original.replace(b"MARK\n", b"UPDATED\ninsert\n")


@pytest.mark.parametrize("native", ["1", "0"], ids=["native", "shell"])
@pytest.mark.parametrize("enc", ["utf-16-le", "utf-16-be"])
@pytest.mark.parametrize("nl", ["\r\n", "\n"], ids=["crlf", "lf"])
def test_edits_keep_a_bom_marked_utf16_file_utf16(tmp_path, monkeypatch, native, enc, nl):
    """A byte-order mark names the encoding, so patch, V4A and write_file all write the file back in it."""
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", native)
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    p = tmp_path / "script.ps1"
    # The U+FEFF after the mark is data; "č" + LF in UTF-16BE is 01 0D 00 0A, which has no CR.
    p.write_bytes(f"\ufeff\ufeffWrite-Host 'héllo'{nl}Write-Host 'č'{nl}".encode(enc))
    r = ops.patch_replace(str(p), "Write-Host 'héllo'", "Echo 'hi'")
    assert r.success, r.error
    assert p.read_bytes() == f"\ufeff\ufeffEcho 'hi'{nl}Write-Host 'č'{nl}".encode(enc)
    r = ops.patch_v4a(_make_v4a_update(str(p), ["Write-Host 'č'"], ["Echo 'č'"]))
    assert r.success, r.error
    assert p.read_bytes() == f"\ufeff\ufeffEcho 'hi'{nl}Echo 'č'{nl}".encode(enc)
    w = ops.write_file(str(p), "one\ntwo č\n")
    assert w.error is None and w.verified
    assert p.read_bytes() == f"\ufeffone{nl}two č{nl}".encode(enc)


@pytest.mark.parametrize("native", ["1", "0"], ids=["native", "shell"])
@pytest.mark.parametrize("enc, old, new", [("cp1252", "Größe", "Länge"), ("gbk", "大小", "长度"), ("cp1251", "Размер", "Длина")])
def test_an_edit_never_damages_a_file_in_an_older_encoding(tmp_path, monkeypatch, native, enc, old, new):
    """The first undecodable byte sits past read_file's binary sample, so the file reads as text with U+FFFD."""
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", native)
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    p = tmp_path / "old.c"
    original = ("// line\n" * 200 + f"// {old}\nint a = 1;\n").encode(enc)
    p.write_bytes(original)
    shown = ops.read_file(str(p), limit=500)
    assert not shown.is_binary and "\ufffd" in shown.content
    text = "\n".join(line.split("|", 1)[1] for line in shown.content.splitlines()) + "\n"
    for error in (ops.patch_replace(str(p), "int a = 1;", f"int a = 1; // {new}").error,
                  ops.patch_v4a(_make_v4a_update(str(p), ["int a = 1;"], [f"int a = 1; // {new}"])).error,
                  ops.write_file(str(p), text.replace("a = 1", "a = 2")).error):
        assert error and "not valid UTF-8" in error
        assert p.read_bytes() == original
    # ASCII edits keep every old byte, and a rewrite without U+FFFD is a deliberate conversion.
    assert ops.patch_replace(str(p), "int a = 1;", "int a = 2;").success
    assert p.read_bytes() == original.replace(b"a = 1", b"a = 2")
    assert ops.write_file(str(p), f"// {new}\n").error is None
    assert p.read_text(encoding="utf-8") == f"// {new}\n"


@pytest.mark.parametrize("enc, text", [("shift_jis", "見積表"), ("big5", "系統功能"), ("gbk", "使用淺色")])
def test_an_edit_cannot_cut_a_character_whose_second_byte_is_a_backslash(tmp_path, enc, text):
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    p = tmp_path / "old.txt"
    original = f"{text}\nC:\\tmp\n".encode(enc)
    assert original.count(b"\\") == 2
    for new in ("/", ""):
        p.write_bytes(original)
        assert "not valid UTF-8" in ops.patch_replace(str(p), "\\", new, replace_all=True).error
        assert p.read_bytes() == original
    assert ops.patch_replace(str(p), "C:\\tmp", "D:/tmp").success
    assert p.read_bytes() == f"{text}\nD:/tmp\n".encode(enc)


def test_gbk_text_that_is_mostly_valid_utf8_by_accident_is_not_taken_for_utf8(tmp_path):
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    p = tmp_path / "old.txt"
    original = ("系统状态=OK\n" * 200 + "大小\nx\n").encode("gbk")
    p.write_bytes(original)
    assert "not valid UTF-8" in ops.patch_replace(str(p), "x", "x长").error
    assert p.read_bytes() == original


@pytest.mark.parametrize("enc, before, old, new", [
    ("cp1252", "é price=€USD", "USD", "EUR"), ("cp1252", "“Draft”", "Draft", "Final"),
    ("gbk", "大小Beta", "Beta", "Release"), ("shift_jis", "試験Beta", "Beta", "Release")])
def test_words_next_to_an_undecodable_character_stay_editable(tmp_path, enc, before, old, new):
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    p = tmp_path / "old.txt"
    p.write_bytes(before.encode(enc))
    assert ops.patch_replace(str(p), old, new).success
    assert p.read_bytes() == before.replace(old, new).encode(enc)


def test_harmless_writes_near_undecodable_bytes_still_work(tmp_path):
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    p = tmp_path / "notes.txt"
    p.write_bytes("é\nprice=5; é\n".encode() + b"caf\xe9, x\nend\n")
    assert ops.patch_replace(str(p), "price=5; é", "é price=6;").success
    assert ops.patch_replace(str(p), ", x\nend", ", y\n").success
    assert p.read_bytes() == "é\né price=6;\n".encode() + b"caf\xe9, y\n\n"
    # Not the reader's U+FFFD: a new file, and a file that really has the character.
    for text in ("\ufffd\n", "\ufffd \ufffd\n"):
        assert ops.write_file(str(tmp_path / "new.txt"), text).error is None
    # Both in one file: the U+FFFD in the content may be the reader's, so it is not written.
    p.write_bytes("\ufffd\n".encode() + b"caf\xe9\n")
    assert "not valid UTF-8" in ops.write_file(str(p), "caf\ufffd\n").error
    p.write_bytes(b"caf\xe9\n")
    with patch.object(ops, "_read_exact_bytes", return_value=(None, None)):
        assert "could not be read back" in ops.write_file(str(p), "caf\ufffd!\n").error
    assert p.read_bytes() == b"caf\xe9\n"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("enc", ["utf-16-le", "utf-16-be"])
def test_utf16_file_on_a_desktop_device_is_never_damaged(tmp_path, monkeypatch, enc):
    """``device.exec`` stdin is a JSON string and the socket replaces lone surrogates, so UTF-16 bytes
    cannot cross it: write_file converts to readable UTF-8 and patch leaves the file alone."""
    def request(method, params, **_kw):
        assert method == "device.exec"
        sent = json.loads(_sanitize_ws_text(json.dumps(params, ensure_ascii=False)))
        ran = subprocess.run(["bash", "-c", sent["command"]], input=(sent.get("stdin") or "").encode("utf-8"),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60, check=False)
        return {"output": ran.stdout.decode("utf-8", "replace"), "exit_code": ran.returncode}

    route = Mock(descriptor={"os": "linux", "cwd": str(tmp_path), "temp_dir": str(tmp_path)}, request=request)
    route.grants.standing.return_value = "grant"
    ops = ShellFileOperations(DeviceEnvironment(route, cwd="", timeout=60))
    p = tmp_path / "script.ps1"
    original = "\ufeffold é\r\n".encode(enc)
    p.write_bytes(original)
    assert ops.patch_replace(str(p), "old", "new").error
    assert p.read_bytes() == original
    assert "re-encode it as UTF-8" in ops.read_file(str(p)).hint
    w = ops.write_file(str(p), "new é\n")
    assert w.error is None and w.verified
    assert p.read_bytes().decode("utf-8").split() == ["new", "é"]


@pytest.mark.parametrize("native", ["1", "0"], ids=["native", "shell"])
def test_utf16_is_kept_only_when_the_mark_is_certain(tmp_path, monkeypatch, native):
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", native)
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    p = tmp_path / "guess.txt"
    # Markless UTF-16 is only a guess, and FF FE 00 00 is a UTF-32 mark: both are written as UTF-8.
    for raw in ("plain text\n".encode("utf-16-le"), "\ufeffplain text\n".encode("utf-32-le")):
        p.write_bytes(raw)
        assert ops.write_file(str(p), "new\n").error is None
        assert p.read_bytes() == b"new\n"
    # Marked, but the exact bytes cannot be read back: refused, never converted.
    original = "\ufeffkeep\r\n".encode("utf-16-le")
    p.write_bytes(original)
    with patch.object(ops, "_read_exact_bytes", return_value=(None, None)):
        w = ops.write_file(str(p), "new\n")
    assert w.error and "UTF-16" in w.error
    assert p.read_bytes() == original


@pytest.mark.platforms("posix")
def test_v4a_overlay_key_respects_symlink_dotdot_resolution(tmp_path):
    """Replays 5b435020bd9: sub/link/../f.txt resolves through symlink, not lexical collapse."""
    real_dir = tmp_path / "real" / "deep"
    real_dir.mkdir(parents=True)
    real_parent_file = tmp_path / "real" / "f.txt"
    real_parent_file.write_text("real-parent\n", encoding="utf-8")

    sub = tmp_path / "sub"
    sub.mkdir()
    sub_file = sub / "f.txt"
    sub_file.write_text("top-level\n", encoding="utf-8")
    (sub / "link").symlink_to(real_dir)

    alias = str(sub / "link" / ".." / "f.txt")
    patch_text = (
        "*** Begin Patch\n"
        f"*** Update File: {sub_file}\n@@\n-top-level\n+top-updated\n"
        f"*** Update File: {alias}\n@@\n-real-parent\n+real-updated\n"
        "*** End Patch\n"
    )
    ops_list, err = parse_v4a_patch(patch_text)
    assert err is None
    fops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    res = apply_v4a_operations(ops_list, fops)
    assert res.success is True, res.error
    assert sub_file.read_text() == "top-updated\n"
    assert real_parent_file.read_text() == "real-updated\n"


def test_v4a_atomicity_delete_add_move_bom_and_lsp_propagation(tmp_path):
    fops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("one\n", encoding="utf-8")
    b.write_text("two\n", encoding="utf-8")

    # Invalid second hunk aborts entire patch; first file stays untouched.
    bad_multi = (
        "*** Begin Patch\n"
        f"*** Update File: {a}\n@@\n-one\n+ONE\n"
        f"*** Update File: {b}\n@@\n-NO_SUCH_LINE\n+TWO\n"
        "*** End Patch\n"
    )
    ops_list, err = parse_v4a_patch(bad_multi)
    assert err is None
    r_bad = apply_v4a_operations(ops_list, fops)
    assert r_bad.success is False
    assert a.read_text() == "one\n" and b.read_text() == "two\n"

    # Update with no hunks is rejected by parser.
    _, no_hunk_err = parse_v4a_patch(f"*** Begin Patch\n*** Update File: {a}\n*** End Patch\n")
    assert no_hunk_err is not None

    # Delete then re-Add same path succeeds; delete diff embeds removed lines.
    recreate = (
        "*** Begin Patch\n"
        f"*** Delete File: {a}\n"
        f"*** Add File: {a}\n+fresh\n"
        "*** End Patch\n"
    )
    ops_list, err = parse_v4a_patch(recreate)
    assert err is None
    r_rec = apply_v4a_operations(ops_list, fops)
    assert r_rec.success is True and a.read_text() == "fresh"
    assert "-one" in r_rec.diff and "/dev/null" in r_rec.diff, r_rec.diff

    # Move then update destination succeeds; moving onto existing file fails atomically.
    moved = tmp_path / "moved.txt"
    mv_upd = (
        "*** Begin Patch\n"
        f"*** Move File: {a} -> {moved}\n"
        f"*** Update File: {moved}\n@@\n-fresh\n+moved-2\n"
        "*** End Patch\n"
    )
    ops_list, err = parse_v4a_patch(mv_upd)
    assert err is None
    r_mv = apply_v4a_operations(ops_list, fops)
    assert r_mv.success is True and not a.exists() and moved.read_text() == "moved-2"

    collide = f"*** Begin Patch\n*** Move File: {moved} -> {b}\n*** End Patch\n"
    ops_list, _ = parse_v4a_patch(collide)
    assert apply_v4a_operations(ops_list, fops).success is False
    assert moved.read_text() == "moved-2" and b.read_text() == "two\n"

    # BOM preservation: BOM file keeps BOM; plain file stays BOM-free.
    bom_file = tmp_path / "bom.txt"
    bom_file.write_bytes(b"\xef\xbb\xbfhello\nworld\n")
    ops_list, _ = parse_v4a_patch(_make_v4a_update(str(bom_file), ["hello"], ["HELLO"]))
    assert apply_v4a_operations(ops_list, fops).success is True
    assert bom_file.read_bytes().startswith(b"\xef\xbb\xbfHELLO\n")

    plain = tmp_path / "plain.txt"
    plain.write_bytes(b"hello\nworld\n")
    ops_list, _ = parse_v4a_patch(_make_v4a_update(str(plain), ["hello"], ["HELLO"]))
    assert apply_v4a_operations(ops_list, fops).success is True
    assert not plain.read_bytes().startswith(b"\xef\xbb\xbf")

    # Untouched ANSI escape and non-UTF-8 bytes survive patch.
    raw_file = tmp_path / "raw.txt"
    raw_file.write_bytes(b"\x1b[32mkeep\x1b[0m\n\xff\xfe_raw\ntarget\n")
    res_raw = fops.patch_replace(str(raw_file), "target", "TARGET")
    assert res_raw.success is True
    assert raw_file.read_bytes() == b"\x1b[32mkeep\x1b[0m\n\xff\xfe_raw\nTARGET\n"

    # LSP diagnostics combine across multi-file V4A patch.
    c = tmp_path / "c.py"
    d = tmp_path / "d.py"
    c.write_text("x = 1\n")
    d.write_text("y = 2\n")
    multi_py = (
        "*** Begin Patch\n"
        f"*** Update File: {c}\n@@\n-x = 1\n+x = 10\n"
        f"*** Update File: {d}\n@@\n-y = 2\n+y = 20\n"
        "*** End Patch\n"
    )
    ops_list, _ = parse_v4a_patch(multi_py)
    with patch.object(fops.linter, "lsp_diagnostics", side_effect=["diag-c", "diag-d"]):
        r_lsp = apply_v4a_operations(ops_list, fops)
    assert r_lsp.success is True
    assert r_lsp.lsp_diagnostics and "diag-c" in r_lsp.lsp_diagnostics and "diag-d" in r_lsp.lsp_diagnostics


@pytest.mark.platforms("posix")
def test_v4a_dangling_symlink_destination_is_occupied(tmp_path):
    """`[ -e ]` follows the link, so a dangling one read as an absent path: without the `[ -L ]` check
    Add would create the link's target and Move would replace the link. The entry is there."""
    fops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    link = tmp_path / "link.txt"
    link.symlink_to(tmp_path / "gone.txt")
    src = tmp_path / "src.txt"
    src.write_bytes(b"SOURCE\n")
    for body in (f"*** Add File: {link}\n+X\n", f"*** Move File: {src} -> {link}\n"):
        ops_list, err = parse_v4a_patch(f"*** Begin Patch\n{body}*** End Patch\n")
        assert err is None
        assert apply_v4a_operations(ops_list, fops).success is False, body
        assert link.is_symlink() and os.readlink(link) == str(tmp_path / "gone.txt")
        assert not (tmp_path / "gone.txt").exists() and src.read_bytes() == b"SOURCE\n"


def test_already_applied_idempotency_and_similarity_boundary_notes(tmp_path):
    fops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    f = tmp_path / "idem.py"
    f.write_text("alpha = ONE\nbeta = TWO\ngamma = THREE\n", encoding="utf-8")

    # Identical old==new present is success noop; absent errors.
    r_same = fops.patch_replace(str(f), "alpha = ONE", "alpha = ONE")
    assert r_same.success is True
    assert fops.patch_replace(str(f), "absent", "absent").success is False

    # Replaying an already-landed replace or V4A patch is a no-op success: old and new text are disjoint,
    # so the replay cannot be a second real apply, and the bytes are unchanged by it.
    assert fops.patch_replace(str(f), "alpha = ONE", "alpha = HUNDRED").success is True
    landed = f.read_bytes()
    replay = fops.patch_replace(str(f), "alpha = ONE", "alpha = HUNDRED")
    assert replay.success is True and replay.no_change is True and "already applied" in (replay.note or "")
    assert f.read_bytes() == landed == b"alpha = HUNDRED\nbeta = TWO\ngamma = THREE\n"

    v4a = _make_v4a_update(str(f), ["beta = TWO"], ["beta_renamed = 2"])
    ops_list, _ = parse_v4a_patch(v4a)
    assert apply_v4a_operations(ops_list, fops).success is True
    landed = f.read_bytes()
    assert landed == b"alpha = HUNDRED\nbeta_renamed = 2\ngamma = THREE\n"
    replay_v4a = apply_v4a_operations(ops_list, fops)
    assert replay_v4a.success is True, replay_v4a.error
    assert f.read_bytes() == landed

    # In a multi-hunk patch the already-landed hunk is skipped and the live hunk still applies.
    multi = (
        "*** Begin Patch\n"
        f"*** Update File: {f}\n"
        "@@ alpha @@\n-alpha = ONE\n+alpha = HUNDRED\n"
        "@@ gamma @@\n-gamma = THREE\n+gamma = THIRTY\n"
        "*** End Patch\n"
    )
    ops_list, _ = parse_v4a_patch(multi)
    r_multi = apply_v4a_operations(ops_list, fops)
    assert r_multi.success is True, r_multi.error
    assert f.read_bytes() == b"alpha = HUNDRED\nbeta_renamed = 2\ngamma = THIRTY\n"

    # Genuine mismatch still fails.
    assert fops.patch_replace(str(f), "nonexistent_block", "replacement_block").success is False

    # Approximate (similarity) match includes boundary note; exact match does not.
    sim = tmp_path / "sim.py"
    sim.write_text(
        "def compute_total(items):\n    subtotal = sum(items)\n    tax = subtotal * 0.08\n    return subtotal + tax\n",
        encoding="utf-8",
    )
    r_exact = fops.patch_replace(str(sim), "tax = subtotal * 0.08", "tax = subtotal * 0.09")
    assert r_exact.success is True and not r_exact.note

    func = "def total(x):\n    y = x + 1\n    return y\n"
    approx_old = "def total(x):\n    y = x + 2\n    return y"  # one wrong line: only block_anchor places it
    assert fuzzy_find_and_replace(func, approx_old, "pass", False)[2] == "block_anchor"
    anchor = tmp_path / "anchor.txt"
    anchor.write_text(func, encoding="utf-8")
    r_approx = fops.patch_replace(str(anchor), approx_old, "def total(x):\n    return x + 1")
    assert r_approx.success is True and "block_anchor" in (r_approx.note or ""), r_approx.note

    # V4A: the note names the file that matched approximately, and not the one that matched exactly.
    approx, exact = tmp_path / "approx.py", tmp_path / "exact.py"
    approx.write_text(func, encoding="utf-8")
    exact.write_text("a = 1\nb = 2\n", encoding="utf-8")
    v4a_mixed = "\n".join([
        "*** Begin Patch",
        f"*** Update File: {approx}", "@@ @@",
        " def total(x):", "-    y = x + 2", "-    return y", "+    return x + 1",
        f"*** Update File: {exact}", "@@ @@",
        "-a = 1", "+a = 5",
        "*** End Patch"])
    r_mixed = fops.patch_v4a(v4a_mixed)
    assert r_mixed.success is True, r_mixed.error
    assert "block_anchor" in (r_mixed.note or "") and str(approx) in r_mixed.note and str(exact) not in r_mixed.note


def test_patch_shape_gate_v4a_layer_and_sensitive_header_blocking(tmp_path, monkeypatch):
    _bind_local(monkeypatch, tmp_path)
    target = tmp_path / "edit.txt"
    target.write_text("hello\n", encoding="utf-8")

    # Shape classification: unambiguous replace / v4a, tie-breaking via mode, error on both/neither.
    assert patch_shape({"path": "a", "old_string": "x", "new_string": "y"}) is PatchShape.REPLACE
    assert patch_shape({"patch": "*** Begin Patch\n*** End Patch"}) is PatchShape.V4A
    assert patch_shape({"patch": "*** Begin Patch\n*** End Patch", "path": "", "old_string": "", "new_string": ""}) is PatchShape.V4A
    assert patch_shape({}) is None
    assert patch_shape({"path": "a", "old_string": "x", "new_string": "y", "patch": "p"}) is None
    assert patch_shape({"path": "a", "old_string": "x", "new_string": "y", "patch": "p", "mode": "replace"}) is PatchShape.REPLACE
    assert patch_shape({"path": "a", "old_string": "x", "new_string": "y", "patch": "p", "mode": "patch"}) is PatchShape.V4A
    assert patch_shape({"path": "a", "old_string": "x", "new_string": "y", "patch": "p", "mode": 123}) is None
    assert PATCH_SHAPE_ERROR

    # Handler accepts both shapes without mode and rejects unknown/ambiguous mode.
    assert not _j(patch_tool(path=str(target), old_string="hello", new_string="hi", task_id="tg")).get("error")
    assert not _j(patch_tool(patch=_make_v4a_update(str(target), ["hi"], ["hey"]), task_id="tg")).get("error")
    assert _j(patch_tool(mode="bogus", task_id="tg")).get("error")

    # V4A header traversal / sensitive destination / no-space marker blocked before I/O.
    for bad_patch in (
        "*** Begin Patch\n*** Update File: /etc/shadow\n@@\n-a\n+b\n*** End Patch\n",
        "*** Begin Patch\n*** Add File: ~/.ssh/authorized_keys\n+ssh-rsa AAAA\n*** End Patch\n",
        f"*** Begin Patch\n*** Move File: {target} -> ~/.ssh/id_ed25519\n*** End Patch\n",
        "*** Begin Patch\n***Update File: /etc/shadow\n@@\n-a\n+b\n*** End Patch\n",
    ):
        res = _j(patch_tool(patch=bad_patch, task_id="tg"))
        assert res.get("error"), f"expected refusal for {bad_patch!r}"

    # Oversized file past raw-read cap: V4A Delete still works, Add over it refused, second Delete refused.
    import tools.builtin.files.operations as fo_mod
    big = tmp_path / "oversized.log"
    big.write_text("x" * 200, encoding="utf-8")
    monkeypatch.setattr(fo_mod, "_RAW_READ_MAX_BYTES", 64)
    fops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))

    ops_add, _ = parse_v4a_patch(f"*** Begin Patch\n*** Add File: {big}\n+new\n*** End Patch\n")
    assert apply_v4a_operations(ops_add, fops).success is False and big.exists()

    ops_dup_del, _ = parse_v4a_patch(
        f"*** Begin Patch\n*** Delete File: {big}\n*** Delete File: {big}\n*** End Patch\n"
    )
    assert apply_v4a_operations(ops_dup_del, fops).success is False and big.exists()

    ops_del, _ = parse_v4a_patch(f"*** Begin Patch\n*** Delete File: {big}\n*** End Patch\n")
    assert apply_v4a_operations(ops_del, fops).success is True and not big.exists()


@pytest.mark.parametrize("hint,original,expected", [
    ("@@ HEADER @@", b"HEADER\n", b"HEADER\nbar 10%\rbar 100%\ndone\n"),
    ("@@ HEADER @@", b"first\r\nHEADER", b"first\r\nHEADER\r\nbar 10%\rbar 100%\r\ndone"),
    ("@@", b"HEADER\r\n", b"HEADER\r\nbar 10%\rbar 100%\r\ndone\r\n"),
    ("@@", b"HEADER\n\n", b"HEADER\n\nbar 10%\rbar 100%\ndone\n"),
])
def test_v4a_addition_keeps_embedded_cr_and_original_bytes(tmp_path, hint, original, expected):
    target = tmp_path / "progress.txt"
    target.write_bytes(original)
    ops, err = parse_v4a_patch(
        f"*** Begin Patch\n*** Update File: {target}\n{hint}\n+bar 10%\rbar 100%\n+done\n*** End Patch\n")
    assert err is None
    fops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    assert apply_v4a_operations(ops, fops).success
    assert target.read_bytes() == expected


def test_v4a_addition_only_hunk_with_context_hint_and_disambiguation(tmp_path):
    fops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    mod = tmp_path / "mod.py"
    mod.write_text("def first():\n    x = 1\n    return x\n\ndef second():\n    x = 1\n    return x\n", encoding="utf-8")

    # Addition-only hunk placed after unique context hint.
    add_patch = (
        "*** Begin Patch\n"
        f"*** Update File: {mod}\n"
        "@@ def first(): @@\n"
        "+    # inserted\n"
        "*** End Patch\n"
    )
    ops_list, err = parse_v4a_patch(add_patch)
    assert err is None
    assert apply_v4a_operations(ops_list, fops).success is True
    assert "def first():\n    # inserted\n" in mod.read_text()

    # Ambiguous context hint on addition-only hunk is refused cleanly.
    ambig = (
        "*** Begin Patch\n"
        f"*** Update File: {mod}\n"
        "@@ return x @@\n"
        "+    pass\n"
        "*** End Patch\n"
    )
    ops_list, _ = parse_v4a_patch(ambig)
    assert apply_v4a_operations(ops_list, fops).success is False

    # Ambiguous replacement disambiguated by context hint window (>500 chars apart).
    spacer = "\n".join(f"# pad {i:03d} " + "x" * 60 for i in range(12))
    mod.write_text(
        f"def first():\n    x = 1\n    return x\n{spacer}\ndef second():\n    x = 1\n    return x\n",
        encoding="utf-8",
    )
    disambig = (
        "*** Begin Patch\n"
        f"*** Update File: {mod}\n"
        "@@ def second(): @@\n"
        " def second():\n"
        "-    x = 1\n"
        "+    x = 2\n"
        "*** End Patch\n"
    )
    ops_list, _ = parse_v4a_patch(disambig)
    assert apply_v4a_operations(ops_list, fops).success is True
    text = mod.read_text()
    assert "def first():\n    x = 1" in text
    assert "def second():\n    x = 2" in text

