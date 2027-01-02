"""A content match keeps its real path, line and text when the file name holds ``:<digits>:``."""
import json
import shutil

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ShellFileOperations
from tools.builtin.files.tool import search_tool

NAMES = ["run-2026-01-01T12:30:45.log", "x:12:y.txt", "plain.txt", "sp ace.txt", "日本語 é.txt"]


@pytest.mark.parametrize("engine", ["rg-native", "rg-shell", "grep"])
def test_a_match_keeps_its_path_line_and_text(tmp_path, monkeypatch, engine):
    tool = engine.partition("-")[0]
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} not installed")
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0" if engine == "rg-shell" else "1")
    for name in NAMES:
        (tmp_path / name).write_text("a\nb\n12:30:45 NEEDLE\n", encoding="utf-8")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    ops.shell.has_command = lambda cmd, cwd=None: cmd == tool
    want = {(str(tmp_path / name), 3, "12:30:45 NEEDLE") for name in NAMES}
    assert {(m.path, m.line_number, m.content) for m in ops.search("NEEDLE", path=str(tmp_path)).matches} == want


def test_a_long_match_in_a_timestamped_file_still_shows_the_match(tmp_path, monkeypatch):
    if shutil.which("rg") is None:
        pytest.skip("rg not installed")
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    target = tmp_path / NAMES[0]
    target.write_text("a\n" + "q" * 3000 + "NEEDLE" + "z" * 900 + "\n", encoding="utf-8")
    [match] = json.loads(search_tool(pattern="NEEDLE", path=str(tmp_path), task_id="colon"))["matches"]
    assert (match["path"], match["line"]) == (str(target), 2) and "qNEEDLEz" in match["content"]
