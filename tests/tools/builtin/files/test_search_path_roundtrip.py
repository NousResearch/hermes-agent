"""A content match keeps its real path, line and text when the file name holds ':<digits>:'."""
from pathlib import Path
from unittest.mock import patch
import json
import shutil

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ShellFileOperations
from tools.builtin.files.tool import search_tool

# A timestamped log name, a bare colon-digits name, and ordinary controls.
NAMES = ["run-2026-01-01T12:30:45.log", "x:12:y.txt", "plain.txt", "sp ace.txt", "日本語 é.txt"]
needs_rg = pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep not installed")


def _rows(result):
    return [(Path(m.path).resolve(), m.line_number, m.content) for m in result.matches]


@needs_rg
@pytest.mark.parametrize("lane", ["rg-native", "rg-shell"])
@pytest.mark.parametrize("name", NAMES)
def test_content_match_roundtrips_path_line_and_text(tmp_path, lane, name):
    target = tmp_path / name
    target.write_text("a\nb\nNEEDLE here\nc\n", encoding="utf-8")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    want = [(target.resolve(), 3, "NEEDLE here")]
    with patch.object(ops.shell, "native_read_enabled", return_value=(lane == "rg-native")):
        for root in (target, tmp_path):
            r = ops.search("NEEDLE", path=str(root), target="content", limit=10)
            assert r.error is None and _rows(r) == want
        if ":" not in name:  # context rows keep the match row an ordinary file already had
            r = ops.search("NEEDLE", path=str(tmp_path), target="content", limit=10, context=1)
            assert [row for row in _rows(r) if row[1] == 3] == want


@needs_rg
@pytest.mark.parametrize("lane", ["rg-native", "rg-shell"])
def test_unframed_context_row_holding_nul_keeps_its_path(tmp_path, monkeypatch, lane):
    # A user rg config forcing --text lets a NUL byte through into an unframed (context) row.
    config = tmp_path / "rgrc"
    config.write_text("--text\n", encoding="utf-8")
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(config))
    target = tmp_path / "data.log"
    target.write_bytes(b"alpha\x009:tail\nbeta\n")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)), cwd=str(tmp_path))
    with patch.object(ops.shell, "native_read_enabled", return_value=(lane == "rg-native")):
        r = ops.search("alpha", path=str(target), target="content", limit=10, context=1)
    assert r.error is None and _rows(r)[0] == (target.resolve(), 1, "alpha\x009:tail")


@needs_rg
def test_search_tool_json_keeps_timestamped_path(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    target = tmp_path / "run-2026-01-01T12:30:45.log"
    target.write_text("a\nb\nNEEDLE here\n", encoding="utf-8")
    d = json.loads(search_tool(pattern="NEEDLE", path=str(tmp_path), task_id="colon"))
    assert d["matches"] == [{"path": str(target), "line": 3, "content": "NEEDLE here"}]
