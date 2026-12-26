"""Broad-root search_files contracts without the Hypothesis-engine matrix in test_search.py."""
import json
import shutil

import pytest

from tools.builtin.files import search as file_search
from tools.builtin.files.tool import search_tool


def _bind_local(monkeypatch, tmp_path):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))


def test_broad_home_root_skips_full_tree_probes(tmp_path, monkeypatch):
    """Home/root searches must not pay extra full-tree scans just for advisory hints."""
    if shutil.which("rg") is None:
        pytest.skip("rg not installed")
    _bind_local(monkeypatch, tmp_path)
    monkeypatch.setattr(file_search, "_HOME", str(tmp_path))
    (tmp_path / "visible.txt").write_text("HIT value\n", encoding="utf-8")
    hidden = tmp_path / ".hidden"
    hidden.mkdir()
    (hidden / "secret.txt").write_text("secret_token hidden\n", encoding="utf-8")

    hit = json.loads(search_tool(pattern="HIT", path=str(tmp_path), task_id="t-broad-home-hit"))
    assert hit.get("error") is None and hit["total_count"] == 1
    assert "not verified" in hit.get("complete", "")
    assert "more file(s) match there" not in hit.get("complete", "")

    miss = json.loads(search_tool(pattern="secret_token", path=str(tmp_path), task_id="t-broad-home-miss"))
    assert miss.get("error") is None and miss["total_count"] == 0
    assert "not verified" in miss.get("complete", "")
    assert "hidden or gitignored" not in (miss.get("warning") or "")
