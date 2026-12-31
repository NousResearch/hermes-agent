"""The configured working directory of a stdio MCP server."""

from __future__ import annotations

import sys

import pytest

from tools.mcp.transport import _stdio_launch


def test_stdio_cwd_expands_a_leading_tilde(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``cwd: ~/dir`` reaches the spawn expanded, like ``command:``; the SDK spawns without a shell."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # what expanduser reads on Windows
    expanded = _stdio_launch({"command": sys.executable, "cwd": "~/work"})[2]
    assert expanded == str(tmp_path) + "/work"
    absolute = str(tmp_path / "elsewhere")
    assert _stdio_launch({"command": sys.executable, "cwd": absolute})[2] == absolute
