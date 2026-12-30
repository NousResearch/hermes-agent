"""An unset ``${VAR}`` in a stdio server's launch line: named to the user, never handed to the child."""

from __future__ import annotations

import asyncio
import sys

import pytest

from tools.mcp.manager import _connect_server


def _launch(tmp_path, args: list[str], **extra) -> tuple[str, str | None]:
    """Connect a real child that records its arguments; ``(connect error, recorded arguments)``."""
    seen = tmp_path / "argv"
    child = tmp_path / "child.py"
    child.write_text("import pathlib, sys\npathlib.Path(sys.argv[1]).write_text(' '.join(sys.argv[2:]), encoding='utf-8')\n",
                     encoding="utf-8")
    config = {"command": sys.executable, "args": [str(child), str(seen), *args], "connect_timeout": 20, **extra}
    with pytest.raises(Exception) as failure:  # the child is no MCP server, so every launch ends in an error
        asyncio.run(asyncio.wait_for(_connect_server("jira", config), timeout=60))
    return str(failure.value), seen.read_text(encoding="utf-8-sig") if seen.exists() else None


@pytest.mark.parametrize("args, extra", [
    (["--token=${MCP_LAUNCH_UNSET}"], {}),
    ([], {"cwd": "${MCP_LAUNCH_UNSET}"}),
])
def test_unset_reference_is_named_and_the_server_is_not_started(hermes_home, tmp_path, monkeypatch, args, extra) -> None:
    monkeypatch.delenv("MCP_LAUNCH_UNSET", raising=False)
    error, argv = _launch(tmp_path, args, **extra)
    assert argv is None
    assert "MCP_LAUNCH_UNSET" in error and "not set" in error


@pytest.mark.parametrize("args, extra", [
    (["--header", "Authorization:${MCP_LAUNCH_UNSET}"], {"env": {"MCP_LAUNCH_UNSET": "Bearer x"}}),  # mcp-remote
    (["sh", "-c", "for f in a; do echo ${f}; done"], {}),
    (["${MCP_LAUNCH_UNSET:-fallback}"], {}),
])
def test_a_reference_the_child_expands_itself_still_launches(hermes_home, tmp_path, monkeypatch, args, extra) -> None:
    monkeypatch.delenv("MCP_LAUNCH_UNSET", raising=False)
    assert _launch(tmp_path, args, **extra)[1] == " ".join(args)
