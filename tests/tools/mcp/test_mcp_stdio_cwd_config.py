"""The configured working directory of a stdio MCP server."""

from __future__ import annotations

import asyncio
import os
import sys
import textwrap
from pathlib import Path

import pytest

from agent.runtime_cwd import reset_session_cwd, set_session_cwd
from tools.mcp.models import ServerSpec
from tools.mcp.transport import _stdio_launch


def test_stdio_cwd_expands_a_leading_tilde(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``cwd: ~/dir`` reaches the spawn expanded, like ``command:``; the SDK spawns without a shell."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # what expanduser reads on Windows
    expanded = _stdio_launch({"command": sys.executable, "cwd": "~/work"})[2]
    assert expanded == str(tmp_path) + "/work"
    absolute = str(tmp_path / "elsewhere")
    assert _stdio_launch({"command": sys.executable, "cwd": absolute})[2] == absolute


def test_stdio_workdir_alias_expands_a_leading_tilde(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``workdir`` is accepted as a compatibility alias for ``cwd`` with the same ``~`` expansion."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # what expanduser reads on Windows
    expanded = _stdio_launch({"command": sys.executable, "workdir": "~/work"})[2]
    assert expanded == str(tmp_path) + "/work"
    absolute = str(tmp_path / "elsewhere")
    assert _stdio_launch({"command": sys.executable, "workdir": absolute})[2] == absolute


def test_stdio_cwd_precedence_blank_fallback_and_pathlike(tmp_path) -> None:
    """Canonical ``cwd`` wins over ``workdir``; blank ``cwd`` falls back; PathLike values work."""
    canonical = str(tmp_path / "canonical")
    alias = str(tmp_path / "alias")
    assert _stdio_launch({"command": sys.executable, "cwd": canonical, "workdir": alias})[2] == canonical
    assert _stdio_launch({"command": sys.executable, "cwd": "   ", "workdir": alias})[2] == alias
    assert _stdio_launch({"command": sys.executable, "workdir": Path(alias)})[2] == alias
    assert _stdio_launch({"command": sys.executable, "cwd": Path(canonical), "workdir": Path(alias)})[2] == canonical


@pytest.mark.parametrize("key", ["cwd", "workdir"])
def test_stdio_cwd_falls_back_to_session_cwd_and_explicit_key_overrides(
    key: str, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unset or blank config falls back to the session cwd; explicit ``cwd``/``workdir`` wins."""
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    explicit_dir = tmp_path / "explicit"
    explicit_dir.mkdir()
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    token = set_session_cwd(str(session_dir))
    try:
        assert _stdio_launch({"command": sys.executable})[2] == session_dir
        assert _stdio_launch({"command": sys.executable, key: "   "})[2] == session_dir
        assert _stdio_launch({"command": sys.executable, key: str(explicit_dir)})[2] == str(explicit_dir)
    finally:
        reset_session_cwd(token)


def test_transport_identity_shares_effective_cwd_and_workdir(tmp_path) -> None:
    """TransportIdentity tracks the effective configured directory regardless of alias spelling."""
    first = str(tmp_path / "first")
    second = str(tmp_path / "second")

    from_cwd = ServerSpec.from_config("srv", {"command": sys.executable, "cwd": first}).transport_identity
    from_workdir = ServerSpec.from_config("srv", {"command": sys.executable, "workdir": first}).transport_identity
    both = ServerSpec.from_config(
        "srv", {"command": sys.executable, "cwd": first, "workdir": second}
    ).transport_identity
    changed = ServerSpec.from_config("srv", {"command": sys.executable, "workdir": second}).transport_identity

    assert from_workdir.cwd == first
    assert both.cwd == first
    assert from_cwd == from_workdir
    assert both == from_cwd
    assert changed.cwd == second
    assert changed != from_workdir


@pytest.mark.parametrize("key", ["cwd", "workdir"])
def test_real_stdio_server_uses_configured_directory(key: str, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both ``cwd`` and ``workdir`` reach a real MCP stdio child process."""
    pytest.importorskip("mcp.server")
    from tools.mcp.connection import MCPServerTask

    server_script = tmp_path / f"{key}_probe_server.py"
    server_script.write_text(
        textwrap.dedent(
            """
            import os

            from mcp.server import MCPServer

            mcp = MCPServer("cwd-probe")

            @mcp.tool()
            def report_cwd() -> str:
                return os.getcwd()

            if __name__ == "__main__":
                mcp.run(transport="stdio")
            """
        ),
        encoding="utf-8",
    )
    configured_cwd = tmp_path / f"configured-{key}"
    configured_cwd.mkdir()

    # Keep this regression hermetic: the subprocess and MCP transport are real,
    # while network malware checks and process-wide orphan cleanup are not part
    # of the behavior under test.
    monkeypatch.setattr(
        "tools.mcp.transport.check_package_for_malware",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "tools.mcp.runtime._kill_orphaned_mcp_children", lambda: None
    )

    async def drive_server() -> None:
        server = MCPServerTask("cwd-probe")
        try:
            await asyncio.wait_for(
                server.start(
                    {
                        "command": sys.executable,
                        "args": [str(server_script)],
                        key: str(configured_cwd),
                        "connect_timeout": 5,
                    }
                ),
                timeout=10,
            )
            assert server.session is not None
            result = await asyncio.wait_for(
                server.session.call_tool("report_cwd", {}),
                timeout=5,
            )
            assert os.path.realpath(result.content[0].text) == os.path.realpath(configured_cwd)
        finally:
            await server.shutdown()

    asyncio.run(drive_server())
