"""On a Windows host, a file tool whose files live on another backend refuses a network-share path
without looking it up here: the lookup alone contacts the named server."""

import json
import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent import tool_dispatch_helpers, tool_executor
from agent.file_safety import names_network_share
from terminal_backends.workspace_paths import network_share_error
from tools import terminal_tool
from tools.builtin.files import tool as file_tools
from tools.builtin.files.models import SearchMatch, SearchResult

SHARES = ["//files.example/team/x", "\\\\files.example\\team\\x", "/\\files.example/team/x", " //files.example/team/x"]
OTHERS = ["/workspace/x", "x", "~/x", "a//b", "C:\\work\\x", "\\\\?\\C:\\work\\x", "\\work\\x"]


@pytest.mark.parametrize("path", SHARES)
def test_share_spellings(path):
    assert names_network_share(path)


@pytest.mark.parametrize("path", OTHERS)
def test_ordinary_paths_are_not_shares(path):
    assert not names_network_share(path)


@pytest.mark.parametrize("backend", ["docker", "ssh"])
def test_share_is_refused_only_for_another_backend_on_windows(monkeypatch, backend):
    monkeypatch.setenv("TERMINAL_ENV", backend)
    monkeypatch.setattr("terminal_backends.workspace_paths._live_or_started_env", lambda _task: None)
    monkeypatch.setattr("hermes_constants.get_subprocess_home", lambda: "/home/u")
    for path in (*SHARES, "~///files.example/team/x"):  # joining the last one onto a home drops the home
        assert "network share" in (network_share_error(path, windows=True) or ""), path
        assert network_share_error(path, windows=False) is None
    for path in ("/workspace/x", "x", "~/x"):
        assert network_share_error(path, windows=True) is None, path
    monkeypatch.setenv("TERMINAL_ENV", "local")
    assert network_share_error(SHARES[0], windows=True) is None


def test_relative_path_under_a_share_like_sandbox_directory_is_refused(monkeypatch):
    """A shell keeps the double slash of ``cd //srv/data``, so a relative path can name a share too."""
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setattr(terminal_tool, "tool_session_cwd", lambda _task: "//srv/data")
    assert "network share" in (network_share_error("x", windows=True) or "")


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("backend", ["docker", "ssh"])
def test_file_tools_never_look_a_share_up_on_the_host(monkeypatch, backend):
    """Planning the batch, the checkpoint before an edit, all four tools and their search hits."""
    monkeypatch.setenv("TERMINAL_ENV", backend)
    looked_up = []

    def watch(name):
        real = getattr(os, name)

        def wrapped(path, *args, **kwargs):
            if "files.example" in str(path):
                looked_up.append((name, path))
                raise OSError("not looked up in a test")
            return real(path, *args, **kwargs)

        monkeypatch.setattr(os, name, wrapped)

    for name in ("stat", "lstat", "readlink", "open"):
        watch(name)
    real_realpath = os.path.realpath

    def realpath(path, **kwargs):
        if "files.example" in str(path):
            looked_up.append(("realpath", path))
            return str(path)
        return real_realpath(path, **kwargs)

    monkeypatch.setattr(os.path, "realpath", realpath)
    ops = SimpleNamespace(env=SimpleNamespace(uses_host_filesystem=False), search=lambda **_kw: SearchResult(
        matches=[SearchMatch(path=SHARES[0], line_number=1, content="hit")], total_count=1))
    monkeypatch.setattr(file_tools, "_get_file_ops", lambda _task="default": ops)

    for share in SHARES[:3]:  # the last one is only a share once a backend strips it
        tool_dispatch_helpers._extract_parallel_scope_paths("read_file", {"path": share})
        agent = SimpleNamespace(_checkpoint_mgr=MagicMock(enabled=True))
        tool_executor._ensure_file_checkpoint(agent, "write_file", {"path": share}, "default")
        agent._checkpoint_mgr.ensure_checkpoint.assert_not_called()
        for result in (
            file_tools.read_file_tool(share),
            file_tools.write_file_tool(share, "data"),
            file_tools.patch_tool(path=share, old_string="a", new_string="b"),
            file_tools.patch_tool(patch=f"*** Begin Patch\n*** Delete File: {share}\n*** End Patch"),
            file_tools.search_tool("x", path=share),
        ):
            assert "network share" in json.loads(result)["error"], share
    found = json.loads(file_tools.search_tool("hit", path="/workspace"))
    assert "_omitted" in found, found
    assert looked_up == []
