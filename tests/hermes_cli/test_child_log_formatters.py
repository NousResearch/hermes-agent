"""Handlers that Hermes sets up outside ``setup_logging`` mask credentials too."""

import contextlib
import io
import logging
import sys
from types import SimpleNamespace

import pytest

KEY = "ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8"


@contextlib.contextmanager
def _bare_root_logger():
    """As in a fresh child. Not a fixture: pytest adds its own handlers to the root logger after the fixtures ran."""
    root = logging.getLogger()
    before, level = root.handlers[:], root.level
    root.handlers[:] = []
    try:
        yield
    finally:
        for handler in root.handlers:
            handler.close()
        root.handlers[:] = before
        root.setLevel(level)


def _boom(*_args, **_kwargs):
    raise RuntimeError(f"clone of https://{KEY}@example.com/x failed")


def test_the_default_plugin_installer_log(tmp_path, monkeypatch):
    from hermes_cli import default_plugins
    from pm import environments

    monkeypatch.setattr(environments, "dependency_home_root", lambda: str(tmp_path))
    monkeypatch.setattr(default_plugins, "install_and_record", _boom)
    with _bare_root_logger():
        default_plugins._run_child()
        logging.getLogger().info("installing caf\udce9")  # not encodable: escaped, not dropped
    text = (tmp_path / "logs" / "default-plugins.log").read_text()
    assert "default-plugins" in text and "example.com" in text and "installing caf\\udce9" in text
    assert KEY not in text


def test_the_commit_graph_child(tmp_path, monkeypatch):
    from hermes_cli import git_commit_graph

    monkeypatch.setattr(git_commit_graph, "refresh_commit_graph", _boom)
    log = tmp_path / "logs" / "agent.log"
    with _bare_root_logger():
        git_commit_graph.refresh_in_child(str(tmp_path), str(tmp_path), str(log))
    text = log.read_text()
    assert "commit-graph refresh" in text and "example.com" in text
    assert KEY not in text


def test_the_tools_mcp_server(monkeypatch):
    from agent.transports import hermes_tools_mcp_server as server

    stderr = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setattr(server, "_build_server", lambda: (server.logger.warning("tool failed: %s", KEY), _boom())[1])
    with _bare_root_logger():
        assert server.main([]) == 1  # a failed start is reported here, not by the interpreter's own traceback
    assert "tool failed" in stderr.getvalue()
    assert "hermes-tools MCP server error: clone of https://" in stderr.getvalue()
    assert KEY not in stderr.getvalue()


@pytest.mark.parametrize("error, code, line", [
    (RuntimeError, 1, "hermes-tools MCP server error: "),
    (ImportError, 2, "hermes-tools MCP server cannot start: "),
])
def test_the_tools_mcp_server_last_words(monkeypatch, error, code, line):
    from agent.transports import hermes_tools_mcp_server as server

    def fail():
        raise error(f"{KEY} refused by https://example.com/x?token=hunter2pass")

    stderr = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setattr(server, "_build_server", fail if error is ImportError else lambda: SimpleNamespace(run=fail))
    with _bare_root_logger():
        assert server.main([]) == code
    assert line in stderr.getvalue() and "example.com/x" in stderr.getvalue()
    assert KEY not in stderr.getvalue() and "hunter2pass" not in stderr.getvalue()


def test_the_plugin_debug_output(monkeypatch):
    from hermes_cli import plugins

    stderr, handlers = io.StringIO(), plugins.logger.handlers[:]
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setenv("HERMES_PLUGINS_DEBUG", "1")
    monkeypatch.setattr(plugins, "_DEBUG_HANDLER_INSTALLED", False)
    monkeypatch.setattr(plugins, "_PLUGINS_DEBUG", False)
    level = plugins.logger.level
    try:
        plugins._install_plugin_debug_handler(force=True)
        plugins.logger.warning("register failed: %s", KEY)
    finally:
        plugins.logger.handlers[:] = handlers
        plugins.logger.setLevel(level)
    assert "register failed" in stderr.getvalue()
    assert KEY not in stderr.getvalue()
