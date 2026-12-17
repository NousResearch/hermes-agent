"""Paging links must name a copy the bound Docker session can read."""

from types import SimpleNamespace

import pytest

from agent.subagents.results import _trim_summary_with_footer
from terminal_backends import lifecycle
from terminal_backends.terminal_scope import bind_terminal_task
from tools.web_tools_truncate import _truncate_with_footer


@pytest.mark.parametrize("kind", ["web", "summary"])
@pytest.mark.parametrize("mode", ["active", "unbound", "absent", "failed", "persistent"])
def test_docker_footer_copy(monkeypatch, tmp_path, kind, mode):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", str(mode == "persistent"))
    text = "first line\n" * 100 + "omitted line\n" + "last line\n" * 100
    copies = {}

    def execute(command, timeout, stdin_data=None):
        if stdin_data is not None:
            copies[command.split()[-1]] = stdin_data
        return {"returncode": int(mode == "failed"), "output": str(len(text))}

    env = SimpleNamespace(_session_scoped=True, execute=execute)
    monkeypatch.setattr(lifecycle, "get_active_env", lambda task: env if task == "parent" and mode != "absent" else None)
    with bind_terminal_task(None if mode == "unbound" else "parent"):
        if kind == "web":
            footer, _ = _truncate_with_footer(text, "https://example.org", 300)
        else:
            footer, _ = _trim_summary_with_footer(text, 300, 1)
    assert "omitted line" not in footer
    if mode == "persistent":
        assert "/root/.hermes/cache/" in footer and not copies
    elif mode == "active":
        assert list(copies.values()) == [text]
        assert next(iter(copies)) in footer
    else:
        assert "could not be stored" in footer and "read_file" not in footer
