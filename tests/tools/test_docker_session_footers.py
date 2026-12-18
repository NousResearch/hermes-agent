"""Paging links must name a copy the bound Docker session can read."""

from types import SimpleNamespace

import pytest

from agent.subagents.redaction import parent_copy
from agent.subagents.results import _trim_summary_with_footer
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from terminal_backends.terminal_scope import bind_terminal_task, reset_terminal_scope, set_terminal_scope
from tools import terminal_tool, web_tools_truncate
from tools.web_tools_truncate import _truncate_with_footer


def _container(copies, mode="active"):
    def execute(command, timeout, stdin_data=None):
        path = command.split()[-1]
        if stdin_data is not None:
            copies[path] = stdin_data
        return {"returncode": int(mode == "failed"), "output": str(len(copies[path].encode()))}

    return SimpleNamespace(env_type="docker", _session_scoped=mode != "unmarked", execute=execute)


@pytest.fixture
def docker_scope(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "profile"))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    token = set_terminal_scope({"TERMINAL_ENV": "docker", "TERMINAL_CONTAINER_PERSISTENT": "false"})
    try:
        monkeypatch.setattr(terminal_tool, "_container_aliases", {"child": "parent"})
        with bind_terminal_task("child"):
            yield
    finally:
        reset_terminal_scope(token)


@pytest.mark.parametrize("kind", ["web", "summary"])
@pytest.mark.parametrize("mode", ["active", "unbound", "absent", "failed", "persistent", "unmarked"])
def test_docker_footer_copy(monkeypatch, tmp_path, kind, mode):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", str(mode == "persistent"))
    text = "first line\n" * 100 + "omitted line\n" + "last line\n" * 100
    copies = {}
    active = {} if mode == "absent" else {"parent": _container(copies, mode)}
    monkeypatch.setattr(terminal_tool, "_active_environments", active)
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
        if mode != "failed":
            assert not copies


@pytest.mark.parametrize("kind", ["web", "summary"])
@pytest.mark.parametrize("present", [False, True])
def test_routed_footer_uses_only_qualified_parent(monkeypatch, tmp_path, docker_scope, kind, present):
    launch, routed = {}, {}
    active = {"parent": _container(launch), "child": _container(launch)}
    monkeypatch.setattr(terminal_tool, "_active_environments", active)
    home = tmp_path / "profile/profiles/second"
    home.mkdir(parents=True)
    token = set_hermes_home_override(home)
    try:
        key = terminal_tool._resolve_container_task_id("parent")
        assert key != "parent"
        if present:
            active[key] = _container(routed)
        text = "line\n" * 500
        if kind == "web":
            footer, _ = _truncate_with_footer(text, "https://example.org", 300)
        else:
            footer, _ = _trim_summary_with_footer(text, 300, 1)
        assert not launch
        if present:
            assert list(routed.values()) == [text] and next(iter(routed)) in footer
        else:
            assert "could not be stored" in footer and key not in active
    finally:
        reset_hermes_home_override(token)


def test_session_copy_limits_pages_and_uses_forced_summary(monkeypatch, docker_scope):
    copies = {}
    monkeypatch.setattr(terminal_tool, "_active_environments", {"parent": _container(copies)})
    monkeypatch.setattr(web_tools_truncate, "MAX_STORED_TEXT_CHARS", 1000)
    for i in range(2):
        page = "αβ\n" * 200 + f"middle-{i}\n" + "end\n" * 200
        footer, _ = _truncate_with_footer(page, "https://example.org", 300)
        assert len(copies) == i + 1 and next(reversed(copies)) in footer
    for i, content in enumerate(copies.values()):
        assert f"middle-{i}" in content and "stored copy truncated at 1,000" in content[1000:]
        assert len(content) < len(page)
    summary = parent_copy("original\n" * 500, "forced\n" * 500)
    _, path = _trim_summary_with_footer(summary, 300, 1)
    assert copies[path] == summary.forced
