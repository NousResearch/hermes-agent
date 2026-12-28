"""Paging links must name a copy the bound Docker session can read."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.subagents.redaction import parent_copy
from agent.subagents.results import _trim_summary_with_footer
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from terminal_backends.terminal_scope import bind_terminal_task, reset_terminal_scope, set_terminal_scope
from tools import terminal_tool, web_tools_truncate
from tools.results import BudgetConfig
from tools.web_result_cache import is_stored_page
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
        # The file tools frame a re-read web page as web content; a subagent's summary is not one.
        assert is_stored_page(next(iter(copies)), on_host=False) == (kind == "web")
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


@pytest.mark.parametrize("mode", ["untagged", "other_backend"])
def test_session_copy_requires_planned_docker(monkeypatch, docker_scope, mode):
    from tools.results import spill_session_text

    copies = {}
    env = _container(copies)
    monkeypatch.setattr(terminal_tool, "_active_environments", {"parent": env, "child": env})
    if mode == "untagged":
        env.env_type = None
    else:
        override = {"child": {"env_type": "ssh", "ssh_host": "example.invalid"}}
        monkeypatch.setattr(terminal_tool, "_task_env_overrides", override)
        assert "docker" not in terminal_tool._planned_backends("child")
    assert spill_session_text("sample") is None and not copies


@pytest.mark.parametrize("multimodal", [False, True])
def test_per_tool_budget_without_routed_container(monkeypatch, tmp_path, docker_scope, multimodal):
    from agent.tool_executor import _commit_tool_result, _ToolCallRef

    copies = {}
    monkeypatch.setattr(terminal_tool, "_active_environments", {"parent": _container(copies)})
    home = tmp_path / "profile/profiles/second"
    home.mkdir(parents=True)
    token = set_hermes_home_override(home)
    try:
        with bind_terminal_task("parent"):
            agent = MagicMock()
            agent._subdirectory_hints.check_tool_call.return_value = ""
            agent._tool_result_content_for_active_model.side_effect = lambda name, v: v["content"] if multimodal else v
            agent.tool_result_metadata_callback = None
            text = "second profile\n" * 12000
            value = {"_multimodal": True, "content": [{"type": "text", "text": text}]} if multimodal else text
            messages = []
            _commit_tool_result(agent, messages, _ToolCallRef("browser_exec", {}, "parent", "testcall", []),
                                value, budget=BudgetConfig(), tool_duration=1, is_error=False, blocked=False,
                                effect_disposition=None)
            assert not copies and str(home) not in str(messages)
            assert "Full output could not be saved" in str(messages)
    finally:
        reset_hermes_home_override(token)


@pytest.mark.parametrize("raw", [True, False])
def test_turn_budget_without_routed_container(monkeypatch, tmp_path, docker_scope, raw):
    from agent.tool_executor import _finalize_tool_batch

    copies = {}
    active = {"parent": _container(copies)} if raw else {}
    monkeypatch.setattr(terminal_tool, "_active_environments", active)
    home = tmp_path / "profile/profiles/second"
    home.mkdir(parents=True)
    token = set_hermes_home_override(home)
    try:
        with bind_terminal_task("parent"):
            assert terminal_tool._resolve_container_task_id("parent") not in active
            page, _ = _truncate_with_footer("second profile\n" * 5000, "https://example.org", 30000)
            messages = [dict(role="tool", name="web_extract", tool_call_id=f"page{i}", content=page)
                        for i in range(7)]
            _finalize_tool_batch(MagicMock(), messages, "parent", len(messages), BudgetConfig())
            assert not copies
            assert any("Full output could not be saved" in msg["content"] for msg in messages)
            assert all(str(home) not in msg["content"] for msg in messages)
    finally:
        reset_hermes_home_override(token)

@pytest.mark.parametrize("mode", ["owned", "different", "persistent"])
@pytest.mark.parametrize("task", ["batch", "child"])
def test_batch_image_result_copy(monkeypatch, docker_scope, mode, task):
    monkeypatch.setattr(terminal_tool, "_task_env_overrides", {})
    terminal_tool.register_container_alias("child", "batch")
    terminal_tool.register_task_env_overrides("batch", {"docker_image": "ubuntu:24.04"})
    copies = {}
    env = _container(copies, "unmarked")
    env._task_id = "other" if mode == "different" else "batch"
    env._persistent = mode == "persistent"
    monkeypatch.setattr(terminal_tool, "_active_environments", {"batch": env})
    from agent.tool_executor import _commit_tool_result, _ToolCallRef

    agent = MagicMock()
    agent._subdirectory_hints.check_tool_call.return_value = ""
    agent._tool_result_content_for_active_model.side_effect = lambda name, v: v
    messages = []
    text = "long result\n" * 12000
    with bind_terminal_task(task):
        _commit_tool_result(agent, messages, _ToolCallRef("browser_exec", {}, task, "large", []),
                            text, budget=BudgetConfig(), tool_duration=1, is_error=False, blocked=False,
                            effect_disposition=None)
        footer, _ = _truncate_with_footer(text, "https://example.org", 300)
    if mode == "owned":
        assert list(copies.values()) == [text, text]
        result_path, page_path = copies
        assert result_path in str(messages) and page_path in footer
    else:
        assert not copies and "Full output could not be saved" in str(messages)
        assert "could not be stored" in footer
