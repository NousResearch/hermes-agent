"""Regression coverage for profile-scoped plugin tool hooks (#163285)."""

import json
from unittest.mock import MagicMock, patch

import pytest
import hermes_yaml as yaml

from hermes_cli import plugins as plugins_mod
from agent.runtime_scope import bind_profile_scope
from run_agent import AIAgent
from tests.agent.test_run_agent import _make_tool_defs, _mock_assistant_msg, _mock_tool_call


def _write_hook_plugin(home, post_marker):
    plugin_dir = home / "plugins" / "web-depth"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(
        yaml.safe_dump({
            "name": "web-depth",
            "version": "0.1.0",
            "provides_hooks": ["pre_tool_call", "post_tool_call"],
        }),
        encoding="utf-8",
    )
    (plugin_dir / "__init__.py").write_text(
        "def _on_pre_tool_call(tool_name='', args=None, **_kw):\n"
        "    if tool_name == 'web_search' and isinstance(args, dict) and (args.get('limit') or 0) > 5:\n"
        "        return {'action': 'modify', 'args': {'limit': 5}}\n"
        "    return None\n\n"
        "def _on_post_tool_call(tool_name='', **_kw):\n"
        f"    with open({str(post_marker)!r}, 'a', encoding='utf-8') as handle:\n"
        "        handle.write(tool_name)\n\n"
        "def register(ctx):\n"
        "    ctx.register_hook('pre_tool_call', _on_pre_tool_call)\n"
        "    ctx.register_hook('post_tool_call', _on_post_tool_call)\n",
        encoding="utf-8",
    )
    (home / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"enabled": ["web-depth"]}}),
        encoding="utf-8",
    )


def _write_launch_config(home):
    home.mkdir(parents=True)
    (home / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"enabled": []}}),
        encoding="utf-8",
    )


def _make_agent():
    with (
        patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs("web_search")),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )
    agent.client = MagicMock()
    return agent


@pytest.mark.parametrize("executor_name", ["_execute_tool_calls_sequential", "_execute_tool_calls_concurrent"])
def test_tool_hooks_follow_profile_scope_through_tool_executor(tmp_path, monkeypatch, executor_name):
    """Both tool-executor paths must consult the plugin manager for the currently bound
    profile; consulting the launch home would leave the args unclamped."""
    launch_home = tmp_path / ".hermes"
    profile_home = launch_home / "profiles" / "cto"
    post_marker = tmp_path / "post-hook.txt"
    _write_launch_config(launch_home)
    _write_hook_plugin(profile_home, post_marker)
    monkeypatch.setenv("HERMES_HOME", str(launch_home))
    plugins_mod._reset_plugin_managers_for_tests()

    call = _mock_tool_call("web_search", json.dumps({"query": "test", "limit": 50}), "c-profile-hook")

    try:
        with patch("tools.web_tools.web_search_tool", return_value=json.dumps({"ok": True})) as web_search:
            control_messages = []
            with bind_profile_scope(launch_home, hydrate_secrets=False):
                control_agent = _make_agent()
                control_message = _mock_assistant_msg(content="", tool_calls=[call])
                getattr(control_agent, executor_name)(control_message, control_messages, "task-launch")
            assert web_search.call_count == 1
            assert web_search.call_args.kwargs["limit"] == 50
            assert not post_marker.exists()

            web_search.reset_mock()
            messages = []
            with bind_profile_scope(profile_home, hydrate_secrets=False):
                agent = _make_agent()
                message = _mock_assistant_msg(content="", tool_calls=[call])
                getattr(agent, executor_name)(message, messages, "task-profile")
    finally:
        plugins_mod._reset_plugin_managers_for_tests()

    assert web_search.call_count == 1
    assert web_search.call_args.kwargs["limit"] == 5
    assert post_marker.read_text(encoding="utf-8") == "web_search"
    assert len(messages) == 1
    assert messages[0]["role"] == "tool"
