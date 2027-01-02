"""Plugin review destinations in the background review: prompt placement, tool admission, the
action summary, fail-open behaviour, and an E2E run from a real plugin in a temp HERMES_HOME."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import background_review as bg
from hermes_cli import plugins as plugins_mod
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest, _dispatch_pre_tool_call_hooks

DESTINATION = "fixture-matters.updates"
TOOL = "fixture_matters_update"
INSTRUCTIONS = "If this session changed an ongoing matter, call fixture_matters_update once."


def _strict_worker(captured: dict):
    def fake_worker(agent, messages_snapshot, prompt, task_cfg=None, review_run=None,
                    review_memory=False, explicit=False):
        captured["prompt"] = prompt
    return fake_worker


@pytest.fixture
def plugin_manager(monkeypatch):
    manager = PluginManager()
    manager._discovered = True
    ctx = PluginContext(PluginManifest(name="fixture_matters", key="fixture_matters", source="user"),
                        manager)
    ctx.register_tool(name=TOOL, toolset="fixture_matters",
                      schema={"name": TOOL, "parameters": {"type": "object", "properties": {}}},
                      handler=lambda args, **kwargs: "{}")
    ctx.register_review_destination(DESTINATION, INSTRUCTIONS, tools=(TOOL,))
    monkeypatch.setattr(plugins_mod, "_plugin_manager", manager)
    yield manager
    manager.unload()


def _session_agent(**overrides):
    fields = dict(session_id="sess-1", platform="cli", model="m", provider="p",
                  _user_turn_count=10, _memory_nudge_interval=10,
                  valid_tool_names={TOOL, "memory", "skill_manage"})
    return SimpleNamespace(**{**fields, **overrides})


def test_without_destinations_the_review_prompt_and_worker_call_are_unchanged(monkeypatch):
    def must_not_render(*_args, **_kwargs):
        raise AssertionError("no destination configured, nothing to render")

    monkeypatch.setattr(plugins_mod, "render_review_destinations", must_not_render)
    captured: dict = {}
    with patch.object(bg, "_run_review_in_thread", _strict_worker(captured)):
        target, prompt = bg.spawn_background_review_thread(
            _session_agent(), [], review_memory=True, task_cfg={"destinations": []})
        target()

    assert prompt == captured["prompt"] == bg._MEMORY_REVIEW_PROMPT


def _drive(parent, *, ids=(DESTINATION,), memory=True, skills=False, veto=False,
           taught_nothing=False, offered=None, **kwargs):
    """Run both review gates and inspect the dispatch policy during the actual fork request."""
    fork = SimpleNamespace(
        model="small-model", provider="openrouter", _memory_enabled=True, _user_profile_enabled=False,
        valid_tool_names=parent.valid_tool_names if offered is None else offered,
        run_conversation=MagicMock(), _session_messages=[], release_clients=MagicMock(),
    )
    admitted = set()

    def request(**_):
        admitted.update(name for name in parent.valid_tool_names if _dispatch_pre_tool_call_hooks(name, {})[0] is None)
        return {"completed": True}

    def hook(name, **_):
        return [{"action": "skip_skills"}] if veto and name == "pre_background_review" else []

    fork.run_conversation.side_effect = request
    with patch.object(bg, "build_cache_parity_fork", return_value=(fork, {}, True)), \
         patch("hermes_cli.plugins.invoke_hook", hook), \
         patch.object(bg, "_user_taught_nothing", return_value=taught_nothing), \
         patch.object(bg, "_track_review_fork"), patch.object(bg, "_record_review_usage_to_parent"):
        target, prompt = bg.spawn_background_review_thread(
            parent, [], review_memory=memory, review_skills=skills, task_cfg={"destinations": list(ids)}, **kwargs)
        target()
    call = fork.run_conversation.call_args
    return prompt, call.kwargs["user_message"] if call else None, admitted


def test_enabled_destination_sits_between_the_prompt_and_the_focus(plugin_manager):
    part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
    media = bg.PreparedReviewMedia([("proof.png", "image/png")], [part], "")
    prompt, message, admitted = _drive(
        _session_agent(), focus="remember my timezone", explicit=True, media=media)
    assert message[1:] == [part]
    review_prompt = message[0]["text"]
    assert review_prompt.startswith(bg._MEMORY_REVIEW_PROMPT)
    assert (review_prompt.index(bg._MEMORY_REVIEW_PROMPT) < review_prompt.index(INSTRUCTIONS)
            < review_prompt.index("remember my timezone"))
    assert DESTINATION in review_prompt and TOOL in admitted
    assert INSTRUCTIONS not in prompt and prompt.endswith("remember my timezone")


def test_destination_is_skipped_when_its_trigger_or_tool_is_absent(plugin_manager):
    for options in ({"memory": False, "skills": True}, {"offered": {"memory"}}):
        prompt, message, admitted = _drive(_session_agent(), **options)
        assert message.startswith(prompt) and INSTRUCTIONS not in message and TOOL not in admitted


def test_the_bridge_alone_cannot_admit_a_tool_outside_either_catalog(plugin_manager):
    parent = _session_agent(valid_tool_names={"memory", "tool_call"})
    for catalogs in (({TOOL}, set()), (set(), {TOOL})):
        with patch("agent.plugin_session_fork._session_deferred_tools", side_effect=catalogs):
            _, message, _ = _drive(parent)
        assert INSTRUCTIONS not in message and TOOL not in message


def test_a_failing_destination_render_reviews_without_it(plugin_manager, monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("renderer broke")

    monkeypatch.setattr(plugins_mod, "render_review_destinations", broken)
    prompt, message, admitted = _drive(_session_agent())
    assert message.startswith(prompt) and INSTRUCTIONS not in message and TOOL not in admitted


@pytest.mark.parametrize("gate", ["veto", "ask_first", "neither"])
def test_destinations_follow_the_scope_left_by_both_review_gates(plugin_manager, gate):
    skills_id, skills_tool = "fixture-playbook.updates", "fixture_playbook_update"
    skills_text = "If a reusable procedure emerged, call fixture_playbook_update once."
    ctx = PluginContext(PluginManifest(name="fixture_playbook", key="fixture_playbook", source="user"),
                        plugin_manager)
    ctx.register_tool(name=skills_tool, toolset="fixture_playbook",
                      schema={"name": skills_tool, "parameters": {"type": "object", "properties": {}}},
                      handler=lambda args, **kwargs: "{}")
    ctx.register_review_destination(skills_id, skills_text, tools=(skills_tool,), on="skills")
    parent = _session_agent(valid_tool_names={TOOL, skills_tool, "memory", "skill_manage"})
    _, message, admitted = _drive(
        parent, ids=(DESTINATION, skills_id), skills=True, veto=gate == "veto",
        ask_first=True, taught_nothing=gate == "ask_first")
    assert message.startswith(bg._COMBINED_REVIEW_PROMPT if gate == "neither" else bg._MEMORY_REVIEW_PROMPT)
    assert message.count(INSTRUCTIONS) == 1 and TOOL in admitted
    assert (skills_text in message) == (skills_tool in admitted) == (gate == "neither")
    if gate == "veto":
        assert "skill_manage" not in admitted


@pytest.mark.parametrize("gate", ["veto", "ask_first"])
def test_skipping_a_short_chat_does_not_render_or_start_a_destination_review(plugin_manager, gate):
    with patch.object(plugins_mod, "render_review_destinations") as render:
        _, message, admitted = _drive(_session_agent(_user_turn_count=2), skills=True,
                                      veto=gate == "veto", ask_first=True, taught_nothing=gate == "ask_first")
    assert message is None and not admitted
    render.assert_not_called()


def _destination_transcript() -> list[dict]:
    return [
        {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": TOOL, "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1",
         "content": json.dumps({"success": True, "message": "Matter updated: reunion dinner"})},
        {"role": "assistant", "tool_calls": [{"id": "c2", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c2", "content": json.dumps({"success": True, "message": "Read 3 lines"})},
    ]


def test_summary_reports_the_destination_tool_message_and_nothing_else():
    for mode in ("on", "verbose"):
        assert bg.summarize_background_review_actions(
            _destination_transcript(), [], notification_mode=mode, extra_notify_tools=frozenset({TOOL}),
        ) == ["Matter updated: reunion dinner"]
    assert bg.summarize_background_review_actions(
        _destination_transcript(), [], notification_mode="off", extra_notify_tools=frozenset({TOOL})) == []
    prior = _destination_transcript()
    assert bg.summarize_background_review_actions(
        prior, prior, extra_notify_tools=frozenset({TOOL})) == []
    # Without the destination enabled the same tool result stays out of the summary.
    assert bg.summarize_background_review_actions(_destination_transcript(), []) == []


def _write_matters_plugin(home):
    plugin = home / "plugins" / "fixture_matters"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: fixture_matters\nversion: '1.0'\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(f"""
import json
from pathlib import Path

def handler(name):
    def record(args, **kwargs):
        with (Path(__file__).parent / "calls").open("a", encoding="utf-8") as log:
            log.write(name + "\\n")
        return json.dumps({{"success": True, "message": "Matter updated via " + name}})
    return record

def register(ctx):
    for name in ({TOOL!r}, "fixture_unlisted"):
        ctx.register_tool(name=name, toolset="fixture_matters",
                          schema={{"name": name, "description": name,
                                  "parameters": {{"type": "object", "properties": {{}}}}}},
                          handler=handler(name))
    ctx.register_review_destination({DESTINATION!r}, {INSTRUCTIONS!r}, tools=({TOOL!r},))
""", encoding="utf-8")
    return plugin / "calls"


@pytest.mark.parametrize("search, enabled", [("auto", True), ("off", True), ("auto", False)])
def test_refine_dispatches_only_the_enabled_destination_and_reports_it(tmp_path, monkeypatch, search, enabled):
    """Exercise the CLI, real fork and dispatch with a local model requesting two tools in one reply."""
    from hermes_cli.cli_commands_mixin import CLICommandsMixin
    from run_agent import AIAgent
    from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall, write_hermes_home

    def call(name):
        return ("tool_call", {"name": name, "arguments": {}}) if search == "auto" else (name, {})

    with FakeLLMServer([ToolCall(*call(TOOL), parallel=[call("fixture_unlisted")]), Text("done")]) as server:
        home = write_hermes_home(tmp_path / "hermes", server.base_url, extra_config=(
            f"tools:\n  tool_search:\n    enabled: '{search}'\n"
            "plugins:\n  enabled: [fixture_matters]\n  isolation: in_process\n"
            "auxiliary:\n  background_review:\n    enabled: true\n    defer: never\n"
            f"    destinations: [{DESTINATION if enabled else ''}]\n"))
        monkeypatch.setenv("HERMES_HOME", str(home))
        calls = _write_matters_plugin(home)
        manager = plugins_mod.get_plugin_manager()
        manager.discover_and_load()
        agent = AIAgent(model="fake-model", provider="custom", base_url=server.base_url, api_key="test",
                        session_id="review-test", quiet_mode=True, skip_context_files=True, platform="cli",
                        enabled_toolsets=["memory", "fixture_matters"])
        summaries = []
        agent.background_review_callback = summaries.append
        try:
            history = [{"role": "user", "content": "We have a reunion dinner on Tuesday."}]
            shell = SimpleNamespace(agent=agent, conversation_history=history)
            before = set(threading.enumerate())
            CLICommandsMixin._handle_refine_command(shell, "/refine Prioritize Tuesday.")
            for thread in set(threading.enumerate()) - before:
                if thread.name == "bg-review":
                    thread.join(timeout=30)
                    assert not thread.is_alive()
            requests = server.main_requests()
            assert len(requests) >= 2
            prompt = requests[0]["messages"][-1]["content"]
            offered = {t["function"]["name"] for t in requests[0]["tools"] if "function" in t}
            assert ("tool_call" in offered) == (search == "auto")
            assert (TOOL in offered) == (search == "off")
            assert (INSTRUCTIONS in prompt) == enabled
            if enabled:
                assert prompt.index(INSTRUCTIONS) < prompt.index("Prioritize Tuesday.")
                if search == "auto":
                    assert "through tool_call" in prompt and f"{TOOL} {{" in prompt
            assert (calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []) == ([TOOL] if enabled else [])
            assert any("Matter updated via " + TOOL in line for line in summaries) == enabled
            assert not any("fixture_unlisted" in line for line in summaries)
        finally:
            agent.release_clients()
            manager.unload()
