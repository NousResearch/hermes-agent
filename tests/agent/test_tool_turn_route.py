"""Tests for ``tool_routes`` temporary mid-turn model routing and shared temp-route helpers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.temp_route import TempRouteSnapshot, _fits_context_window, session_runtime_view
from agent.tool_turn_route import (
    ToolRouteRule,
    after_tool_round,
    begin_turn,
    maybe_fail_open_for_smaller_window,
    on_route_error,
    parse_tool_routes,
    restore_at_turn_end,
    rule_matches_tool,
)
from agent.turn_proactive_prune import route_change_offload
from run_agent import AIAgent
from tests.fakes.fake_llm_provider import Error, FakeLLMServer, Text, ToolCall, write_hermes_home
from tools.registry import registry

_GUI_TOOLSET = "test_tool_route_gui"
_OTHER_TOOLSET = "test_tool_route_other"
_GUI_TOOL = "test_gui_click"
_OTHER_TOOL = "test_plain_read"
_EXIT_TOOL = "test_gui_release"
_BOOM_TOOL = "test_gui_boom"


def _ok_tool(args, **_kwargs):
    return "ok"


def _boom_tool(args, **_kwargs):
    raise RuntimeError("simulated mid-turn crash")


registry.register(
    name=_GUI_TOOL,
    toolset=_GUI_TOOLSET,
    handler=_ok_tool,
    override=True,
    schema={
        "name": _GUI_TOOL,
        "description": "simulated gui tool",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
)
registry.register(
    name=_OTHER_TOOL,
    toolset=_OTHER_TOOLSET,
    handler=_ok_tool,
    override=True,
    schema={
        "name": _OTHER_TOOL,
        "description": "simulated plain tool",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
)
registry.register(
    name=_EXIT_TOOL,
    toolset=_OTHER_TOOLSET,
    handler=_ok_tool,
    override=True,
    schema={
        "name": _EXIT_TOOL,
        "description": "simulated release tool",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
)
registry.register(
    name=_BOOM_TOOL,
    toolset=_GUI_TOOLSET,
    handler=_boom_tool,
    override=True,
    schema={
        "name": _BOOM_TOOL,
        "description": "simulated crashing tool",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
)


def _make_agent(main_url: str, *, status_callback=None, fallback_model=None) -> AIAgent:
    agent = AIAgent(
        model="fake-model",
        provider="custom",
        base_url=main_url,
        api_key="sk-fake-e2e",
        quiet_mode=True,
        skip_context_files=True,
        skip_memory=True,
        enabled_toolsets=[_GUI_TOOLSET, _OTHER_TOOLSET],
        status_callback=status_callback,
        fallback_model=fallback_model,
    )
    agent.reasoning_config = {"enabled": True, "effort": "high"}
    return agent


def _tool_routes_yaml(
    route_url: str,
    *,
    min_calls: int = 2,
    exit_after: int = 3,
    exit_tools: list[str] | None = None,
    reasoning_effort: str | None = "medium",
    context_length: int = 128000,
    extra_routes: str = "",
) -> str:
    effort_line = f"    reasoning_effort: {reasoning_effort}\n" if reasoning_effort is not None else ""
    exit_lines = ""
    if exit_tools:
        exit_lines = "    exit_tools:\n" + "".join(f"      - {t}\n" for t in exit_tools)
    return (
        "tool_routes:\n"
        "  - name: computer_use\n"
        "    enabled: true\n"
        "    provider: custom\n"
        f"    base_url: {route_url}\n"
        "    api_key: sk-fake-route\n"
        "    model: route-model\n"
        f"{effort_line}"
        "    toolsets:\n"
        f"      - {_GUI_TOOLSET}\n"
        "    mcp_servers: []\n"
        "    tools: []\n"
        f"{exit_lines}"
        f"    min_calls: {min_calls}\n"
        f"    exit_after_non_matching_rounds: {exit_after}\n"
        f"{extra_routes}"
        "custom_providers:\n"
        "  - name: route_provider\n"
        f"    base_url: {route_url}\n"
        "    models:\n"
        "      route-model:\n"
        f"        context_length: {context_length}\n"
    )


# ── Matching & Config Parsing ────────────────────────────────────────────────


def test_parse_and_match_dynamic_toolsets_mcp_and_globs():
    rules = parse_tool_routes([
        {
            "name": "disabled_route",
            "enabled": False,
            "provider": "openai-codex",
            "model": "fast-a",
            "tools": ["*"],
        },
        {
            "name": "computer_use",
            "enabled": True,
            "provider": "openai-codex",
            "model": "fast-gui",
            "reasoning_effort": "medium",
            "toolsets": ["browser", _GUI_TOOLSET],
            "mcp_servers": ["demo-desktop", "lab_box"],
            "tools": ["exact_tool", "custom_gui_*"],
            "exit_tools": ["release_session"],
            "min_calls": 2,
            "exit_after_non_matching_rounds": 3,
        },
        {"name": "", "provider": "x", "model": "y"},  # invalid: empty name
        {"name": "missing_model", "provider": "x"},  # invalid: missing model
        "not-a-dict",  # invalid: non-mapping
    ])
    assert [r.name for r in rules] == ["disabled_route", "computer_use"]
    rule = rules[1]
    assert rule.enabled is True
    assert rule.min_calls == 2
    assert rule.exit_after_non_matching_rounds == 3
    # Dynamic built-in toolset resolution (browser + registered test toolset)
    assert rule_matches_tool(rule, "browser_exec")
    assert rule_matches_tool(rule, _GUI_TOOL)
    # MCP slug matching (both hyphenated and sanitized underscore wire prefixes)
    assert rule_matches_tool(rule, "mcp__demo_desktop__click")
    assert rule_matches_tool(rule, "mcp__demo-desktop__screenshot")
    assert rule_matches_tool(rule, "mcp__lab_box__type")
    assert not rule_matches_tool(rule, "mcp__other_server__click")
    # Explicit exact & glob tool names
    assert rule_matches_tool(rule, "exact_tool")
    assert rule_matches_tool(rule, "custom_gui_scroll")
    assert not rule_matches_tool(rule, _OTHER_TOOL)


# ── Hysteresis: min_calls=2 vs min_calls=1 ───────────────────────────────────


@pytest.mark.parametrize("min_calls", [2, 1])
def test_hysteresis_min_calls_and_turn_end_restore(tmp_path: Path, monkeypatch, min_calls: int):
    # Sequence:
    # - min_calls=2: call1(main -> gui), call2(main -> gui -> activates route),
    #                call3(route -> gui), call4(route -> final text — no forced switch-back)
    # - min_calls=1: call1(main -> gui -> activates route),
    #                call2(route -> gui), call3(route -> final text)
    if min_calls == 2:
        main_script = [ToolCall(_GUI_TOOL), ToolCall(_GUI_TOOL), Text("next turn main")]
        route_script = [ToolCall(_GUI_TOOL), Text("route finished")]
    else:
        main_script = [ToolCall(_GUI_TOOL), Text("next turn main")]
        route_script = [ToolCall(_GUI_TOOL), Text("route finished")]

    events: list[tuple[str, str, dict | None]] = []

    def _on_status(kind, text=None, *, payload=None):
        events.append((kind, text, payload))

    with FakeLLMServer(main_script) as main, FakeLLMServer(route_script) as route:
        home = write_hermes_home(
            tmp_path / ".hermes",
            main.base_url,
            extra_config=_tool_routes_yaml(route.base_url, min_calls=min_calls),
        )
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _make_agent(main.base_url, status_callback=_on_status)

        result = agent.run_conversation("drive the gui")
        assert result["final_response"] == "route finished"
        # After turn end, primary model + reasoning effort must be restored and _fallback_activated untouched.
        assert agent.model == "fake-model"
        assert agent.reasoning_config == {"enabled": True, "effort": "high"}
        assert agent._fallback_activated is False
        assert getattr(agent, "_active_temp_route", None) is None

        # Next turn runs cleanly on primary model again.
        second = agent.run_conversation("plain follow up", conversation_history=result["messages"])
        assert second["final_response"] == "next turn main"

        main_models = [r["model"] for r in main.main_requests()]
        route_models = [r["model"] for r in route.main_requests()]
        expected_main_calls = 3 if min_calls == 2 else 2  # +1 for second turn
        assert main_models == ["fake-model"] * expected_main_calls
        assert route_models == ["route-model", "route-model"]
        assert {r["reasoning_effort"] for r in route.main_requests()} == {"medium"}
        assert {r["reasoning_effort"] for r in main.main_requests()} == {"high"}

    route_events = [e for e in events if e[0] == "model_route"]
    assert [e[2]["action"] for e in route_events] == ["activated", "restored"]
    assert all(e[0] != "fallback" for e in events)
    assert route_events[0][2]["kind"] == "tool_route"
    assert route_events[0][2]["route"] == "computer_use"
    assert route_events[0][2]["from"]["model"] == "fake-model"
    assert route_events[0][2]["from"]["reasoning_effort"] == "high"
    assert route_events[0][2]["to"]["model"] == "route-model"
    assert route_events[0][2]["to"]["reasoning_effort"] == "medium"


# ── Sticky single non-matching call & exit_after_non_matching_rounds ─────────


@pytest.mark.parametrize("exit_after", [3, 0])
def test_sticky_non_matching_and_sustained_exit(tmp_path: Path, monkeypatch, exit_after: int):
    # Activate after 1st gui call (min_calls=1), then run 3 non-matching calls:
    # - exit_after=3: non-matching #1 stays sticky on route, #2 stays sticky on route,
    #                 #3 restores primary -> final answer comes from main!
    # - exit_after=0: mid-turn exit disabled -> all 3 non-matching rounds + final answer stay on route!
    if exit_after == 3:
        main_script = [ToolCall(_GUI_TOOL), Text("back on primary")]
        route_script = [ToolCall(_OTHER_TOOL), ToolCall(_OTHER_TOOL), ToolCall(_OTHER_TOOL)]
    else:
        main_script = [ToolCall(_GUI_TOOL)]
        route_script = [ToolCall(_OTHER_TOOL), ToolCall(_OTHER_TOOL), ToolCall(_OTHER_TOOL), Text("stayed on route")]

    with FakeLLMServer(main_script) as main, FakeLLMServer(route_script) as route:
        home = write_hermes_home(
            tmp_path / ".hermes",
            main.base_url,
            extra_config=_tool_routes_yaml(route.base_url, min_calls=1, exit_after=exit_after),
        )
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _make_agent(main.base_url)

        result = agent.run_conversation("mixed tool work")
        if exit_after == 3:
            assert result["final_response"] == "back on primary"
            assert len(main.main_requests()) == 2
            assert len(route.main_requests()) == 3
        else:
            assert result["final_response"] == "stayed on route"
            assert len(main.main_requests()) == 1
            assert len(route.main_requests()) == 4
        assert agent.model == "fake-model"
        assert agent.reasoning_config == {"enabled": True, "effort": "high"}


# ── Explicit exit_tools immediate restore ────────────────────────────────────


def test_exit_tools_restores_primary_immediately(tmp_path: Path, monkeypatch):
    events: list[tuple[str, str, dict | None]] = []

    def _on_status(kind, text=None, *, payload=None):
        events.append((kind, text, payload))

    with FakeLLMServer([ToolCall(_GUI_TOOL), Text("primary final after release")]) as main, \
            FakeLLMServer([ToolCall(_EXIT_TOOL)]) as route:
        home = write_hermes_home(
            tmp_path / ".hermes",
            main.base_url,
            extra_config=_tool_routes_yaml(route.base_url, min_calls=1, exit_tools=[_EXIT_TOOL]),
        )
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _make_agent(main.base_url, status_callback=_on_status)

        result = agent.run_conversation("click then release")
        assert result["final_response"] == "primary final after release"
        assert len(main.main_requests()) == 2
        assert len(route.main_requests()) == 1
        assert agent.model == "fake-model"

    actions = [(e[2]["action"], e[2]["reason"]) for e in events if e[0] == "model_route"]
    assert actions == [("activated", "computer_use"), ("restored", "exit_tool")]


# ── finally: restore on exception / interrupt ────────────────────────────────


def test_finally_restores_primary_on_mid_turn_exception_and_interrupt(tmp_path: Path, monkeypatch):
    with FakeLLMServer([ToolCall(_GUI_TOOL)]) as main, FakeLLMServer([ToolCall(_GUI_TOOL)]) as route:
        home = write_hermes_home(
            tmp_path / ".hermes",
            main.base_url,
            extra_config=_tool_routes_yaml(route.base_url, min_calls=1),
        )
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _make_agent(main.base_url)

        # Simulate an unexpected exception raised from run_tool_round while the route is active.
        orig_execute = agent._execute_tool_calls
        call_num = [0]

        def _explode_on_second(*args, **kwargs):
            call_num[0] += 1
            if call_num[0] == 2:
                assert agent.model == "route-model"
                raise KeyboardInterrupt("simulated interrupt")
            return orig_execute(*args, **kwargs)

        monkeypatch.setattr(agent, "_execute_tool_calls", _explode_on_second)
        with pytest.raises(KeyboardInterrupt):
            agent.run_conversation("interrupt mid-route")

        assert agent.model == "fake-model"
        assert agent.reasoning_config == {"enabled": True, "effort": "high"}
        assert getattr(agent, "_active_temp_route", None) is None
        assert agent._fallback_activated is False


# ── Fail-open on 429 / API error without touching fallback chain ─────────────


def test_fail_open_on_429_without_walking_fallback_chain_or_stranding_flag(tmp_path: Path, monkeypatch):
    events: list[tuple[str, str, dict | None]] = []

    def _on_status(kind, text=None, *, payload=None):
        events.append((kind, text, payload))

    # Main issues gui call #1 -> activates route -> route returns HTTP 429 ->
    # fails open immediately to primary, disables route for rest of turn,
    # primary handles gui call #2 AND final reply cleanly (fallback server never contacted).
    with FakeLLMServer([ToolCall(_GUI_TOOL), ToolCall(_GUI_TOOL), Text("primary recovered")]) as main, \
            FakeLLMServer([Error(status=429, message="rate limit exceeded")]) as route, \
            FakeLLMServer([Text("fallback should never run")]) as fallback:
        home = write_hermes_home(
            tmp_path / ".hermes",
            main.base_url,
            extra_config=_tool_routes_yaml(route.base_url, min_calls=1),
        )
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _make_agent(
            main.base_url,
            status_callback=_on_status,
            fallback_model={
                "provider": "custom",
                "base_url": fallback.base_url,
                "model": "fallback-model",
                "api_key": "sk-fb",
            },
        )

        result = agent.run_conversation("gui task with failing route")
        assert result["final_response"] == "primary recovered"
        assert result["completed"] is True
        # Route tried once, failed open, disabled for remainder of turn (even after 2nd gui call!).
        assert len(route.main_requests()) == 1
        assert len(main.main_requests()) == 3
        # Primary fallback chain was NEVER touched and _fallback_activated was NEVER stranded.
        assert fallback.main_requests() == []
        assert agent._fallback_activated is False
        assert agent._fallback_index == 0
        assert agent.model == "fake-model"
        assert agent.reasoning_config == {"enabled": True, "effort": "high"}

    route_events = [e for e in events if e[0] == "model_route"]
    assert [e[2]["action"] for e in route_events] == ["activated", "failed_open"]
    assert route_events[1][2]["reason"] == "rate_limit"
    assert all(e[0] != "fallback" for e in events)


# ── _fits_context_window() skip when history exceeds target window ───────────


def test_fits_context_window_skips_activation_when_history_too_large(tmp_path: Path, monkeypatch):
    with FakeLLMServer([ToolCall(_GUI_TOOL), Text("stayed on primary")]) as main, \
            FakeLLMServer([Text("should not be called")]) as route:
        home = write_hermes_home(
            tmp_path / ".hermes",
            main.base_url,
            extra_config=_tool_routes_yaml(route.base_url, min_calls=1, context_length=500),
        )
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _make_agent(main.base_url)

        big_prompt = "context filler " * 400
        result = agent.run_conversation(big_prompt)
        assert result["final_response"] == "stayed on primary"
        assert route.main_requests() == []
        assert len(main.main_requests()) == 2
        assert agent.model == "fake-model"


# ── Smaller-window compaction guard fails open instead of compacting ─────────


def test_smaller_window_compaction_guard_fails_open_instead_of_compacting(tmp_path: Path, monkeypatch):
    events: list[tuple[str, str, dict | None]] = []

    def _on_status(kind, text=None, *, payload=None):
        events.append((kind, text, payload))

    with FakeLLMServer([]) as main, FakeLLMServer([]) as route:
        home = write_hermes_home(
            tmp_path / ".hermes",
            main.base_url,
            extra_config=_tool_routes_yaml(route.base_url, min_calls=1, context_length=128000),
        )
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _make_agent(main.base_url, status_callback=_on_status)
        agent.compression_enabled = True
        agent.context_compressor.context_length = 200_000
        agent.context_compressor.threshold_tokens = 160_000

        begin_turn(agent)
        msgs = [{"role": "user", "content": "start"}]
        assert after_tool_round(agent, [_GUI_TOOL], msgs, system_prompt="sys") == "activated"
        assert agent.model == "route-model"

        # Simulate active tool route having a smaller threshold than primary.
        agent.context_compressor.context_length = 32_000
        agent.context_compressor.threshold_tokens = 25_000
        agent.context_compressor.last_prompt_tokens = 40_000  # > 25k (route), < 160k (primary)

        compress_spy = MagicMock(side_effect=AssertionError("compaction must not run"))
        monkeypatch.setattr(agent, "_compress_context", compress_spy)

        failed_open = maybe_fail_open_for_smaller_window(agent, messages=msgs, active_system_prompt="sys")
        assert failed_open is True
        assert agent.model == "fake-model"
        assert agent.context_compressor.context_length == 200_000
        assert not agent.context_compressor.should_compress(40_000)
        assert agent._fallback_activated is False
        assert compress_spy.call_count == 0
        # Route is disabled for rest of turn so another gui call won't immediately reactivate it.
        assert after_tool_round(agent, [_GUI_TOOL], msgs, system_prompt="sys") is None
        assert agent.model == "fake-model"

    assert [e[2]["action"] for e in events if e[0] == "model_route"] == ["activated", "failed_open"]
    assert [e[2]["reason"] for e in events if e[0] == "model_route"] == ["computer_use", "context_window"]


# ── route_change_offload suppression while preserve_primary_cache is set ─────


def test_route_change_offload_suppressed_entering_and_exiting_temp_route(monkeypatch):
    prune_calls = []

    def _fake_prune(*args, **kwargs):
        prune_calls.append((args, kwargs))
        return [{"role": "user", "content": "pruned"}]

    monkeypatch.setattr("agent.turn_preflight._proactive_tool_result_prune", _fake_prune)
    monkeypatch.setattr(
        "agent.turn_proactive_prune.cache_window",
        lambda _agent: SimpleNamespace(reason="route_changed"),
    )

    msgs = [{"role": "user", "content": "hello"}, {"role": "tool", "content": "x" * 1000}]
    agent = SimpleNamespace(
        compression_enabled=True,
        context_compressor=MagicMock(),
        provider="openai-codex",
        model="route-model",
        base_url="https://example.invalid/v1",
        _prompt_cache_clock=object(),
        _route_offload_checked=None,
        _active_temp_route=TempRouteSnapshot(
            kind="tool_route",
            name="computer_use",
            reasoning_config={"enabled": True, "effort": "high"},
            preserve_primary_cache=True,
        ),
        _suppress_next_route_change_offload=False,
    )

    # 1. While active on a preserve_primary_cache temporary route: suppressed.
    verdict = route_change_offload(
        agent,
        messages=msgs,
        current_turn_user_idx=0,
        active_system_prompt="sys",
        effective_task_id="t1",
    )
    assert verdict.messages is msgs
    assert prune_calls == []

    # 2. Immediately after exiting a preserve_primary_cache temporary route: suppressed once.
    agent._active_temp_route = None
    agent._suppress_next_route_change_offload = True
    verdict_exit = route_change_offload(
        agent,
        messages=msgs,
        current_turn_user_idx=0,
        active_system_prompt="sys",
        effective_task_id="t1",
    )
    assert verdict_exit.messages is msgs
    assert prune_calls == []
    assert agent._suppress_next_route_change_offload is False


# ── session_runtime_view() invariance during active tool route ───────────────


def test_session_runtime_view_reports_primary_during_active_tool_route(tmp_path: Path, monkeypatch):
    from tui_gateway.server import _runtime_model_config, _session_info

    with FakeLLMServer([]) as main, FakeLLMServer([]) as route:
        home = write_hermes_home(
            tmp_path / ".hermes",
            main.base_url,
            extra_config=_tool_routes_yaml(route.base_url, min_calls=1, reasoning_effort="low"),
        )
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _make_agent(main.base_url)

        begin_turn(agent)
        assert after_tool_round(agent, [_GUI_TOOL], [{"role": "user", "content": "hi"}], system_prompt="sys") == "activated"
        try:
            assert agent.model == "route-model"
            assert agent.reasoning_config == {"enabled": True, "effort": "low"}

            view = session_runtime_view(agent)
            assert view.model == "fake-model"
            assert view.reasoning_config == {"enabled": True, "effort": "high"}

            info = _session_info(agent, {})
            persisted = _runtime_model_config(agent)
            assert (info["model"], info["reasoning_effort"]) == ("fake-model", "high")
            assert persisted["model"] == "fake-model"
            assert persisted["reasoning_config"] == {"enabled": True, "effort": "high"}
        finally:
            restore_at_turn_end(agent)

        assert agent.model == "fake-model"
        assert _session_info(agent, {})["reasoning_effort"] == "high"


# ── Cross-provider Anthropic <-> Codex message assembly compatibility ────────


def test_cross_provider_anthropic_and_codex_message_assembly():
    from agent.anthropic_message_convert import convert_messages_to_anthropic
    from agent.codex_responses_adapter import _chat_messages_to_responses_input

    mid_turn_messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Open the settings dialog and click save."},
        {
            "role": "assistant",
            "content": "Clicking settings now.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": _GUI_TOOL, "arguments": '{"action": "click", "x": 10, "y": 20}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": _GUI_TOOL, "content": '{"ok": true}'},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": _GUI_TOOL, "arguments": '{"action": "screenshot"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_2", "name": _GUI_TOOL, "content": "screenshot captured"},
    ]

    # Anthropic Messages API conversion (e.g. primary model on Anthropic)
    anth_system, anth_msgs = convert_messages_to_anthropic(mid_turn_messages)
    assert isinstance(anth_system, (str, list)) and anth_system
    assert [m["role"] for m in anth_msgs] == ["user", "assistant", "user", "assistant", "user"]
    assert any(
        isinstance(b, dict) and b.get("type") == "tool_use" and b.get("id") == "call_1"
        for b in anth_msgs[1]["content"]
    )
    assert any(
        isinstance(b, dict) and b.get("type") == "tool_result" and b.get("tool_use_id") == "call_1"
        for b in anth_msgs[2]["content"]
    )

    # Codex Responses API conversion (e.g. tool_route model on openai-codex)
    codex_items = _chat_messages_to_responses_input(mid_turn_messages)
    item_types = [item.get("type") for item in codex_items if isinstance(item, dict)]
    assert "function_call" in item_types
    assert "function_call_output" in item_types
    call_ids = {item.get("call_id") for item in codex_items if item.get("type") == "function_call"}
    output_ids = {item.get("call_id") for item in codex_items if item.get("type") == "function_call_output"}
    assert {"call_1", "call_2"}.issubset(call_ids)
    assert {"call_1", "call_2"}.issubset(output_ids)


# ── Gateway callback forwarding (tui_gateway/agent_callbacks.py) ─────────────


def test_tui_gateway_forwards_model_route_status_payload(monkeypatch):
    from tui_gateway import server

    emitted: list[tuple[str, str, dict]] = []
    monkeypatch.setattr(server, "_emit", lambda event_type, sid, payload: emitted.append((event_type, sid, payload)))

    cbs = server._agent_cbs("sid-route-test")
    route_payload = {
        "kind": "tool_route",
        "route": "computer_use",
        "action": "activated",
        "from": {"provider": "anthropic", "model": "claude-opus-5-5", "reasoning_effort": "high"},
        "to": {"provider": "openai-codex", "model": "gpt-6.1-terra", "reasoning_effort": "medium"},
        "reason": "computer_use",
    }
    cbs["status_callback"]("model_route", "Switched to gpt-6.1-terra (medium) for computer_use", payload=route_payload)

    assert len(emitted) == 1
    event_type, sid, frame = emitted[0]
    assert event_type == "status.update"
    assert sid == "sid-route-test"
    assert frame["kind"] == "model_route"
    assert frame["text"] == "Switched to gpt-6.1-terra (medium) for computer_use"
    assert frame["payload"] == route_payload


def test_legacy_two_arg_status_callback_compatible(tmp_path: Path, monkeypatch):
    seen: list[tuple[str, str]] = []

    def _legacy_cb(kind, text):
        seen.append((kind, text))

    with FakeLLMServer([ToolCall(_GUI_TOOL)]) as main, FakeLLMServer([Text("done")]) as route:
        home = write_hermes_home(
            tmp_path / ".hermes",
            main.base_url,
            extra_config=_tool_routes_yaml(route.base_url, min_calls=1),
        )
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _make_agent(main.base_url, status_callback=_legacy_cb)
        result = agent.run_conversation("legacy callback test")
        assert result["final_response"] == "done"

    assert [k for k, _ in seen] == ["model_route", "model_route"]


def test_executed_tool_names_unwraps_deferred_tool_call_bridge():
    from agent.turn_tool_round import _executed_tool_names

    single = SimpleNamespace(
        function=SimpleNamespace(
            name="tool_call",
            arguments='{"name": "mcp__demo_desktop__click", "arguments": {"x": 1}}',
        )
    )
    batched = SimpleNamespace(
        function=SimpleNamespace(
            name="tool_call",
            arguments='{"calls": [{"name": "mcp__demo_desktop__type", "arguments": {}}, {"name": "browser_exec", "arguments": {}}]}',
        )
    )
    direct = SimpleNamespace(function=SimpleNamespace(name="read_file", arguments="{}"))
    assert _executed_tool_names([single, batched, direct]) == [
        "mcp__demo_desktop__click",
        "mcp__demo_desktop__type",
        "browser_exec",
        "read_file",
    ]


# ── Read-only tool scope discovery (hermes_cli/inventory.py) ─────────────────


def test_list_tool_route_scopes_returns_names_and_enabled_only_with_zero_secrets():
    from hermes_cli.inventory import list_tool_route_scopes

    cfg = {
        "agent": {"disabled_toolsets": ["browser"]},
        "mcp_servers": {
            "demo_desktop": {
                "url": "https://secret-internal.example/mcp",
                "headers": {"Authorization": "Bearer super-secret-token"},
                "env": {"API_SECRET": "do-not-leak"},
                "command": "/usr/local/bin/server",
                "args": ["--token", "abc123"],
                "enabled": True,
            },
            "paused_server": {
                "url": "https://other.example/mcp",
                "enabled": False,
            },
            "legacy_disabled": {
                "command": "npx",
                "disabled": True,
            },
        },
    }

    scopes = list_tool_route_scopes(cfg)
    assert set(scopes.keys()) == {"toolsets", "mcp_servers"}

    for item in scopes["toolsets"]:
        assert set(item.keys()) == {"name", "enabled"}
        assert isinstance(item["name"], str)
        assert isinstance(item["enabled"], bool)
    ts_map = {item["name"]: item["enabled"] for item in scopes["toolsets"]}
    assert ts_map.get("browser") is False
    assert ts_map.get("computer_use") is True

    assert scopes["mcp_servers"] == [
        {"name": "demo_desktop", "enabled": True},
        {"name": "legacy_disabled", "enabled": False},
        {"name": "paused_server", "enabled": False},
    ]
    serialized = str(scopes)
    for secret in ("super-secret-token", "do-not-leak", "secret-internal.example", "abc123", "Authorization"):
        assert secret not in serialized
