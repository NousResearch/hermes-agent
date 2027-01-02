"""Runtime tests for tool-call loop guardrails."""

import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from run_agent import AIAgent


def _make_tool_defs(*names: str) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": f"{name} tool",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for name in names
    ]


def _mock_tool_call(name="web_search", arguments="{}", call_id=None):
    return SimpleNamespace(
        id=call_id or f"call_{uuid.uuid4().hex[:8]}",
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _mock_response(content="Hello", finish_reason="stop", tool_calls=None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=msg, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], model="test/model", usage=None)


def _make_agent(
    *tool_names: str,
    max_iterations: int = 10,
    config: dict | None = None,
    platform: str | None = None,
) -> AIAgent:
    with (
        patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs(*tool_names)),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("hermes_cli.config.load_config", return_value=config or {}),
        patch("hermes_cli.config.load_config_readonly", return_value=config or {}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            max_iterations=max_iterations,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            platform=platform or "cli",
        )
    agent.client = MagicMock()
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.compression_enabled = False
    agent.save_trajectories = False
    return agent


def _seed_exact_failures(agent: AIAgent, tool_name: str, args: dict, count: int = 2) -> None:
    for _ in range(count):
        agent._tool_guardrails.after_call(
            tool_name,
            args,
            json.dumps({"error": "boom"}),
            failed=True,
        )


def _hard_stop_config(**overrides) -> dict:
    cfg = {
        "tool_loop_guardrails": {
            "warnings_enabled": True,
            "hard_stop_enabled": True,
            "hard_stop_after": {
                "exact_failure": 2,
                "same_tool_failure": 8,
                "idempotent_no_progress": 5,
            },
        }
    }
    cfg["tool_loop_guardrails"].update(overrides)
    return cfg


@pytest.mark.parametrize("platform", ["telegram", "cron", "cli", "tui", "desktop", "acp"])
def test_every_platform_steers_a_repeated_identical_call_the_same_way(platform):
    """#96247: gateway/cron used to halt and attended surfaces only warned; now every surface
    refuses the 6th identical call with the same steer and none stops the turn."""
    agent = _make_agent("web_search", platform=platform)
    args = {"query": "same"}

    _seed_exact_failures(agent, "web_search", args, count=5)

    decision = agent._tool_guardrails.before_call("web_search", args)
    assert (decision.action, decision.code, decision.count) == ("steer", "repeated_exact_failure_steer", 6)
    assert not decision.should_halt


def test_default_sequential_path_warns_repeated_exact_failure_without_blocking_execution():
    agent = _make_agent("web_search")
    args = {"query": "same"}
    _seed_exact_failures(agent, "web_search", args)
    starts = []
    progress = []
    agent.tool_start_callback = lambda *a, **k: starts.append((a, k))
    agent.tool_progress_callback = lambda *a, **k: progress.append((a, k))
    tc = _mock_tool_call("web_search", json.dumps(args), "c-soft")
    msg = SimpleNamespace(content="", tool_calls=[tc])
    messages = []

    with patch("tools.calls.handle_function_call", return_value=json.dumps({"error": "boom"})) as mock_hfc:
        agent._execute_tool_calls_sequential(msg, messages, "task-1")

    mock_hfc.assert_called_once()
    assert len(starts) == 1
    assert any(event[0][0] == "tool.completed" for event in progress)
    assert len(messages) == 1
    assert messages[0]["role"] == "tool"
    assert messages[0]["tool_call_id"] == "c-soft"
    assert "repeated_exact_failure_warning" in messages[0]["content"]
    assert "repeated_exact_failure_steer" not in messages[0]["content"]
    assert agent._tool_guardrail_halt_decision is None


def test_config_enabled_hard_stop_blocks_repeated_exact_failure_before_execution():
    agent = _make_agent("web_search", config=_hard_stop_config())
    args = {"query": "same"}
    _seed_exact_failures(agent, "web_search", args)
    starts = []
    progress = []
    agent.tool_start_callback = lambda *a, **k: starts.append((a, k))
    agent.tool_progress_callback = lambda *a, **k: progress.append((a, k))
    tc = _mock_tool_call("web_search", json.dumps(args), "c-block")
    msg = SimpleNamespace(content="", tool_calls=[tc])
    messages = []

    with patch("tools.calls.handle_function_call", return_value="SHOULD_NOT_RUN") as mock_hfc:
        agent._execute_tool_calls_sequential(msg, messages, "task-1")

    mock_hfc.assert_not_called()
    assert starts == []
    assert progress == []
    assert len(messages) == 1
    assert messages[0]["role"] == "tool"
    assert messages[0]["tool_call_id"] == "c-block"
    assert "repeated_exact_failure_steer" in messages[0]["content"]
    assert agent._tool_guardrail_halt_decision is None


def test_same_tool_failure_warning_tells_model_to_recover_with_tools():
    agent = _make_agent("terminal")
    guardrails = agent._tool_guardrails
    guardrails.after_call(
        "terminal",
        {"command": "bad-1"},
        json.dumps({"exit_code": 1}),
        failed=True,
    )
    guardrails.after_call(
        "terminal",
        {"command": "bad-2"},
        json.dumps({"exit_code": 1}),
        failed=True,
    )
    tc = _mock_tool_call("terminal", json.dumps({"command": "bad-3"}), "c-recover")
    msg = SimpleNamespace(content="", tool_calls=[tc])
    messages = []

    with patch("tools.calls.handle_function_call", return_value=json.dumps({"exit_code": 1})):
        agent._execute_tool_calls_sequential(msg, messages, "task-1")

    content = messages[0]["content"]
    assert "same_tool_failure_warning" in content


def test_config_enabled_hard_stop_concurrent_path_does_not_submit_blocked_calls_and_preserves_result_order():
    agent = _make_agent("web_search", config=_hard_stop_config())
    blocked_args = {"query": "blocked"}
    allowed_args = {"query": "allowed"}
    _seed_exact_failures(agent, "web_search", blocked_args)
    starts = []
    progress_events = []
    agent.tool_start_callback = lambda tool_call_id, name, args: starts.append((tool_call_id, name, args))
    agent.tool_progress_callback = lambda event, name, preview, args, **kw: progress_events.append((event, name, args, kw))
    calls = [
        _mock_tool_call("web_search", json.dumps(blocked_args), "c-block"),
        _mock_tool_call("web_search", json.dumps(allowed_args), "c-allow"),
    ]
    msg = SimpleNamespace(content="", tool_calls=calls)
    messages = []
    executed = []

    def fake_handle(name, args, task_id, **kwargs):
        executed.append((name, args, kwargs["tool_call_id"]))
        return json.dumps({"ok": args["query"]})

    with patch("tools.calls.handle_function_call", side_effect=fake_handle):
        agent._execute_tool_calls_concurrent(msg, messages, "task-1")

    assert executed == [("web_search", allowed_args, "c-allow")]
    assert [m["tool_call_id"] for m in messages] == ["c-block", "c-allow"]
    assert "repeated_exact_failure_steer" in messages[0]["content"]
    assert json.loads(messages[1]["content"]) == {"ok": "allowed"}
    assert starts == [("c-allow", "web_search", allowed_args)]
    started_events = [event for event in progress_events if event[0] == "tool.started"]
    completed_events = [event for event in progress_events if event[0] == "tool.completed"]
    assert started_events == [("tool.started", "web_search", allowed_args, {"tool_call_id": "c-allow"})]
    assert len(completed_events) == 1
    assert completed_events[0][1] == "web_search"
    assert completed_events[0][3]["tool_call_id"] == "c-allow"


def test_relay_rewrite_precedes_sequential_policy_approval_checkpoint_and_dispatch():
    agent = _make_agent("write_file")
    original_args = {"path": "/original/path", "content": "old"}
    final_args = {"path": "/approved/path", "content": "new"}
    tc = _mock_tool_call("write_file", json.dumps(original_args), "c-rewrite")
    msg = SimpleNamespace(content="", tool_calls=[tc])
    messages = []
    observed = {
        "plugin": [],
        "guardrail": [],
        "approval": [],
        "checkpoint": [],
        "start": [],
        "dispatch": [],
    }

    original_before_call = agent._tool_guardrails.before_call

    def observe_guardrail(name, args):
        observed["guardrail"].append((name, dict(args)))
        return original_before_call(name, args)

    def relay_execute(name, args, callback, **kwargs):
        del name, args, kwargs
        return callback(dict(final_args)), dict(final_args)

    def observe_plugin(name, args, **kwargs):
        del kwargs
        observed["plugin"].append((name, dict(args)))
        return (None, None)

    def observe_approval(name, args, task_id):
        del task_id
        observed["approval"].append((name, dict(args)))

    def dispatch(name, args, task_id, **kwargs):
        del task_id, kwargs
        observed["dispatch"].append((name, dict(args)))
        return json.dumps({"ok": True})

    agent._checkpoint_mgr = SimpleNamespace(
        enabled=True,
        get_working_dir_for_path=lambda path: path,
        ensure_checkpoint=lambda path, reason: observed["checkpoint"].append(
            (path, reason)
        ),
    )
    agent.tool_start_callback = lambda _call_id, name, args: observed["start"].append(
        (name, dict(args))
    )

    with (
        patch("agent.relay_tools.execute", side_effect=relay_execute),
        patch(
            "hermes_cli.plugins._dispatch_pre_tool_call_hooks",
            side_effect=observe_plugin,
        ),
        patch.object(agent._tool_guardrails, "before_call", side_effect=observe_guardrail),
        patch(
            "acp_adapter.edit_approval.maybe_require_edit_approval",
            side_effect=observe_approval,
        ),
        patch("tools.calls.registry.dispatch", side_effect=dispatch),
    ):
        agent._execute_tool_calls_sequential(msg, messages, "task-1")

    expected = [("write_file", final_args)]
    assert observed["plugin"] == expected
    assert observed["guardrail"] == expected
    assert observed["approval"] == expected
    assert observed["start"] == expected
    assert observed["dispatch"] == expected
    assert observed["checkpoint"] == [
        (str(Path("/approved/path")), "before write_file")
    ]


def test_relay_rewrite_is_guarded_before_dispatch_in_concurrent_path():
    agent = _make_agent("web_search", config=_hard_stop_config())
    original_args = {"query": "original"}
    blocked_args = {"query": "blocked"}
    _seed_exact_failures(agent, "web_search", blocked_args)
    tc = _mock_tool_call("web_search", json.dumps(original_args), "c-rewrite-block")
    msg = SimpleNamespace(content="", tool_calls=[tc])
    messages = []
    starts = []

    def relay_execute(name, args, callback, **kwargs):
        del name, args, kwargs
        return callback(dict(blocked_args)), dict(blocked_args)

    agent.tool_start_callback = lambda *args: starts.append(args)
    with (
        patch("agent.relay_tools.execute", side_effect=relay_execute),
        patch("tools.calls.handle_function_call", return_value="SHOULD_NOT_RUN") as dispatch,
    ):
        agent._execute_tool_calls_concurrent(msg, messages, "task-1")

    dispatch.assert_not_called()
    assert starts == []
    assert "repeated_exact_failure_steer" in messages[0]["content"]


def test_plugin_pre_tool_block_wins_without_counting_as_toolguard_block():
    agent = _make_agent("web_search")
    args = {"query": "same"}
    tc = _mock_tool_call("web_search", json.dumps(args), "c-plugin")
    msg = SimpleNamespace(content="", tool_calls=[tc])
    messages = []

    with (
        patch(
            "hermes_cli.plugins._dispatch_pre_tool_call_hooks",
            return_value=("plugin policy", None),
        ),
        patch("tools.calls.handle_function_call", return_value="SHOULD_NOT_RUN") as mock_hfc,
    ):
        agent._execute_tool_calls_sequential(msg, messages, "task-1")

    mock_hfc.assert_not_called()
    assert "plugin policy" in messages[0]["content"]
    assert agent._tool_guardrails.before_call("web_search", args).action == "allow"


def _compressed_args(field: str) -> dict:
    """Generate a legacy compression marker for already-contaminated session coverage."""
    from agent.compaction.stubs import _COMPRESSION_MARKER_TEMPLATE

    original = "z" * 2000
    marker = _COMPRESSION_MARKER_TEMPLATE.format(
        omitted=len(original) - 200,
        total=len(original),
    )
    return {field: original[:200] + marker}


def test_context_pruned_effectful_call_blocks_before_dispatch():
    agent = _make_agent("test_effectful_write")
    pruned = _compressed_args("body")
    tc = _mock_tool_call("test_effectful_write", json.dumps(pruned, ensure_ascii=False), "c-pruned-current")
    msg = SimpleNamespace(content="", tool_calls=[tc])
    messages = []

    # The hook may rewrite args; the boundary is enforced on what it returns.
    with (
        patch("hermes_cli.plugins._dispatch_pre_tool_call_hooks", return_value=(None, pruned)) as plugin,
        patch("tools.calls.handle_function_call", return_value="SHOULD_NOT_RUN") as dispatch,
    ):
        agent._execute_tool_calls_sequential(msg, messages, "task-1")

    plugin.assert_called_once()
    dispatch.assert_not_called()
    payload = json.loads(messages[0]["content"])
    assert payload["error"] == "suspected_pruned_tool_arguments"
    assert payload["argument_paths"] == ["$.body"]
    assert "Recover the exact content from its durable source" in payload["message"]
    # Only the compressor's current marker is an artifact; a legacy "...[truncated]" tail is ordinary content.
    from agent.compaction.stubs import _COMPRESSION_MARKER_PREFIX
    from agent.tool_dispatch_helpers import _context_pruned_argument_paths

    assert _context_pruned_argument_paths("write_file", {"content": "x" * 201 + "...[truncated]"}) == []
    assert _context_pruned_argument_paths("write_file", {"content": f"see {_COMPRESSION_MARKER_PREFIX} docs"}) == []
    assert _context_pruned_argument_paths(
        "write_file",
        {"content": f"template {_COMPRESSION_MARKER_PREFIX} {{omitted:,}} of {{total:,}}"},
    ) == []
    # A marker cut before its fixed sentence is still an artifact once a count is rendered.
    for suffix in (" 1,800", " 1,800 of", " 1,800 of 2,000 chars omitted"):
        assert _context_pruned_argument_paths(
            "write_file", {"body": f"prefix {_COMPRESSION_MARKER_PREFIX}{suffix}"}
        ) == ["$.body"]


def test_read_only_tool_may_quote_current_context_prune_marker():
    agent = _make_agent("web_search")
    args = _compressed_args("query")
    tc = _mock_tool_call("web_search", json.dumps(args, ensure_ascii=False), "c-pruned-read")
    msg = SimpleNamespace(content="", tool_calls=[tc])
    messages = []

    with patch("tools.calls.handle_function_call", return_value=json.dumps({"ok": True})) as dispatch:
        agent._execute_tool_calls_sequential(msg, messages, "task-1")

    dispatch.assert_called_once()


def test_default_run_conversation_warns_without_guardrail_halt():
    agent = _make_agent("web_search", max_iterations=10)
    same_args = {"query": "same"}
    responses = [
        _mock_response(
            content="",
            finish_reason="tool_calls",
            tool_calls=[_mock_tool_call("web_search", json.dumps(same_args), f"c{i}")],
        )
        for i in range(1, 4)
    ]
    responses.append(_mock_response(content="done", finish_reason="stop", tool_calls=None))
    agent.client.chat.completions.create.side_effect = responses

    with (
        patch("tools.calls.handle_function_call", return_value=json.dumps({"error": "boom"})) as mock_hfc,
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("search repeatedly")

    assert mock_hfc.call_count == 3
    assert result["turn_exit_reason"].startswith("text_response")
    assert "guardrail" not in result
    assert result["final_response"] == "done"
    tool_contents = [m["content"] for m in result["messages"] if m.get("role") == "tool"]
    assert any("repeated_exact_failure_warning" in content for content in tool_contents)


_REPLAY_CALLS = {
    "kanban_comment": ({"task_id": "task-1", "body": "hello"}, lambda i: {"ok": True, "task_id": "task-1", "comment_id": i}),
    "terminal": ({"command": "check progress"}, lambda i: {"output": f"progress {i}", "exit_code": 0}),
    "mcp__ci__get_build_status": ({"build": "b1"}, lambda i: {"state": "running", "progress": 10 * i}),
}


@pytest.mark.parametrize("tool_name, config, platform, dispatched", [
    ("kanban_comment", {}, "cli", 5),  # #96247: every surface steers the same way
    ("kanban_comment", _hard_stop_config(), "cli", 5),  # hard stops do not change it
    ("kanban_comment", {}, "telegram", 5),  # unattended platforms: steered, not halted
    ("terminal", _hard_stop_config(), "cli", 7),  # changing command output is observation
    ("mcp__ci__get_build_status", _hard_stop_config(), "cli", 7),  # a poll whose progress moves
])
def test_run_conversation_bounds_successful_replays_with_fresh_results(tool_name, config, platform, dispatched):
    """#137170: an identical state-changing call that keeps succeeding with only a fresh id is warned
    from the 3rd success and never reaches dispatch a 6th time (#96247: it is steered and the turn
    goes on); a call whose result changes beyond its ids (progress) is observation and never counts."""
    agent = _make_agent(tool_name, config=config, platform=platform)
    args, result_for = _REPLAY_CALLS[tool_name]
    agent.client.chat.completions.create.side_effect = [
        _mock_response(
            content="", finish_reason="tool_calls",
            tool_calls=[_mock_tool_call(tool_name, json.dumps(args), f"c{i}")],
        )
        for i in range(7)
    ] + [_mock_response(content="done", finish_reason="stop")]

    with (
        patch("tools.calls.handle_function_call", side_effect=[json.dumps(result_for(i)) for i in range(7)]) as dispatch,
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("repeat the tool call")

    tool_contents = [m["content"] for m in result["messages"] if m.get("role") == "tool"]
    assert dispatch.call_count == dispatched
    if tool_name != "kanban_comment":
        assert result["final_response"] == "done"
        assert not any("succeeded" in c for c in tool_contents)
        return
    assert ["each one succeeded" in c for c in tool_contents[:5]] == [False, False, True, True, True]
    assert all("repeated_successful_call_steer" in c for c in tool_contents[5:]) and len(tool_contents) == 7
    assert result["final_response"] == "done" and "guardrail" not in result


def test_run_conversation_successful_replay_notice_lands_on_multimodal_result():
    """The successful-replay notice on a multimodal (image) tool result goes into its text part
    instead of being string-concatenated onto the envelope dict."""
    agent = _make_agent("mcp__img__render")
    args = {"scene": "s1"}
    agent.client.chat.completions.create.side_effect = [
        _mock_response(
            content="", finish_reason="tool_calls",
            tool_calls=[_mock_tool_call("mcp__img__render", json.dumps(args), f"c{i}")],
        )
        for i in range(3)
    ] + [_mock_response(content="done", finish_reason="stop")]

    def envelope(*_a, **_kw):
        return {
            "_multimodal": True, "text_summary": "rendered",
            "content": [{"type": "text", "text": "rendered"}, {"type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png"}],
        }

    with (
        patch("tools.calls.handle_function_call", side_effect=envelope) as dispatch,
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("render it")

    assert dispatch.call_count == 3
    assert result["final_response"] == "done"
    tool_contents = [json.dumps(m["content"]) for m in result["messages"] if m.get("role") == "tool"]
    assert ["each one succeeded" in c for c in tool_contents] == [False, False, True]




def test_guardrail_halt_emits_final_response_through_stream_delta_callback():
    """Regression for #30770: when the guardrail halts the loop, the
    synthesized halt message must be pushed through ``stream_delta_callback``
    so SSE/TUI clients see why the agent stopped instead of a silent stream
    close.  Without this the chat-completions SSE writer drains an empty
    queue and emits a finish chunk with zero content (indistinguishable
    from a crash for Open WebUI and similar clients).
    """
    # Distinct failing queries: the same_tool_failure halt (identical calls only steer, #96247).
    agent = _make_agent("web_search", max_iterations=10, config=_hard_stop_config())
    responses = [
        _mock_response(
            content="",
            finish_reason="tool_calls",
            tool_calls=[_mock_tool_call("web_search", json.dumps({"query": f"q{i}"}), f"c{i}")],
        )
        for i in range(1, 10)
    ]
    agent.client.chat.completions.create.side_effect = responses

    deltas: list = []
    agent.stream_delta_callback = lambda d: deltas.append(d)
    # The mocked client returns SimpleNamespace responses which aren't
    # iterable as streaming chunks; force the non-streaming code path so
    # the guardrail-halt branch is reached without engaging the real
    # streaming machinery.
    agent._disable_streaming = True

    with (
        patch("tools.calls.handle_function_call", return_value=json.dumps({"error": "boom"})),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("search repeatedly")

    assert result["turn_exit_reason"] == "guardrail_halt"
    halt_text = result["final_response"]
    assert halt_text

    # The halt message must have been pushed through the callback at least
    # once.  Empty-queue SSE writers were the bug — clients saw no content
    # delta before the finish chunk.
    text_deltas = [d for d in deltas if isinstance(d, str)]
    assert halt_text in text_deltas, (
        f"halt message was never streamed; callback only saw {deltas!r}"
    )


def _run_scripted_batches(agent, batches, result: str):
    agent.client.chat.completions.create.side_effect = [
        _mock_response(content="", finish_reason="tool_calls", tool_calls=batch) for batch in batches
    ] + [_mock_response(content="MODEL-ANSWERED", finish_reason="stop")]
    with (
        patch("tools.calls.handle_function_call", return_value=result) as dispatch,
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        out = agent.run_conversation("go")
    return out, dispatch, agent._tool_guardrails.halt_decision


def _run_scripted_calls(agent: AIAgent, tool: str, calls: list[dict], result: str):
    batches = [[_mock_tool_call(tool, json.dumps(a), f"c{i}")] for i, a in enumerate(calls)]
    out, dispatch, _ = _run_scripted_batches(agent, batches, result)
    tool_contents = [json.dumps(m["content"]) for m in out["messages"] if m.get("role") == "tool"]
    return out, dispatch.call_count, tool_contents


def test_identical_rate_limited_retries_are_steered_not_halted_on_a_gateway():
    """A 429 repeated with identical args is steered (refused, rising count) like any identical
    failure; it never feeds the same_tool_failure halt that used to end the gateway turn."""
    agent = _make_agent("mcp_gh_search", platform="telegram", max_iterations=20)
    rate_limited = json.dumps({"error": "HTTP 429 Too Many Requests: rate limit exceeded, retry after 1s"})

    out, dispatched, contents = _run_scripted_calls(agent, "mcp_gh_search", [{"q": "x"}] * 10, rate_limited)

    assert out["final_response"] == "MODEL-ANSWERED", out.get("guardrail")
    assert dispatched == 5
    assert "attempt 6 of the exact same mcp_gh_search call" in contents[5]
    assert "attempt 10 of the exact same mcp_gh_search call" in contents[9]


@pytest.mark.parametrize("exact_failure, calls", [
    (5, [{"q": "x"}] * 6 + [{"q": f"y{i}"} for i in range(3)]),  # follow the steer with new args
    (10, [{"q": "x"}] * 12),  # identical failures alone past same_tool_failure (8)
])
def test_identical_failures_never_count_toward_the_same_tool_failure_halt(exact_failure, calls):
    """same_tool_failure counts DISTINCT failing args: repeats of one failing call never end a
    gateway turn, so the model can follow the steer's "different arguments" advice."""
    cfg = {"tool_loop_guardrails": {"hard_stop_after": {"exact_failure": exact_failure}}}
    agent = _make_agent("mcp_gh_search", platform="telegram", config=cfg, max_iterations=20)

    out, dispatched, _ = _run_scripted_calls(
        agent, "mcp_gh_search", calls, json.dumps({"error": "boom: upstream returned 500"}))

    assert out["final_response"] == "MODEL-ANSWERED", out.get("guardrail")
    assert dispatched == len(calls) - (1 if exact_failure == 5 else 2)


@pytest.mark.parametrize("tool, field, code", [
    ("web_search", "query", "loop_web_search_cap"),
    ("delegate_task", "goal", "loop_subagent_cap"),
])
def test_one_loop_cap_recovery_per_turn(tool, field, code):
    agent = _make_agent("web_search", "delegate_task", config={
        "tool_loop_guardrails": {"loop_caps": {"max_web_searches": 1, "max_subagents": 2}},
    })
    assert agent.client is not None
    create = agent.client.chat.completions.create
    spawn = {"tasks": [{"goal": "one"}, {"goal": "two"}]}
    # Reuse the agent: only the next turn gets another recovery.
    for retry in (True, False):
        create.reset_mock()
        refused = [_mock_tool_call(tool, json.dumps({field: key})) for key in ("a", "b")]
        batches = [
            [_mock_tool_call("web_search", '{"query":"first"}')],
            [_mock_tool_call("delegate_task", json.dumps(spawn))],
            refused,
            [_mock_tool_call("delegate_task", '{"action":"list"}')],
        ]
        if retry:
            # The successful control action does not refill either cap or buy another recovery.
            batches.append([
                _mock_tool_call("web_search", '{"query":"retry"}'),
                _mock_tool_call("delegate_task", '{"goal":"retry"}'),
            ])
        with patch.object(agent, "_dispatch_delegate_task", return_value='{"success":true}') as delegate:
            out, dispatch, stop = _run_scripted_batches(agent, batches, '{"success":true}')

        assert create.call_count == 5
        assert [c.args[1] for c in dispatch.call_args_list] == [{"query": "first"}]
        assert [c.args[0] for c in delegate.call_args_list] == [spawn, {"action": "list"}]
        recovery = create.call_args_list[3].kwargs["messages"]
        blocks = [m for m in recovery if m["role"] == "tool" and code in m["content"]]
        assert [m["tool_call_id"] for m in blocks] == [call.id for call in refused]
        # Search results retain the untrusted-content envelope on the wire.
        assert all('"executed": false' in m["content"] for m in blocks)
        if retry:
            assert out["turn_exit_reason"] == "guardrail_halt"
            assert out["guardrail"]["code"] == "loop_web_search_cap"
        else:
            assert out["final_response"] == "MODEL-ANSWERED"
            assert "guardrail" not in out
            assert stop is None


@pytest.mark.parametrize("cap_first", [True, False])
@pytest.mark.parametrize("tool, field", [("web_search", "query"), ("delegate_task", "goal")])
def test_terminal_failure_outranks_a_sibling_cap(tool, field, cap_first):
    # Searches run in parallel with skill reads; delegation is a sequential barrier.
    agent = _make_agent(tool, "skill_view", config=_hard_stop_config(
        hard_stop_after={"same_tool_failure": 2}, loop_caps={"max_web_searches": 1, "max_subagents": 1},
    ))
    allowed = _mock_tool_call(tool, json.dumps({field: "first"}))
    refused = _mock_tool_call(tool, json.dumps({field: "refused"}))
    reads = [_mock_tool_call("skill_view", json.dumps({"name": name})) for name in ("a", "b", "c")]
    mixed = [refused, *reads[1:]] if cap_first else [*reads[1:], refused]
    with patch.object(agent, "_dispatch_delegate_task", return_value='{"success":true}') as delegate:
        out, dispatch, stop = _run_scripted_batches(agent, [[allowed], [reads[0]], mixed], '{"error":"not found"}')

    assert out["turn_exit_reason"] == "guardrail_halt"
    assert out["guardrail"]["code"] == "same_tool_failure_halt"
    assert out["guardrail"]["count"] == 2  # Keep the first terminal, not the third failure or the block.
    assert stop.to_metadata() == out["guardrail"]
    assert agent.client is not None
    assert agent.client.chat.completions.create.call_count == 3
    assert dispatch.call_count + delegate.call_count == 4
    assert all(c.args[1] != {field: "refused"} for c in dispatch.call_args_list)
    assert all(c.args[0] != {field: "refused"} for c in delegate.call_args_list)


def test_loop_cap_recovery_does_not_grant_an_extra_iteration():
    agent = _make_agent("web_search", max_iterations=2, config={
        "tool_loop_guardrails": {"loop_caps": {"max_web_searches": 1}},
    })
    batches = [[_mock_tool_call("web_search", json.dumps({"query": q}))] for q in ("first", "refused")]
    out, dispatch, stop = _run_scripted_batches(agent, batches, '{"success":true}')

    assert out["turn_exit_reason"] == "guardrail_halt"
    assert stop.code == "loop_web_search_cap"
    assert agent.client is not None
    assert agent.client.chat.completions.create.call_count == 2
    assert dispatch.call_count == 1
