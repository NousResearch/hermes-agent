"""Runtime tests for tool-call loop guardrails."""

import itertools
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


def test_sequential_after_call_appends_guidance_to_tool_result_without_extra_messages():
    agent = _make_agent("web_search")
    args = {"query": "same"}
    _seed_exact_failures(agent, "web_search", args, count=1)
    tc = _mock_tool_call("web_search", json.dumps(args), "c-warn")
    msg = SimpleNamespace(content="", tool_calls=[tc])
    messages = []

    with patch("tools.calls.handle_function_call", return_value=json.dumps({"error": "boom"})):
        agent._execute_tool_calls_sequential(msg, messages, "task-1")

    assert [m["role"] for m in messages] == ["tool"]
    assert messages[0]["tool_call_id"] == "c-warn"
    assert "repeated_exact_failure_warning" in messages[0]["content"]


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
    from agent.compression_marker import _COMPRESSION_MARKER_TEMPLATE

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
    from agent.compression_marker import _COMPRESSION_MARKER_PREFIX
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


def _run_scripted_calls(agent: AIAgent, tool: str, calls: list[dict], result: str):
    agent.client.chat.completions.create.side_effect = [
        _mock_response(content="", finish_reason="tool_calls",
                       tool_calls=[_mock_tool_call(tool, json.dumps(a), f"c{i}")])
        for i, a in enumerate(calls)
    ] + [_mock_response(content="MODEL-ANSWERED", finish_reason="stop")]
    with (
        patch("tools.calls.handle_function_call", return_value=result) as dispatch,
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        out = agent.run_conversation("go")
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


# ── guardrail-halt wrap-up ────────────────────────────────────────────────
#
# A halt used to end the turn on a fixed "I stopped retrying X" string, which
# discards everything the model actually observed. The wrap-up gives it one
# tool-free call to write the real answer. Two invariants matter as much as
# the behavior: the toolset narrows only at the end of the turn (and never by
# mutating agent.tools), and no synthetic user message is injected.
#
# The stand-in models fail with DISTINCT arguments: an identical failing call
# only steers and never halts the turn (#96247), so the halt these tests need
# is same_tool_failure, lowered to 2 so the third failing call halts.


def _wrapup_config() -> dict:
    return _hard_stop_config(
        hard_stop_after={"exact_failure": 2, "same_tool_failure": 2, "idempotent_no_progress": 5}
    )


def _model_that_loops_until_tools_are_withdrawn(summary: str):
    """Stand-in for a real model: keeps re-issuing the same failing call while
    tools are offered, and can only answer in prose once they are withdrawn.

    Keying off the ``tools`` kwarg (rather than a fixed response list) is the
    point — it ties the wrap-up's observable contract, "no tools offered", to
    the behavior it is supposed to buy, "the model writes the answer".
    """
    counter = {"n": 0}

    def _respond(*_args, **kwargs):
        if not kwargs.get("tools"):
            return _mock_response(content=summary, finish_reason="stop")
        counter["n"] += 1
        return _mock_response(
            content="",
            finish_reason="tool_calls",
            tool_calls=[
                _mock_tool_call("web_search", json.dumps({"query": f"q{counter['n']}"}), f"c{counter['n']}")
            ],
        )

    return _respond


def _run_halting_turn(agent, summary="Here is what I found before I was stopped."):
    agent.client.chat.completions.create.side_effect = (
        _model_that_loops_until_tools_are_withdrawn(summary)
    )
    agent._disable_streaming = True
    with (
        patch("tools.calls.handle_function_call", return_value=json.dumps({"error": "boom"})),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("search repeatedly")
    return result


def test_wrapup_suppresses_tools_for_exactly_one_call():
    """The halt call offers no tools; nothing else in the turn is affected,
    and agent.tools itself is never mutated (a changed toolset would follow
    the conversation into later turns and break the prompt cache)."""
    agent = _make_agent("web_search", max_iterations=10, config=_wrapup_config())
    tools_before = list(agent.tools)

    result = _run_halting_turn(agent)

    sent_tools = [
        kw.get("tools") for _, kw in agent.client.chat.completions.create.call_args_list
    ]
    toolless = [i for i, t in enumerate(sent_tools) if not t]
    assert len(toolless) == 1, f"expected exactly one tool-free call, got {toolless}"
    # ...and it is the last call of the turn.
    assert toolless[0] == len(sent_tools) - 1
    assert agent.tools == tools_before
    assert result["final_response"]


def test_wrapup_injects_no_synthetic_user_message():
    """AGENTS.md message hygiene: no user message may be fabricated mid-loop,
    and roles must never repeat back to back."""
    agent = _make_agent("web_search", max_iterations=10, config=_wrapup_config())

    _run_halting_turn(agent)

    _, last_kwargs = agent.client.chat.completions.create.call_args_list[-1]
    roles = [m["role"] for m in last_kwargs["messages"]]
    # Exactly one user message: the real prompt.
    assert roles.count("user") == 1, roles
    # The wrap-up call is entered straight off tool results.
    assert roles[-1] == "tool", roles[-3:]
    for a, b in itertools.pairwise(roles):
        assert not (a == b == "user"), f"consecutive user messages: {roles}"


def test_wrapup_final_response_is_the_models_summary_not_the_canned_string():
    agent = _make_agent("web_search", max_iterations=10, config=_wrapup_config())

    result = _run_halting_turn(agent, summary="I hit a 404 wall; here are partial results.")

    assert result["final_response"] == "I hit a 404 wall; here are partial results."
    assert "stopped retrying" not in result["final_response"]


def test_wrapup_preserves_guardrail_metadata_on_the_turn_result():
    """The wrap-up clears the live halt attribute so the loop can make the
    final call; the turn result must still report the guardrail."""
    agent = _make_agent("web_search", max_iterations=10, config=_wrapup_config())

    result = _run_halting_turn(agent)

    assert result.get("guardrail"), "guardrail metadata lost through the wrap-up"


def _tail_text(call) -> str:
    content = call[1]["messages"][-1].get("content")
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content)
    return content or ""


def test_wrapup_call_tells_the_model_plainly_that_tools_are_gone():
    """The only other explanation is the synthetic tool result, inside the
    untrusted-tool-result envelope, which models read past. The hint rides the
    outgoing tail only, so the stored transcript (and the cached prefix of the
    next turn) never carries it."""
    from agent.turn_empty_response import GUARDRAIL_WRAPUP_HINT

    agent = _make_agent("web_search", max_iterations=10, config=_wrapup_config())

    result = _run_halting_turn(agent)

    calls = agent.client.chat.completions.create.call_args_list
    assert GUARDRAIL_WRAPUP_HINT in _tail_text(calls[-1])
    assert all(GUARDRAIL_WRAPUP_HINT not in _tail_text(c) for c in calls[:-1])
    stored = json.dumps(result["messages"])
    assert "tool-loop guardrail has ended tool use" not in stored


def test_empty_wrapup_reply_keeps_tools_off_and_repeats_the_wrapup_hint():
    """An empty wrap-up reply (e.g. a tool call written as text and stripped by
    the server) used to re-arm the full toolset behind the generic "continue
    with the task" nudge, so the model re-issued the blocked calls and the turn
    ended on the second halt's canned string anyway."""
    from agent.conversation_loop import _EMPTY_TOOL_RESPONSE_NUDGE
    from agent.turn_empty_response import GUARDRAIL_WRAPUP_HINT

    summary = "Three topics covered; the other three could not be fetched."
    looping = _model_that_loops_until_tools_are_withdrawn(summary)
    toolless_calls = {"n": 0}

    def _respond(*args, **kwargs):
        if not kwargs.get("tools"):
            toolless_calls["n"] += 1
            if toolless_calls["n"] == 1:
                return _mock_response(content="", finish_reason="stop")
        return looping(*args, **kwargs)

    agent = _make_agent("web_search", max_iterations=10, config=_wrapup_config())
    agent.client.chat.completions.create.side_effect = _respond
    agent._disable_streaming = True
    with (
        patch("tools.calls.handle_function_call", return_value=json.dumps({"error": "boom"})),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch.object(agent, "_buffer_diagnostic_status") as diagnostics,
    ):
        result = agent.run_conversation("search repeatedly")

    # The status says what was actually sent, not the generic "nudging to continue".
    statuses = [str(c.args[0]) for c in diagnostics.call_args_list if c.args]
    assert any("guardrail wrap-up" in s for s in statuses), statuses
    assert not any("nudging to continue" in s for s in statuses), statuses

    calls = agent.client.chat.completions.create.call_args_list
    sent_tools = [kw.get("tools") for _, kw in calls]
    first_toolless = next(i for i, t in enumerate(sent_tools) if not t)
    # Once the wrap-up starts, no later call in the turn offers tools.
    assert not any(sent_tools[first_toolless:]), sent_tools
    assert len(calls) - first_toolless == 2, "expected the wrap-up and one retry"
    retry_tail = _tail_text(calls[-1])
    assert GUARDRAIL_WRAPUP_HINT in retry_tail
    assert _EMPTY_TOOL_RESPONSE_NUDGE not in retry_tail
    assert result["final_response"] == summary
    assert result["turn_exit_reason"] != "guardrail_halt"
    assert result.get("guardrail"), "guardrail metadata lost through the retry"


def _always_calls_tools():
    """A model that never stops calling tools, tool-free wrap-up included.

    Unbounded on purpose: a fixed response list would let the turn end by
    running out of seeded responses, which looks identical to the branch the
    test means to pin.
    """
    counter = {"n": 0}

    def _respond(*_args, **_kwargs):
        counter["n"] += 1
        return _mock_response(
            content="",
            finish_reason="tool_calls",
            tool_calls=[
                _mock_tool_call("web_search", json.dumps({"query": f"q{counter['n']}"}), f"c{counter['n']}")
            ],
        )

    return _respond


def test_second_halt_after_wrapup_falls_back_to_canned_response():
    """Only one wrap-up per turn — a model that keeps calling tools through
    the wrap-up gets the bounded canned halt, so the loop still terminates."""
    agent = _make_agent("web_search", max_iterations=10, config=_wrapup_config())
    agent.client.chat.completions.create.side_effect = _always_calls_tools()
    agent._disable_streaming = True
    statuses: list[str] = []
    with (
        patch("tools.calls.handle_function_call", return_value=json.dumps({"error": "boom"})),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
        patch.object(agent, "_emit_status", side_effect=lambda m, *a, **k: statuses.append(str(m))),
    ):
        result = agent.run_conversation("search repeatedly")

    assert result["turn_exit_reason"] == "guardrail_halt"
    assert "stopped retrying" in result["final_response"]
    # Termination came from the second-halt branch, not from exhausting the
    # iteration budget: the halt fired well inside it...
    calls = len(agent.client.chat.completions.create.call_args_list)
    assert calls < agent.max_iterations, calls
    # ...and exactly two halts were recorded — the wrap-up, then the fallback.
    halts = [s for s in statuses if "Tool guardrail halted" in s]
    assert len(halts) == 2, halts
    assert "requesting a final summary" in halts[0]
    assert "requesting a final summary" not in halts[1]


# ── the halt landing on the last budgeted call ────────────────────────────
#
# The wrap-up ``continue``s to the top of the loop, so if the halt lands on
# the last call the loop condition is already false. Without the grace flag
# the turn would fall out of the loop having made neither the wrap-up call
# nor the canned fallback under it, ending with no ``guardrail_halt`` at all.
# (Only the iteration edge is exercised here: build_turn_context rebuilds
# ``iteration_budget`` from ``max_iterations`` every turn, so the budget can
# only run out at or after that same point.)


def _assert_wrapped_up_at_the_edge(agent, result, budget_summary):
    """The summary came from the wrap-up, not from the post-loop
    max-iterations fallback.

    Both end in a tool-free call, so the discriminator has to be which code
    path produced it: ``_handle_max_iterations`` must never run, and its
    signature -- a synthetic user message asking for a summary -- must be
    absent from the request actually sent.
    """
    calls = agent.client.chat.completions.create.call_args_list
    sent_tools = [kw.get("tools") for _, kw in calls]
    assert not sent_tools[-1], "the wrap-up call never happened"
    budget_summary.assert_not_called()
    roles = [m["role"] for m in calls[-1][1]["messages"]]
    assert roles.count("user") == 1, roles
    assert roles[-1] == "tool", roles[-3:]
    assert result["final_response"] == "Partial results before the stop."
    assert result.get("guardrail"), "guardrail metadata lost at the budget edge"


def test_wrapup_still_runs_when_halt_lands_on_the_last_iteration():
    """max_iterations is reached by the halting call itself."""
    # 3 tool-calling iterations is exactly what this config needs to halt.
    agent = _make_agent("web_search", max_iterations=3, config=_wrapup_config())

    with patch.object(agent, "_handle_max_iterations") as budget_summary:
        result = _run_halting_turn(agent, summary="Partial results before the stop.")

    _assert_wrapped_up_at_the_edge(agent, result, budget_summary)


def test_canned_fallback_still_reached_when_halt_lands_on_the_last_iteration():
    """And when the wrap-up call itself halts again at the budget edge, the
    turn still ends on the canned halt rather than an empty response."""
    agent = _make_agent("web_search", max_iterations=3, config=_wrapup_config())
    agent.client.chat.completions.create.side_effect = _always_calls_tools()
    agent._disable_streaming = True
    with (
        patch("tools.calls.handle_function_call", return_value=json.dumps({"error": "boom"})),
        patch.object(agent, "_persist_session"),
        patch.object(agent, "_save_trajectory"),
        patch.object(agent, "_cleanup_task_resources"),
    ):
        result = agent.run_conversation("search repeatedly")

    assert result["turn_exit_reason"] == "guardrail_halt"
    assert "stopped retrying" in result["final_response"]
