"""Exercise registration and the native reducers, not an SDK copy of their logic."""

from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import ExitStack
from functools import partial
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock, patch

import pytest

from hermes_cli import lifecycle, plugins as p
from hermes_sdk import hooks as h
from tests.sdk.test_sdk_hooks import QUEUED, Live, cases, fixtures


@pytest.fixture
def manager(monkeypatch):
    manager = p.PluginManager()
    manager._discovered = True  # never scan installed plugins
    monkeypatch.setattr(p, "get_plugin_manager", lambda: manager)
    return manager


@pytest.fixture
def bind(manager):
    ctx = p.PluginContext(p.PluginManifest(name="sdk-hook-fixture"), manager)
    with ExitStack() as stack:

        def register(name, fn, *, legacy=False, held=False, active=None):
            callback = fn if legacy else h.adapt(name, fn, active=active)
            handle = ctx.register_hook(name, callback, hold_stream=held)
            stack.callback(handle.dispose)
            return handle

        yield register


@pytest.fixture
def action(bind):
    def register(name, result, **kwargs):
        return bind(name, lambda e: result, **kwargs)

    return register


@pytest.mark.parametrize("name", fixtures())
def test_manager_dispatch_and_disposal(name, manager, bind):
    expected, data = fixtures()[name]
    result, legacy = cases().get(name, (None, None))
    received = []

    def record(event):
        received.append(type(event).__name__)
        return result

    lease = bind(name, record)
    if name in {"pre_gateway_dispatch", "post_gateway_admission"}:
        actual = asyncio.run(manager.ainvoke_hook(name, **data))
    else:
        actual = manager.invoke_hook(name, **data)
    assert received == [expected]
    assert actual == ([] if legacy is None else [legacy])
    lease.dispose()
    assert not manager.has_hook(name)


@pytest.mark.parametrize("name", sorted(QUEUED))
def test_native_queue_delivers_frozen_event(name, bind):
    from agent.plugin_stream_hooks import (
        enqueue_plugin_stream_hook,
        shutdown_plugin_stream_hook_dispatcher,
    )

    ready = threading.Event()
    received = []

    def record(event):
        received.append(type(event).__name__)
        ready.set()

    expected, data = fixtures()[name]
    bind(name, record)
    try:
        assert enqueue_plugin_stream_hook(name, **data)
        assert ready.wait(5)
        assert received == [expected]
    finally:
        shutdown_plugin_stream_hook_dispatcher()


def test_policy_snapshot_and_shallow_patch_precedence(bind, action):
    # Mixed neighbors: earlier legacy mutation visible at B, later mutation not visible.
    entries = []

    def first(args):
        args["nested"]["n"] = 2
        entries.append("first")
        return {"action": "modify", "args": {"one": 1, "nested": {"a": 1}}}

    def middle(e):
        entries.append(e)
        return h.ModifyArgs({"two": 2, "nested": {"b": 2}})

    def last(args):
        entries.append("last")
        args["nested"]["n"] = 3
        return {"action": "modify", "args": {"late": True}}

    name = "pre_tool_call"
    bind(name, first, legacy=True)
    bind(name, middle)
    action(name, h.RequestApproval("ask", " rule "))
    action(name, h.ToolBlock(" "))
    bind(name, last, legacy=True)
    args = {"nested": {"n": 1}}
    block, effective = p._dispatch_pre_tool_call_hooks("report", args)
    assert block == " " and effective == {"one": 1, "two": 2, "nested": {"b": 2}}
    assert len(entries) == 3 and entries[0] == "first" and entries[-1] == "last"
    assert entries[1].args == {"nested": {"n": 2}} and args["nested"]["n"] == 3


def test_approval_requests_are_not_grants(action):
    name = "pre_tool_call"
    action(name, h.RequestApproval("ask", " rule "))
    action(name, h.RequestApproval("later", "other"))
    directive = p._get_pre_tool_call_directive_details("report", {})
    assert (directive.action, directive.message, directive.rule_key) == (
        "approve",
        "ask",
        "rule",
    )
    with patch(
        "approval.gate.request_tool_approval",
        return_value={"approved": False, "message": "denied"},
    ) as gate:
        assert p._dispatch_pre_tool_call_hooks("report", {}) == ("denied", None)
        gate.assert_called_once_with("report", "ask", rule_key="rule")


@pytest.mark.parametrize("invalid", [True, False])
def test_bad_or_expired_policy_fails_closed(action, invalid):
    action(
        "pre_tool_call",
        {"action": "allow"} if invalid else None,
        active=lambda: invalid,
    )
    block = p.get_pre_tool_call_block_message("report", {})
    assert block and "sdk-hook-fixture" in block


def test_tool_result_first_string_and_veto_no_execution(bind, action):
    from tools import calls

    # Real direct tool route with only the final execution sink substituted.
    sequence = []
    bind("on_tool_start", sequence.append)
    bind("post_tool_call", sequence.append)
    action("transform_tool_result", h.ReplaceResult(""))
    action("transform_tool_result", h.ReplaceResult("late"))
    with patch.object(calls, "_execute_tool", return_value="original") as sink:
        assert calls.handle_function_call("sdk_fixture", {}, tool_call_id="a") == ""
        assert (
            len(sequence) == 2
            and type(sequence[0]) is h.ToolStarted
            and type(sequence[1]) is h.ToolFinished
        )
        assert (
            sequence[0].tool_name == "sdk_fixture" and sequence[1].result == "original"
        )
        action("pre_tool_call", h.ToolBlock("veto"))
        result = calls.handle_function_call("sdk_fixture", {}, tool_call_id="b")
        assert "veto" in result and len(sequence) == 3
        assert type(sequence[-1]) is h.ToolFinished and sequence[-1].status == "blocked"
        assert sequence[-1].tool_call_id == "b" and sink.call_count == 1


def test_terminal_output_empty_wins(action):
    from tools.terminal_tool_result import _apply_output_transform_hook

    action("transform_terminal_output", h.ReplaceOutput(""))
    action("transform_terminal_output", h.ReplaceOutput("late"))
    assert _apply_output_transform_hook("fixture", "original", 0, "task", "local") == ""


def test_interrupted_cleanup_is_distinct(bind):
    from hermes_cli.cli_shutdown import _invoke_interrupted_session_end

    agent = NS(session_id="s", platform="cli", model="model")
    ends = []
    bind("on_session_end", ends.append)
    lifecycle.invoke_hook("on_session_end", **fixtures()["on_session_end"][1])
    _invoke_interrupted_session_end(agent, "other", "interrupt")
    assert [type(e) for e in ends] == [h.TurnEnded, h.InterruptedCleanup]
    assert ends[0].session_id == "s" and ends[1].session_id == "other"
    assert ends[1].reason == "interrupt" and ends[1].turn_id is None


def test_pre_llm_context_order_and_block_trimming(bind, action):
    from agent.turn_context import _collect_pre_llm_call_context

    agent = NS(session_id="s", platform="cli", model="model")
    bind("pre_llm_call", lambda user_message: "A", legacy=True)
    action("pre_llm_call", h.AddContext("B"))
    action("pre_llm_call", h.BlockTurn(" "))
    action("pre_llm_call", h.BlockTurn(" veto "))
    blocks = []
    context = _collect_pre_llm_call_context(
        agent,
        effective_task_id="task",
        turn_id="turn",
        original_user_message="text",
        messages=[],
        conversation_history=[],
        blocks=blocks,
    )
    assert context == "A\n\nB" and blocks == ["veto"], (context, blocks)


def test_pre_verify_first_nonblank(action):
    action("pre_verify", h.ContinueTurn("   "))
    action("pre_verify", h.ContinueTurn(" more "))
    action("pre_verify", h.ContinueTurn("later"))
    assert p.get_pre_verify_continue_message() == "more"


def test_session_finalize_collects_all_nonblank_notices(bind, action):
    action("on_session_finalize", h.Notice(" A "))
    action("on_session_finalize", h.Notice(" "))
    bind("on_session_finalize", lambda: "B", legacy=True)
    action("on_session_finalize", h.Notice("C"))
    assert lifecycle.session_end_messages(
        lifecycle.finalize_session(platform="cli")
    ) == ["A", "B", "C"]


def test_cli_command_only_observes(bind):
    events = []
    bind("pre_command", lambda: {"action": "block", "message": "legacy"}, legacy=True)
    bind("pre_command", events.append)
    assert (
        p.fire_pre_command_hook(
            surface="cli", command="help", alias_used="h", args_raw=""
        )
        is None
    )
    assert events[0].command == "help"


def test_command_observer_and_handled_short_circuit(bind, action):
    kwargs = dict(surface="gateway", command="help", alias_used="help", args_raw="")
    bind("pre_command", lambda: None, legacy=True)
    action("pre_command", h.Allow())
    assert p.fire_pre_command_hook(**kwargs) is None
    bind("pre_command", lambda: {"action": "handled", "message": "ready"}, legacy=True)
    action("pre_command", h.Block("late"))
    assert p.fire_pre_command_hook(**kwargs) == {"action": "handled", "response": "ready"}


def test_command_first_veto_wins_over_rewrites(bind):
    for result in (None, {"action": "allow"}, {"action": "rewrite", "args_raw": "new"},
                   {"action": "deny", "message": 42}, {"action": "block", "message": "late"}):
        bind("pre_command", lambda result=result: result, legacy=True)
    assert p.fire_pre_command_hook(
        surface="gateway", command="help", alias_used="help", args_raw=""
    ) == {"action": "block", "message": "42"}


@pytest.fixture
def user_hooks(tmp_path, monkeypatch):
    from gateway import hooks

    folder = tmp_path / "hooks" / "legacy"
    folder.mkdir(parents=True)
    monkeypatch.setattr(hooks, "HOOKS_DIR", folder.parent)
    (folder / "HOOK.yaml").write_text(
        'events: ["command:*", "gateway:startup"]', encoding="utf-8"
    )
    (folder / "handler.py").write_text(
        """def handle(name, ctx):
    handle.seen.append((name, ctx))
    if ctx.get("raw_args") == "deny":
        return {"decision": "deny", "message": "user veto"}
handle.seen = []
""", encoding="utf-8",
    )
    registry = hooks.HookRegistry()
    registry.discover_and_load()
    return registry, vars(registry._handlers["command:*"][0])["seen"]


@pytest.mark.parametrize("failed", [False, True])
def test_startup_delivers_both_buses(manager, bind, user_hooks, failed):
    from gateway.config import Platform
    from gateway.run_startup import GatewayStartupMixin

    registry, seen = user_hooks
    events = []
    bind("on_gateway_startup", events.append)
    runner = Mock(hooks=registry, adapters={Platform.TELEGRAM: object()},
                  _ensure_hosted_room_worker=AsyncMock(), _send_update_notification=AsyncMock(return_value=True))
    if failed:
        manager.invoke_hook = Mock(side_effect=RuntimeError("unavailable"))
    with patch("gateway.run_heartbeat_restore.restore_heartbeat_watches", new_callable=AsyncMock), \
         patch("gateway.channel_directory.build_channel_directory", new_callable=AsyncMock, return_value={}):
        asyncio.run(GatewayStartupMixin._start_post_connect_services(runner, 1))
    assert seen == [("gateway:startup", {"platforms": ["telegram"]})]
    runner._send_update_notification.assert_awaited_once()
    if not failed:
        assert len(events) == 1 and isinstance(events[0], h.GatewayStarted)
        assert events[0].platforms == ("telegram",)


@pytest.mark.parametrize("result,reply,text,user_event", [
    (None, None, "/status old", "command:status"),
    (h.Allow(), None, "/status old", "command:status"),
    (h.Block("stop"), "stop", "/status old", None),
    (h.CommandHandled("done"), "done", "/status old", None),
    (h.CommandRewrite(args_raw=""), None, "/status", "command:status"),
    (h.CommandRewrite(command="/reset"), None, "/reset old", "command:new"),
    (h.CommandRewrite("deny", "help"), "user veto", "/help deny", "command:help"),
])
def test_gateway_command_decisions(inbound, bind, action, user_hooks, result, reply, text, user_event):
    from gateway.run_inbound import GatewayInboundMixin

    class Runner(GatewayInboundMixin):
        hooks = user_hooks[0]
        _slash_access_reply = AsyncMock(return_value=None)
        _intake_adapter_for = Mock(return_value=None)

    runner = Runner()
    _, seen = user_hooks
    event, source = inbound
    event.text = "/status old"
    observed = []
    bind("pre_command", observed.append)
    action("pre_command", result)
    handled, response, command, canonical = asyncio.run(runner._hm_resolve_command(event, source, "key"))
    assert (handled, response, event.text) == (reply is not None, reply, text)
    assert [item.args_raw for item in observed] == ["old"]
    assert [name for name, ctx in seen] == ([user_event] if user_event else [])
    if user_event:
        ctx = seen[0][1]
        assert ctx["args"] == ctx["raw_args"] == event.get_command_args()
        assert ctx["raw_command"] == event.get_command()
        if not handled:
            assert (command, canonical) == (event.get_command(), ctx["command"])
        runner._slash_access_reply.assert_awaited_with(source, ctx["command"], ctx["raw_args"])


def test_held_output_distinguishes_decline_failure_and_winner(bind, action, manager):
    from agent import turn_finalizer as finalizer

    agent = NS(session_id="s", platform="cli", model="model")
    log = logging.getLogger(__name__)
    name = "transform_llm_output"

    def transform(turn):
        agent._held_transforms = manager.held_transforms()
        agent._hold_stream = bool(agent._held_transforms)
        return finalizer.apply_llm_output_transform(
            agent, "original", turn_id=turn, logger=log
        )[0]

    bind(name, lambda: "", legacy=True)
    assert transform("empty") == "original"
    space = action(name, h.ReplaceReply(" "))
    assert transform("space") == " "
    space.dispose()
    action(name, None, held=True)
    assert transform("held-clean") == "original"

    def broken(e):
        raise RuntimeError("intentional fixture failure")

    bind(name, broken)
    assert transform("held-failed") == finalizer.HELD_TRANSFORM_FAILED_REPLY
    action(name, h.ReplaceReply("winner"))
    assert transform("held-success") == "winner"


def test_held_snapshot_obeys_revocation_even_after_disposal(manager, action):
    active = True
    lease = action(
        "transform_llm_output", h.ReplaceReply("safe"), held=True, active=lambda: active
    )
    snapshot = manager.held_transforms()
    lease.dispose()
    assert not manager.held_transforms()
    assert manager.run_held_transforms(snapshot, response_text="original") == (
        "safe",
        False,
    )
    active = False
    assert manager.run_held_transforms(snapshot, response_text="original") == (
        None,
        True,
    )


def test_error_classifier_enum_hints_and_first_winner(action, caplog):
    from agent.error_classifier import FailoverReason

    name = "transform_api_error_classification"
    assert {r.value for r in h.FailoverReason} == {r.value for r in FailoverReason}
    action(
        name,
        h.Classification(
            h.FailoverReason.timeout,
            retryable=False,
            message=" x ",
            error_context={"n": 0},
        ),
    )
    action(name, h.Classification(h.FailoverReason.unknown))
    assert p.get_plugin_error_classification(error=Exception()) == {
        "reason": FailoverReason.timeout,
        "retryable": False,
        "message": "x",
        "error_context": {"n": 0},
    }
    assert "skipped 1 valid classification" in caplog.text


def test_transcription_last_writer_per_field(action):
    from speech.transcription.command import _apply_pre_transcription_hook

    name = "pre_transcription"
    action(name, h.TranscriptionOverrides(model="a", language="en", prompt="hi"))
    action(name, h.TranscriptionOverrides(model="", language=""))
    assert _apply_pre_transcription_hook(
        file_path="unused",
        provider="fake",
        model=None,
        language=None,
        prompt=None,
        source=None,
    ) == ("", None, "hi")
    action(name, h.TranscriptionOverrides(prompt="", language="fr"))
    assert _apply_pre_transcription_hook(
        file_path="unused",
        provider="fake",
        model=None,
        language=None,
        prompt="configured",
        source=None,
    ) == ("", "fr", None)


@pytest.fixture
def inbound():
    from gateway.config import Platform
    from gateway.platforms.event import MessageEvent
    from gateway.session import SessionSource

    src = SessionSource(platform=Platform.LOCAL, chat_id="room")
    event = MessageEvent(
        text="incoming", source=src, raw_message=Live(), message_id="msg"
    )

    return event, src


@pytest.mark.parametrize(
    "decision,expected",
    [(h.Allow(), "incoming"), (h.RewriteText(""), ""), (h.Skip(), None)],
)
def test_gateway_first_recognized_decision(inbound, action, decision, expected):
    from gateway.run_inbound_hooks import GatewayInboundHooksMixin

    event, src = inbound
    action("pre_gateway_dispatch", decision)
    action("pre_gateway_dispatch", h.Skip("late"))
    got = asyncio.run(
        GatewayInboundHooksMixin()._hm_pre_gateway_dispatch_hook(event, src)
    )
    assert (None if got is None else got.text) == expected


@pytest.mark.parametrize(
    "reply,expected", [(None, None), (" ", None), (" yes ", " yes ")]
)
def test_post_admission_first_handled_consumes(inbound, bind, action, reply, expected):
    from gateway.run_inbound_consumer import run_post_admission_hook

    event, src = inbound

    async def handled(e):
        return h.Handled(reply)

    bind("post_gateway_admission", handled)
    action("post_gateway_admission", h.Handled("late"))
    assert asyncio.run(run_post_admission_hook(NS(), event, src, "k")) == (
        True,
        expected,
    )


def test_post_admission_cancellation_escapes(inbound, bind):
    from gateway.run_inbound_consumer import run_post_admission_hook

    event, src = inbound

    async def cancel(e):
        raise asyncio.CancelledError

    bind("post_gateway_admission", cancel)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run_post_admission_hook(NS(), event, src, "k"))


def test_api_producers_omit_transport_and_project_assistant_objects(bind):
    from agent.api_request_hooks import ApiRequestHooksMixin
    from agent.turn_api_request import _fire_pre_api_request_hook
    from agent.turn_response_intake import _fire_post_api_request_hook

    events = []
    for name in ("pre_api_request", "post_api_request", "api_request_error"):
        bind(name, events.append)

    class Model(ApiRequestHooksMixin):
        session_id = "session"
        model = "fixture"
        platform = "cli"
        provider = "fixture"
        api_mode = "chat_completions"
        base_url = "unused"
        tools = ()
        max_tokens = 10

    agent = Model()
    messages = [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    request = {"messages": messages, "model": "fixture", "http_client": Live()}
    common = dict(
        api_call_count=1,
        api_request_id="attempt",
        api_start_time=1.0,
        effective_task_id="task",
        turn_id="turn",
    )
    _fire_pre_api_request_hook(
        agent,
        request,
        messages,
        [],
        messages=messages,
        original_user_message="hi",
        approx_tokens=2,
        total_chars=2,
        retry_count=0,
        **common,
    )
    _fire_post_api_request_hook(
        agent,
        NS(model="fixture"),
        NS(content="reply", role="assistant"),
        "stop",
        api_messages=messages,
        api_duration=0.5,
        **common,
    )
    agent._invoke_api_request_error_hook(
        task_id="task",
        turn_id="turn",
        api_request_id="attempt2",
        api_call_count=2,
        api_start_time=2.0,
        api_kwargs=request,
        error_type="fixture",
        error_message="failed",
    )
    assert [type(e) for e in events] == [h.ApiSending, h.ApiReceived, h.ApiFailed]
    sending, received, failed = events
    assert "http_client" not in sending.request_preview["body"]
    assert not hasattr(sending, "base_url")
    assert received.assistant_message["content"] == "reply"
    assert failed.error == {"type": "fixture", "message": "failed"}
    assert sending.api_request_id == received.api_request_id == "attempt"
    assert failed.api_request_id == "attempt2"


def test_auxiliary_success_stream_and_failure_are_distinct(bind):
    from agent.auxiliary_hooks import run_with_aux_hooks

    events = []
    for name in ("pre_auxiliary_call", "post_auxiliary_call"):
        bind(name, events.append)
    run_aux = partial(
        run_with_aux_hooks,
        aux_task="fixture",
        metadata={"api_request_id": "aux"},
        client=NS(),
        kwargs={"messages": []},
        provider="fixture",
        model="fixture",
        api_mode="chat_completions",
    )
    result = NS(model="fixture")
    run_aux(
        lambda: result,
        normalized=lambda response: (NS(content="output"), "stop", {"input": 0}),
    )
    run_aux(lambda: result, streaming=True)

    def fail():
        raise LookupError("fixture")

    with pytest.raises(LookupError, match="fixture"):
        run_aux(fail)
    assert [type(e) for e in events] == [h.AuxSending, h.AuxFinished] * 3
    assert events[1].usage["input"] == 0
    assert events[3].usage is None and events[3].streaming
    assert (
        events[5].error_type == "LookupError" and events[5].assistant_content_chars == 0
    )


def test_dispatch_tick_excludes_workspaces(bind):
    from hermes_cli.kanban_db import _fire_dispatch_tick_hook
    from hermes_cli.kanban_db_dispatch import DispatchResult

    events = []
    bind("on_kanban_dispatch_tick", events.append)
    for result in (
        DispatchResult(),
        DispatchResult(skipped_locked=True),
        DispatchResult(spawned=[("task", "worker", "workspace")]),
    ):
        _fire_dispatch_tick_hook(result, board="board", dry_run=True)
    assert [event.outcome for event in events] == ["idle", "skipped_locked", "ok"]
    assert events[-1].result["spawned"] == (("task", "worker"),)


def test_wait_resolution_carries_identity_not_input(bind):
    from approval.human_input_hooks import human_input_request

    events = []
    bind("on_human_input_request", events.append)
    bind("on_human_input_resolved", events.append)
    with human_input_request("clarify", prompt="fixture") as request:
        assert len(events) == 1
    opened, resolved = events
    assert opened.request_id == resolved.request_id == request.request_id
    assert resolved.outcome == "error"
    assert "answer" not in resolved.present
