"""Conformance of the native hook tokens and kwargs adapters."""

from __future__ import annotations

import ast
import asyncio
import inspect
import sys
from dataclasses import FrozenInstanceError, dataclass
from pathlib import Path
from types import MappingProxyType, SimpleNamespace as NS
from typing import Any, cast, get_args, get_type_hints

import pytest

from hermes_sdk import hooks as h


class Live:
    def __repr__(self):
        raise AssertionError("do not render live objects")

    def __deepcopy__(self, memo):
        raise AssertionError("do not copy live objects")


@dataclass
class Message:
    source: object
    text: str = "incoming"
    message_id: str = "msg"
    message_type: str = "text"
    media_types: tuple = ("audio",)
    reply_to_message_id: str = "old"


class Source:
    platform = "chat"
    chat_id = "room"
    user_id = "sender"
    internal = Live()

    def to_dict(self):
        return {
            "platform": "chat",
            "chat_id": self.chat_id,
            "user_id": self.user_id,
            "internal": self.internal,
        }


def fixtures():
    """Independent legacy kwargs and the event each adapter must deliver."""
    turn = {"session_id": "s", "turn_id": "turn", "model": "model", "platform": "cli"}
    return {
        **_loop_fixtures(turn),
        **_session_fixtures(turn),
        **_work_fixtures(),
    }


def _loop_fixtures(turn):
    call = {
        "tool_name": "report",
        "args": {"rows": [{"value": 0}]},
        "tool_call_id": "tool",
        "session_id": "s",
    }
    outcome = dict(call, result="ok", duration_ms=0, status="ok", error_type=None)
    history = dict(
        turn,
        user_message="hello",
        conversation_history=[{"role": "user", "content": "hello"}],
    )
    stream = {
        "session_id": "s",
        "turn_id": "turn",
        "iteration": 0,
        "model": "model",
        "provider": "p",
        "surface": "cli",
    }
    attempt = dict(
        turn,
        started_at=1.0,
        api_request_id="api",
        provider="p",
        api_call_count=1,
        api_mode="chat",
        base_url=Live(),
    )
    aux = dict(
        attempt, aux_task="check", streaming=False, retry_count=0, message_count=1
    )
    request = {
        "request_messages": history["conversation_history"],
        "tool_count": 0,
        "approx_input_tokens": 1,
        "request_char_count": 5,
        "request": {"body": {"model": "model"}},
    }
    response = {
        "ended_at": 2.0,
        "api_duration": 1.0,
        "assistant_content_chars": 0,
        "assistant_tool_call_count": 1,
        "response": {"model": "model"},
        "usage": {"input": 0},
    }
    return {
        "pre_tool_call": ("ToolProposed", call),
        "on_tool_start": (
            "ToolStarted",
            dict(call, middleware_trace=[{"source": "plugin", "extra": Live()}]),
        ),
        "post_tool_call": ("ToolFinished", outcome),
        "transform_terminal_output": (
            "TerminalOutput",
            {"command": "echo", "output": "ok", "returncode": 0},
        ),
        "transform_tool_result": ("ToolResultReady", outcome),
        "transform_llm_output": ("ReplyReady", dict(turn, response_text="reply")),
        "pre_llm_call": ("TurnInput", dict(history, is_first_turn=True)),
        "post_llm_call": (
            "TurnReply",
            dict(history, assistant_response="hi", side_question_token=Live()),
        ),
        "on_stream_start": ("StreamStarted", stream),
        "on_stream_delta": ("StreamDelta", dict(stream, kind="text", delta="a")),
        "on_stream_end": (
            "StreamEnded",
            dict(stream, final_text="a", finished=False, error="failed"),
        ),
        "on_interim_message": (
            "InterimMessage",
            dict(stream, text="status", already_streamed=False),
        ),
        "pre_verify": (
            "VerifyStop",
            dict(
                turn, coding=True, attempt=1, final_response="ok", changed_paths=["a"]
            ),
        ),
        "pre_api_request": (
            "ApiSending",
            dict(
                attempt,
                **request,
                user_message="hello",
                message_count=1,
                conversation_history=history["conversation_history"],
                retry_count=0,
            ),
        ),
        "post_api_request": (
            "ApiReceived",
            dict(
                attempt,
                **response,
                message_count=1,
                assistant_message=NS(
                    role="assistant",
                    content=None,
                    tool_calls=[NS(id="t", function=NS(name="report", arguments="{}"))],
                    client=Live(),
                ),
            ),
        ),
        "api_request_error": (
            "ApiFailed",
            dict(
                attempt,
                ended_at=2,
                api_duration=1,
                error={"type": "bad", "message": "x"},
            ),
        ),
        "pre_auxiliary_call": ("AuxSending", dict(aux, **request)),
        "post_auxiliary_call": ("AuxFinished", dict(aux, **response)),
        "transform_api_error_classification": (
            "ClassifyFailure",
            {
                "provider": "p",
                "model": "m",
                "error_type": "x",
                "error_code": "y",
                "error_message": "failed",
                "error": Live(),
                "error_body": {},
                "approx_tokens": 1,
                "context_length": 1,
                "num_messages": 1,
            },
        ),
    }


def _session_fixtures(turn):
    approval = {
        "command": "display",
        "description": "show",
        "surface": "cli",
        "pattern_keys": ["key"],
        "session_key": "key",
    }
    wait = {
        "request_id": "r",
        "kind": "clarify",
        "prompt": "redacted",
        "answer": Live(),
    }
    prompt = {
        "session_id": "s",
        "prompt_id": "prompt",
        "kind": "clarify",
        "execution_generation": 0,
    }
    src = Source()
    return {
        "on_session_start": ("SessionStarted", turn),
        "on_session_end": (
            "TurnEnded",
            dict(turn, completed=True, failed=False, interrupted=False),
        ),
        "on_session_finalize": (
            "SessionClosing",
            {"session_id": "s", "platform": "cli", "reason": "exit"},
        ),
        "on_session_reset": (
            "SessionReset",
            {"platform": "cli", "old_session_id": "s", "new_session_id": "next"},
        ),
        "on_session_delete": (
            "SessionsDeleted",
            {
                "session_id": "s",
                "reason": "archive",
                "deleted_ids": ["s", "t"],
                "sessions_dir": Live(),
            },
        ),
        "on_session_open": (
            "SessionOpened",
            {"session_id": "s", "platform": "cli", "reason": "resume"},
        ),
        "on_skill_lifecycle": (
            "SkillChanged",
            {
                "action": "loaded",
                "skill_name": "skill",
                "provenance": "local",
                "use_count": 0,
            },
        ),
        "subagent_start": (
            "ChildRequested",
            {
                "child_subagent_id": "sub",
                "child_goal": "help",
                "parent_turn_id": "turn",
            },
        ),
        "subagent_stop": (
            "ChildFinished",
            {
                "child_status": "ok",
                "tool_call_history": [{"status": "ok"}],
                "duration_ms": 1,
            },
        ),
        "pre_gateway_dispatch": (
            "Inbound",
            {"event": Message(src), "gateway": Live(), "session_store": Live()},
        ),
        "post_gateway_admission": (
            "Admitted",
            {
                "session_key": "k",
                "platform": "chat",
                "source": src.to_dict(),
                "text": "hello",
                "message_id": "msg",
            },
        ),
        "agent_loop_stopped": (
            "LoopStopped",
            {
                "session_key": "k",
                "platform": "chat",
                "reason": "end",
                "invalidation_reason": "gone",
            },
        ),
        "pre_approval_request": ("ApprovalRequested", approval),
        "post_approval_response": (
            "ApprovalReported",
            dict(approval, choice="deny", coalesced=True),
        ),
        "on_human_input_request": ("HumanWaitStarted", wait),
        "on_human_input_resolved": ("HumanWaitEnded", dict(wait, outcome="done")),
        "on_session_prompt": ("PromptOpened", dict(prompt, params={"kind": "clarify"})),
        "on_session_prompt_settled": ("PromptSettled", dict(prompt, reason="settled")),
        "on_room_member_activity": (
            "RoomActivity",
            {
                "room_id": "r",
                "thread_id": "t",
                "member_id": "m",
                "turn_id": "t2",
                "task_id": "j",
                "execution_generation": 1,
                "kind": "message",
                "payload": {"seq": 0},
            },
        ),
        "pre_transcription": (
            "Transcribing",
            {"provider": "local", "language": "en", "file_path": Live()},
        ),
    }


def _work_fixtures():
    job = {
        "profile_name": "one",
        "board": "work",
        "task_id": "task",
        "assignee": None,
        "run_id": 0,
    }
    return {
        "kanban_task_claimed": ("TaskClaimed", job),
        "kanban_task_completed": ("TaskCompleted", dict(job, summary="closed")),
        "kanban_task_blocked": ("TaskBlocked", dict(job, reason="wait")),
        "on_kanban_worker_spawned": (
            "WorkerSpawned",
            dict(job, worker_pid=42, workspace_path=Live()),
        ),
        "on_kanban_worker_exited": (
            "WorkerExited",
            dict(job, worker_pid=42, exit_kind="ok", outcome="done", exit_code=0),
        ),
        "on_kanban_worker_stale_claim": ("StaleClaim", dict(job, heartbeat_stale=True)),
        "on_kanban_task_updated": (
            "TaskUpdated",
            dict(job, changed_fields=["name", "status"]),
        ),
        "on_kanban_dispatch_tick": (
            "DispatchTick",
            {
                "profile_name": "one",
                "dry_run": True,
                "outcome": "ok",
                "result": NS(
                    skipped_locked=False,
                    spawned=[("task", "worker", Live())],
                    db=Live(),
                ),
            },
        ),
        "on_gateway_startup": ("GatewayStarted", {"platforms": ["telegram", "discord"]}),
        "gateway_platform_event": (
            "PlatformEvent",
            {"platform": "chat", "event_type": "edit", "payload": {"text": "changed"}},
        ),
        "pre_command": (
            "CommandSeen",
            {"command": "help", "surface": "cli", "alias_used": "h", "args_raw": ""},
        ),
        "post_compaction": (
            "Compacted",
            {
                "session_id": "s",
                "old_session_id": "",
                "before_tokens": 0,
                "after_tokens": None,
            },
        ),
        "post_curator_run": (
            "CuratorFinished",
            {
                "dry_run": True,
                "run_dir": Live(),
                "run_json_path": Live(),
                "report_md_path": Live(),
            },
        ),
    }


def cases():
    return {
        "pre_command": (h.Block("stop"), {"action": "block", "message": "stop"}),
        "pre_tool_call": (h.ToolBlock("stop"), {"action": "block", "message": "stop"}),
        "transform_terminal_output": (h.ReplaceOutput(""), ""),
        "transform_tool_result": (h.ReplaceResult(""), ""),
        "transform_llm_output": (h.ReplaceReply(" "), " "),
        "pre_llm_call": (h.AddContext("one"), {"context": "one"}),
        "pre_verify": (
            h.ContinueTurn(" again "),
            {"action": "continue", "message": " again "},
        ),
        "transform_api_error_classification": (
            h.Classification(h.FailoverReason.timeout, retryable=False),
            {"reason": "timeout", "retryable": False},
        ),
        "on_session_finalize": (h.Notice("done"), {"message": "done"}),
        "pre_gateway_dispatch": (h.RewriteText(""), {"action": "rewrite", "text": ""}),
        "post_gateway_admission": (h.Handled(" "), {"action": "handled", "reply": " "}),
        "pre_transcription": (
            h.TranscriptionOverrides(model="", language="en"),
            {"model": "", "language": "en"},
        ),
    }


QUEUED = {
    "on_stream_start",
    "on_stream_delta",
    "on_stream_end",
    "on_interim_message",
    "on_room_member_activity",
}


def test_command_decline_and_partial_rewrite():
    data = fixtures()["pre_command"][1]
    assert h.pre_command.bind(lambda _: h.Allow())(**data) is None
    assert h.pre_command.bind(lambda _: h.CommandRewrite(args_raw=""))(**data) == {
        "action": "rewrite", "args_raw": ""
    }


def test_gateway_started_defaults_and_snapshot():
    seen = []
    callback = h.on_gateway_startup.bind(seen.append)
    callback()
    assert seen[0] == h.GatewayStarted()
    platforms = ["telegram"]
    callback(platforms=platforms, extra={"nested": platforms})
    platforms.clear()
    assert seen[1].platforms == seen[1].extra["nested"] == ("telegram",)
    with pytest.raises(TypeError):
        seen[1].extra["new"] = "x"


def test_native_catalog():
    from hermes_cli.plugins import VALID_HOOKS
    from hermes_cli.plugins_dispatch import (
        _HOOK_TIMEOUT_BOUNDED_HOOKS,
        _HOOK_TIMEOUT_FAIL_CLOSED_HOOKS,
    )

    names = {k for k, v in vars(h).items() if isinstance(v, h.Hook)}
    assert len(names) == 52
    assert names == h.ALL_HOOKS
    assert names <= set(h.__all__)
    assert h.DEPRECATED_HOOKS == {
        "kanban_task_claimed", "kanban_task_completed", "kanban_task_blocked",
        "on_kanban_dispatch_tick", "on_kanban_task_updated", "on_kanban_worker_exited",
        "on_kanban_worker_spawned", "on_kanban_worker_stale_claim",
        "on_stream_start", "on_stream_delta", "on_stream_end",
    } == {n for n, token in h.HOOKS.items() if token.deprecated}
    assert h.ACTIVE_HOOKS == names - h.DEPRECATED_HOOKS
    assert len(h.ACTIVE_HOOKS) == 41
    assert names == h.HOOKS.keys() == VALID_HOOKS == fixtures().keys()
    assert {n for n, t in h.HOOKS.items() if isinstance(t, h.QueuedObserver)} == QUEUED
    assert {
        n for n, t in h.HOOKS.items() if t.dispatch_mode in {"B", "AB"}
    } == _HOOK_TIMEOUT_BOUNDED_HOOKS
    assert {
        n for n, t in h.HOOKS.items() if t.dispatch_mode == "V"
    } == _HOOK_TIMEOUT_FAIL_CLOSED_HOOKS
    assert {n for n, t in h.HOOKS.items() if t.actions} == cases().keys()
    assert len(cases()) == 12
    assert h.pre_command.event is h.CommandProposed
    assert h.on_session_finalize.role == "contribution"
    assert {n for n, t in h.HOOKS.items() if t.role == "decision+transform"} == {
        "pre_tool_call",
        "pre_llm_call",
        "pre_gateway_dispatch",
        "transform_api_error_classification",
    }
    assert {n for n, t in h.HOOKS.items() if t.role == "decision"} == {
        "pre_verify",
        "pre_command",
        "post_gateway_admission",
    }
    assert {n for n, t in h.HOOKS.items() if t.role == "transform"} == {
        "transform_llm_output",
        "transform_terminal_output",
        "transform_tool_result",
        "pre_transcription",
    }


@pytest.mark.parametrize("name", fixtures())
def test_hook_contract(name):
    expected, data = fixtures()[name]
    token = h.HOOKS[name]
    assert token is getattr(h, name)
    assert (token.name, token.contract_id, token.revision) == (
        name,
        "plugins.hooks." + name,
        1,
    )
    assert token.event is getattr(h, expected)
    assert token.locality in {"d", "p", "l"}
    assert token.dispatch_mode in {"A", "AB", "B", "V", "F", "Q", "I", "J"}
    assert (token.dispatch_mode == "Q") == (name in QUEUED)
    assert (token.role == "observer") == (not token.actions)
    declared = get_args(get_type_hints(h)[name])
    assert declared[0] is token.event
    if token.actions:
        assert set(get_args(declared[1])) == {*token.actions, type(None)}
    seen = []
    result, legacy = cases().get(name, (None, None))

    def record(event):
        seen.append(event)
        return result

    callback = token.bind(record)
    assert callback(**data, unknown=Live()) == legacy
    (event,) = seen
    assert type(event) is token.event and event.present and not hasattr(event, "unknown")
    with pytest.raises(FrozenInstanceError):
        event.present = frozenset()
    if name != "on_gateway_startup":
        with pytest.raises(TypeError):
            callback()
    with pytest.raises(TypeError):
        callback(**dict.fromkeys(data, Live()))
    assert len(seen) == 1
    assert h.adapt(name, lambda e: None)(**data) is None
    wrong = h.Notice("bad") if name != "on_session_finalize" else h.Allow()
    with pytest.raises(h.InvalidResult):
        token.bind(lambda e: wrong)(**data)
    with pytest.raises(h.InvalidResult):
        token.bind(lambda e: {"action": "allow"})(**data)
    with pytest.raises(RuntimeError, match="expired"):
        h.adapt(name, record, active=lambda: False)(**data)
    assert len(seen) == 1


@pytest.mark.parametrize("name", fixtures())
def test_awaitable_support_tracks_dispatch(name):
    token = h.HOOKS[name]
    data = fixtures()[name][1]
    result, legacy = cases().get(name, (None, None))

    async def callback(e):
        return result

    if name in QUEUED:
        with pytest.raises(TypeError, match="synchronous"):
            token.bind(callback)
        with pytest.raises(h.InvalidResult, match="awaitable"):
            token.bind(lambda e: callback(e))(**data)
    else:
        bound = token.bind(callback)
        assert inspect.iscoroutinefunction(bound)
        assert asyncio.run(bound(**data)) == legacy
        pending = token.bind(lambda e: callback(e))(**data)
        assert inspect.iscoroutine(pending)
        assert asyncio.run(pending) == legacy


def test_lease_revoked_during_callback():
    active = True

    def decide(event):
        nonlocal active
        active = False
        return h.ModifyArgs({"late": True})

    callback = h.pre_tool_call.bind(decide, active=lambda: active)
    with pytest.raises(RuntimeError, match="expired"):
        callback(tool_name="tool", args={})


@pytest.mark.parametrize("deferred", [True, False])
def test_lease_revoked_while_awaiting(deferred):
    active = True

    async def decide(event):
        nonlocal active
        active = False
        return h.ReplaceReply("late")

    fn = (lambda e: decide(e)) if deferred else decide
    callback = h.transform_llm_output.bind(fn, active=lambda: active)
    pending = callback(response_text="original")
    assert inspect.iscoroutine(pending)
    with pytest.raises(h.ExpiredHook):
        asyncio.run(pending)


def test_no_core_or_third_party_dependencies():
    for module in ("hooks.py", "_hook_codec.py"):
        tree = ast.parse(
            Path(h.__file__).with_name(module).read_text(encoding="utf-8"),
            feature_version=(3, 11),
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(
                    a.name.partition(".")[0] in sys.stdlib_module_names
                    for a in node.names
                )
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    assert (node.level, node.module) == (1, "_hook_codec")
                else:
                    assert (
                        node.module
                        and node.module.partition(".")[0] in sys.stdlib_module_names
                    )


def test_snapshots_omit_live_objects_and_preserve_presence():
    seen = {}
    examples = fixtures()
    for name, (_, data) in examples.items():
        events = []
        h.adapt(name, events.append)(**data)
        (seen[name],) = events
    assert (
        seen["post_api_request"].assistant_message["tool_calls"][0]["function"]["name"]
        == "report"
    )
    assert seen["pre_api_request"].request_preview["body"]["model"] == "model"
    assert seen["pre_gateway_dispatch"].media_descriptors == ("audio",)
    assert "internal" not in seen["post_gateway_admission"].source_view
    assert seen["on_kanban_dispatch_tick"].result["spawned"] == (("task", "worker"),)
    assert seen["on_tool_start"].middleware_trace == ({"source": "plugin"},)
    assert (
        "error_type" in seen["post_tool_call"].present
        and "error_message" not in seen["post_tool_call"].present
    )
    assert (
        seen["post_compaction"].old_session_id is None
        and seen["post_compaction"].before_tokens == 0
    )
    examples["on_tool_start"][1]["args"]["rows"][0]["value"] = 1
    row = seen["on_tool_start"].args["rows"][0]
    assert row["value"] == 0
    assert type(row) is MappingProxyType
    with pytest.raises(TypeError):
        row["value"] = 3
    assert seen["post_compaction"].empty_ids == {"old_session_id"}
    assert "after_tokens" in seen["post_compaction"].present
    assert not hasattr(seen["post_llm_call"], "side_question_token")
    assert not hasattr(seen["pre_gateway_dispatch"], "gateway")
    assert not hasattr(seen["transform_api_error_classification"], "error")


def test_patch_detached_from_callback_data():
    row = {"v": 1}
    patch_data: dict[str, h.InputJson] = {"rows": [row]}
    lowered = h.pre_tool_call.bind(lambda e: h.ModifyArgs(patch_data))(
        tool_name="x", args={}
    )
    row["v"] = 2
    assert lowered == {"action": "modify", "args": {"rows": [{"v": 1}]}}


@pytest.mark.parametrize("item", [Live(), float("nan"), float("inf"), {1: "bad"}])
def test_only_finite_json(item):
    with pytest.raises(TypeError):
        h.pre_tool_call.bind(lambda e: None)(tool_name="report", args={"x": item})
    with pytest.raises(h.InvalidResult):
        h.pre_tool_call.bind(lambda e: h.ModifyArgs({"x": item}))(
            tool_name="report", args={}
        )


@pytest.mark.parametrize(
    "name,action",
    [
        ("pre_tool_call", h.ModifyArgs({})),
        ("pre_tool_call", h.ToolBlock("")),
        ("pre_tool_call", h.RequestApproval(rule_key=cast(Any, 3))),
        ("transform_llm_output", h.ReplaceReply("")),
        ("transform_api_error_classification", h.Classification(cast(Any, "timeout"))),
        (
            "transform_api_error_classification",
            h.Classification(h.FailoverReason.timeout, retryable=cast(Any, 0)),
        ),
        ("pre_transcription", h.TranscriptionOverrides(prompt=cast(Any, 42))),
    ],
)
def test_invalid_fields(name, action):
    with pytest.raises(h.InvalidResult):
        h.adapt(name, lambda e: action)(**fixtures()[name][1])


def test_invalid_hook_or_callback():
    with pytest.raises(KeyError):
        h.adapt("unknown", lambda e: None)
    with pytest.raises(TypeError):
        h.adapt("on_tool_start", cast(Any, None))


def test_invalid_field_shapes():
    with pytest.raises(TypeError):
        h.on_stream_delta.bind(lambda e: None)(iteration=1, kind="invalid", delta="x")
    with pytest.raises(TypeError):
        h.on_stream_delta.bind(lambda e: None)(iteration=True, kind="text", delta="x")
    with pytest.raises(TypeError):
        h.pre_verify.bind(lambda e: None)(
            coding=True, attempt=1, final_response="ok", changed_paths=[1]
        )
    with pytest.raises(TypeError):
        h.on_tool_start.bind(lambda e: None)(tool_name="tool", args=[])


def test_sync_wrapper_does_not_start_awaitable_after_lease_expires():
    active = True
    calls = []

    async def late(event):
        calls.append(event)
        return h.ModifyArgs({"x": 1})

    callback = h.pre_tool_call.bind(lambda e: late(e), active=lambda: active)
    pending = callback(tool_name="test", args={})
    assert inspect.iscoroutine(pending)
    active = False
    with pytest.raises(h.ExpiredHook):
        asyncio.run(pending)
    assert not calls


def test_queued_observer_rejects_async_callable_instance():
    class Listener:
        async def __call__(self, event):
            return None

    with pytest.raises(TypeError, match="synchronous"):
        h.on_stream_start.bind(Listener())


def test_recursive_payload_is_rejected_without_rendering_values():
    cycle = {}
    cycle["self"] = cycle
    with pytest.raises(ValueError, match="nesting"):
        h.on_tool_start.bind(lambda e: None)(tool_name="report", args=cycle)


def test_optional_id_metadata_distinguishes_empty_null_and_absent():
    seen = []
    h.on_tool_start.bind(seen.append)(
        tool_name="report", args={}, session_id="", turn_id=None
    )
    (event,) = seen
    assert event.session_id is event.turn_id is event.task_id is None
    assert event.empty_ids == {"session_id"}
    assert event.present == {"session_id", "turn_id", "tool_name", "args"}


def test_interrupted_turn_with_exit_reason_is_not_cleanup():
    seen = []
    h.on_session_end.bind(seen.append)(
        interrupted=True, completed=False, turn_id="", turn_exit_reason="cancelled"
    )
    assert type(seen[0]) is h.TurnEnded


def test_manually_constructed_event_also_detaches_mutable_values():
    row = {"x": 1}
    event = h.ToolProposed(tool_name="test", args={"rows": (row,)})
    row["x"] = 2
    assert event.args == {"rows": ({"x": 1},)}
    assert isinstance(event.args, MappingProxyType)
