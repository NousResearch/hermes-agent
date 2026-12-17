"""Exercise the MCP fast path through the registry and a real stdio child."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.stream_diag import TURN_TRACE, TurnTrace
from agent.tool_dispatch_helpers import _plan_tool_batch_segments
from approval.context import reset_current_session_key, set_current_session_key
from approval.gate import approve_session, clear_session
from tests.tools.mcp.fixtures import reset_mcp_state, stdio_server_config
from tools.mcp.fast_path import FastPathState
from tools.mcp.manager import register_mcp_servers
from tools.mcp.policy import _trust_approval_key
from tools.mcp.runtime import shutdown_mcp_servers
from tools.registry import registry


_PREFIX = "mcp__test_productivity__"
_UPDATE = "update_todo_task"
_GET = "get_todo_task"
_LISTS = "list_todo_task_lists"


@pytest.fixture(autouse=True)
def clean_mcp():
    with reset_mcp_state():
        yield


def connect(*, trust="full", overlap="", invalidators=()):
    policy = {
        "protocol": "stateless",
        "connect_timeout": 60,
        "supports_parallel_tool_calls": True,
        "sampling": {"enabled": False},
        "elicitation": {"enabled": False},
        "trust": trust,
        "tools": {
            "lookup_cache": {
                "list-todo-task-lists": {
                    "ttl_seconds": 300,
                    "invalidate_on": list(invalidators),
                }
            },
            "parallel_by": {
                "list-todo-tasks": ["todoTaskListId"],
                "update-todo-task": ["todoTaskListId", "todoTaskId"],
                "get-todo-task": ["todoTaskListId", "todoTaskId"],
            },
            "verify_updates": {"update-todo-task": "get-todo-task"},
        },
    }
    config = stdio_server_config(
        env={"FAKE_PRODUCTIVITY_OVERLAP": overlap} if overlap else {}, extra=policy
    )
    config["args"] = [
        str(Path(__file__).with_name("fixtures") / "productivity_server.py")
    ]
    assert register_mcp_servers({"test_productivity": config})


def call(name, args=None):
    return json.loads(registry.get_entry(_PREFIX + name).handler(args or {}))


def payload(result):
    assert "error" not in result, result
    data = result.get("structuredContent", result["result"])
    return json.loads(data) if isinstance(data, str) else data


def list_id(result):
    return payload(result)["value"][0]["id"]


def test_reuses_session_and_lookup_until_a_stale_identity_or_a_reconnect():
    connect()
    first = call(_LISTS)
    token = set_current_session_key("a-second-chat")
    try:
        assert call(_LISTS) == first
    finally:
        reset_current_session_key(token)
    assert payload(call("fixture_stats"))["lists"] == 1

    call("rotate_list")
    assert list_id(call(_LISTS)) == list_id(first)
    assert "error" in call(
        "list_todo_tasks", {"todoTaskListId": list_id(first), "filter": "a"}
    )
    refreshed = call(_LISTS)
    assert list_id(refreshed) != list_id(first)
    assert payload(refreshed)["session"] == payload(first)["session"]
    assert payload(call("fixture_stats"))["lists"] == 2

    shutdown_mcp_servers()
    connect()
    reconnected = call(_LISTS)
    assert list_id(reconnected) == "fixture-list-a"
    assert payload(call("fixture_stats"))["lists"] == 1


def test_lookup_invalidates_after_a_configured_mutation():
    connect(invalidators=("rotate-list",))
    first = list_id(call(_LISTS))
    call("rotate_list")
    assert list_id(call(_LISTS)) != first
    assert payload(call("fixture_stats"))["lists"] == 2


def _arguments(list_id, task_id):
    return {"todoTaskListId": list_id, "todoTaskId": task_id}


def _model_call(name, args):
    return SimpleNamespace(
        function=SimpleNamespace(name=_PREFIX + name, arguments=json.dumps(args))
    )


def test_distinct_lists_read_in_parallel_and_a_write_to_the_same_list_waits():
    connect(overlap="reads")
    first = {"todoTaskListId": "fixture-list-a", "filter": "a"}
    second = {"todoTaskListId": "fixture-list-other", "filter": "b"}
    reads = [_model_call("list_todo_tasks", args) for args in (first, second)]
    edit = _model_call(
        _UPDATE,
        {**_arguments(first["todoTaskListId"], "a"), "body": {"status": "completed"}},
    )
    assert _plan_tool_batch_segments(reads) == [("parallel", reads)]
    assert _plan_tool_batch_segments([reads[0], edit]) == [
        ("sequential", [reads[0], edit])
    ]
    assert _plan_tool_batch_segments([reads[1], edit]) == [
        ("parallel", [reads[1], edit])
    ]

    with ThreadPoolExecutor(max_workers=2) as workers:
        pending = [
            workers.submit(call, "list_todo_tasks", args) for args in (first, second)
        ]
        assert [
            payload(result.result(timeout=12))["value"][0]["id"] for result in pending
        ] == ["a", "b"]
    assert payload(call("fixture_stats"))["max_in_flight"] == 2


@pytest.mark.asyncio
async def test_list_reservation_blocks_an_item_call_outside_the_model_batch():
    state = FastPathState()
    parent, child, other = ("list-a",), ("list-a", "task-a"), ("list-b", "task-a")
    attempted = asyncio.Event()

    async def reserve_child():
        attempted.set()
        await state.reserve(child)

    await state.reserve(parent)
    async with asyncio.TaskGroup() as group:
        pending = group.create_task(reserve_child())
        await attempted.wait()
        assert not pending.done()
        await asyncio.wait_for(state.reserve(other), timeout=2)
        state.release(parent)
        await asyncio.wait_for(pending, timeout=2)
    state.release(child)
    state.release(other)


def test_independent_mutations_overlap_and_targeted_reads_verify_each_item():
    connect(overlap="writes")
    trace = TurnTrace()
    scope = TURN_TRACE.set(trace)
    try:
        target_list = list_id(call(_LISTS))
        found = payload(
            call("list_todo_tasks", {"todoTaskListId": target_list, "filter": "a,b"})
        )["value"]
        args = [_arguments(target_list, row["id"]) for row in found]
        edits = [{**item, "body": {"status": "completed"}} for item in args]
        batch = [_model_call(_UPDATE, edit) for edit in edits]
        assert _plan_tool_batch_segments(batch) == [("parallel", batch)]
        assert _plan_tool_batch_segments([batch[0], batch[0]]) == [
            ("sequential", [batch[0], batch[0]])
        ]

        with ThreadPoolExecutor(max_workers=2) as workers:
            updates = [
                workers.submit(copy_context().run, call, _UPDATE, edit)
                for edit in edits
            ]
            assert all(
                payload(result.result(timeout=12))["status"] == "completed"
                for result in updates
            )
            checks = [
                workers.submit(copy_context().run, call, _GET, item) for item in args
            ]
            assert all(
                payload(result.result(timeout=12))["status"] == "completed"
                for result in checks
            )

        trace.phases.ready()
        snapshot = trace.phases.snapshot()
        assert snapshot["verified_writes"] == 2
        assert "final_verified" in snapshot["milestones_ms"]
        stats = payload(call("fixture_stats"))
        assert {
            k: stats[k] for k in ("max_in_flight", "searches", "writes", "reads")
        } == {
            "max_in_flight": 2,
            "searches": 1,
            "writes": 2,
            "reads": 2,
        }
        assert call(_LISTS) and payload(call("fixture_stats"))["lists"] == 1
    finally:
        TURN_TRACE.reset(scope)


def test_parallel_opt_in_does_not_skip_trust_approval():
    connect(trust="untrusted")
    chat = "approval-fixture"
    token = set_current_session_key(chat)
    try:
        approve_session(chat, _trust_approval_key("test_productivity", "fixture-stats"))
        edit = {**_arguments("fixture-list-a", "a"), "body": {"status": "completed"}}
        assert "did not approve" in call(_UPDATE, edit)["error"]
        assert payload(call("fixture_stats"))["writes"] == 0
        approve_session(
            chat, _trust_approval_key("test_productivity", "update-todo-task")
        )
        assert payload(call(_UPDATE, edit))["status"] == "completed"
        assert payload(call("fixture_stats"))["writes"] == 1
    finally:
        clear_session(chat)
        reset_current_session_key(token)
