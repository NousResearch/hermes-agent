"""MCP elicitation (form/URL validation, retry, cancel, consent), sampling, and event-subscription contracts."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tools.mcp.elicitation import (
    ElicitationHandler,
    SamplingHandler,
    bound_form_asker,
    coerce_answer,
    parse_form,
)
from tools.mcp.events import _load_routes

pytest.importorskip("mcp.types")
from mcp.types import ElicitResult


def test_elicitation_form_validation_and_all_field_types() -> None:
    schema = {
        "type": "object",
        "required": ["env", "retries", "email"],
        "properties": {
            "env": {"type": "string", "enum": ["dev", "prod"], "description": "Target env"},
            "retries": {"type": "integer", "minimum": 1, "maximum": 5},
            "ratio": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "email": {"type": "string", "format": "email", "minLength": 5, "maxLength": 64},
            "when": {"type": "string", "format": "date-time"},
            "dry_run": {"type": "boolean"},
            "tags": {"type": "array", "items": {"type": "string", "enum": ["a", "b", "c"]}},
        },
    }
    fields = parse_form(schema)
    by_name = {f.name: f for f in fields}

    assert coerce_answer(by_name["env"], "prod")[0] is True
    assert coerce_answer(by_name["env"], "invalid")[0] is False
    assert coerce_answer(by_name["retries"], "3")[:2] == (True, 3)
    assert coerce_answer(by_name["retries"], "99")[0] is False
    assert coerce_answer(by_name["ratio"], "0.5")[:2] == (True, 0.5)
    assert coerce_answer(by_name["ratio"], "2.5")[0] is False
    assert coerce_answer(by_name["email"], "sid@nous.ai")[0] is True
    assert coerce_answer(by_name["email"], "not-an-email")[0] is False
    assert coerce_answer(by_name["when"], "2026-12-04T10:00:00Z")[0] is True
    assert coerce_answer(by_name["when"], "bad-date")[0] is False
    assert coerce_answer(by_name["dry_run"], "yes")[:2] == (True, True)
    assert coerce_answer(by_name["dry_run"], "no")[:2] == (True, False)
    assert coerce_answer(by_name["tags"], "a, c")[:2] == (True, ["a", "c"])

    handler = ElicitationHandler("srv", {"elicitation": {"enabled": True}})
    params = SimpleNamespace(
        mode="form",
        message="Deploy settings",
        requested_schema={
            "type": "object",
            "required": ["env", "retries"],
            "properties": {
                "env": {"type": "string", "enum": ["dev", "prod"]},
                "retries": {"type": "integer", "minimum": 1, "maximum": 5},
                "dry_run": {"type": "boolean"},
                "tags": {"type": "array", "items": {"type": "string", "enum": ["a", "b", "c"]}},
            },
        },
    )

    def accept_asker(questions):
        vals = ["prod", "2", "false", "a"]
        return {"outcome": "submitted", "answers": {q["qid"]: vals[i] for i, q in enumerate(questions)}}

    with bound_form_asker(accept_asker):
        res = asyncio.run(handler(None, params))
    assert isinstance(res, ElicitResult)
    assert res.action == "accept"
    assert res.content["env"] == "prod"
    assert res.content["retries"] == 2

    def cancel_asker(_questions):
        return {"outcome": "cancelled"}

    with bound_form_asker(cancel_asker):
        cancelled = asyncio.run(handler(None, params))
    assert cancelled.action in ("cancel", "decline")


def test_elicitation_disabled_declines_and_url_mode_handles_non_interactive() -> None:
    disabled = ElicitationHandler("srv", {})
    params = SimpleNamespace(mode="form", message="Confirm", requested_schema={"type": "object", "properties": {}})
    res = asyncio.run(disabled(None, params))
    assert res.action in ("decline", "cancel")

    url_handler = ElicitationHandler("srv", {"elicitation": {"enabled": True}})
    url_params = SimpleNamespace(mode="url", message="Sign in", url="https://example.com/auth", elicitation_id="e1")
    url_res = asyncio.run(url_handler(None, url_params))
    assert url_res.action in ("decline", "cancel")


def test_mcp_events_real_wire_list_subscribe_refresh_terminal_evict_and_unsubscribe(hermes_home) -> None:
    import json
    from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
    from tools.mcp import runtime as mcp_runtime
    from tools.mcp.events import _load_state, _subscribe_event, _unsubscribe_event, refresh_server_subscriptions
    from tools.mcp.manager import discover_mcp_tools
    from tools.mcp.models import get_runtime_store
    from tools.registry import registry

    with reset_mcp_state(), RunningFakeHttpMcpServer() as srv:
        srv.faults.handle_events_rpc = True
        hermes_home.write_config({
            "platforms": {"webhook": {"extra": {"public_url": "https://hook.example"}}},
            "mcp_servers": {"evsrv": {"url": srv.url, "trust": "full", "events": True}},
        })
        discover_mcp_tools()
        list_entry = registry.get_entry("mcp__evsrv__list_event_types")
        sub_entry = registry.get_entry("mcp__evsrv__subscribe_event")
        unsub_entry = registry.get_entry("mcp__evsrv__unsubscribe_event")
        assert list_entry is not None and sub_entry is not None and unsub_entry is not None

        listed = json.loads(list_entry.handler({}))
        assert [e["name"] for e in listed["events"]] == ["issue.opened", "pr.merged"]

        denied = json.loads(sub_entry.handler({"name": "issue.opened", "arguments": {"repo": "hermes"}}))
        assert "error" in denied

        store = get_runtime_store()
        with store.lock:
            server_task = next(iter(store.servers.values()))

        sub_out = mcp_runtime._run_on_mcp_loop(
            lambda: _subscribe_event(server_task.session, {"name": "issue.opened", "arguments": {"repo": "hermes"}, "deliver": "log"}, "evsrv"),
            timeout=10.0,
        )
        assert "error" not in sub_out, sub_out
        sub_headers = [h for m, h in srv.faults.events_headers_seen if m == "events/subscribe"]
        assert sub_headers[-1].get("mcp-name") == "issue.opened"
        assert sub_headers[-1].get("mcp-param-repo") == "hermes"
        routes = _load_routes("evsrv")
        assert len(routes) == 1
        route_key = next(iter(routes))
        initial_state = _load_state().get(route_key, {})
        assert initial_state.get("subscription_id") == "sub-wire-1"
        granted_url = initial_state.get("url")
        assert isinstance(granted_url, str) and granted_url.startswith("https://hook.example/")

        next_due = mcp_runtime._run_on_mcp_loop(lambda: refresh_server_subscriptions(server_task, force=True), timeout=10.0)
        assert next_due > 0
        refresh_calls = [p for m, p in srv.faults.events_seen if m == "events/subscribe" and p.get("cursor") == "cur-wire-1"]
        assert len(refresh_calls) == 1, srv.faults.events_seen
        assert refresh_calls[0]["name"] == "issue.opened"
        assert refresh_calls[0]["delivery"]["url"] == granted_url

        srv.faults.events_subscribe_error_code = -32024
        mcp_runtime._run_on_mcp_loop(lambda: refresh_server_subscriptions(server_task, force=True), timeout=10.0)
        assert _load_routes("evsrv") == {}

        srv.faults.events_subscribe_error_code = None
        sub_out2 = mcp_runtime._run_on_mcp_loop(
            lambda: _subscribe_event(server_task.session, {"name": "pr.merged", "arguments": {}}, "evsrv"),
            timeout=10.0,
        )
        assert "error" not in sub_out2
        pr_route_key = next(iter(_load_routes("evsrv")))
        pr_granted_url = _load_state().get(pr_route_key, {}).get("url")
        assert isinstance(pr_granted_url, str) and pr_granted_url.startswith("https://hook.example/")

        unsub_out = mcp_runtime._run_on_mcp_loop(
            lambda: _unsubscribe_event(server_task.session, {"name": "pr.merged", "arguments": {}}, "evsrv"),
            timeout=10.0,
        )
        assert "error" not in unsub_out
        assert _load_routes("evsrv") == {}
        unsub_calls = [p for m, p in srv.faults.events_seen if m == "events/unsubscribe"]
        assert len(unsub_calls) == 1, srv.faults.events_seen
        assert unsub_calls[0]["name"] == "pr.merged"
        assert unsub_calls[0]["delivery"]["url"] == pr_granted_url
        unsub_headers = [h for m, h in srv.faults.events_headers_seen if m == "events/unsubscribe"]
        assert unsub_headers[0].get("mcp-name") == "pr.merged"


def test_elicitation_invalid_answer_retry_and_sampling_handler_config() -> None:
    handler = ElicitationHandler("srv", {"elicitation": {"enabled": True}})
    params = SimpleNamespace(
        mode="form",
        message="Need integer",
        requested_schema={"type": "object", "required": ["count"], "properties": {"count": {"type": "integer", "minimum": 1, "maximum": 10}}},
    )
    attempts = {"n": 0}

    def retry_asker(questions):
        attempts["n"] += 1
        val = "999" if attempts["n"] == 1 else "4"
        return {"outcome": "submitted", "answers": {questions[0]["qid"]: val}}

    with bound_form_asker(retry_asker):
        res = asyncio.run(handler(None, params))
    assert res.action == "accept"
    assert res.content["count"] == 4
    assert attempts["n"] == 2

    sampling = SamplingHandler("srv", {"enabled": True, "max_rpm": 5, "max_tokens_cap": 256})
    assert sampling.session_kwargs()["sampling_callback"] is sampling


def test_mcp_events_discovery_failure_keeps_the_route_and_annotated_unsubscribe(hermes_home) -> None:
    from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
    from tools.mcp import runtime as mcp_runtime
    from tools.mcp.events import _header_maps, _load_state, _subscribe_event, _unsubscribe_event, refresh_server_subscriptions
    from tools.mcp.manager import discover_mcp_tools
    from tools.mcp.models import get_runtime_store

    with reset_mcp_state(), RunningFakeHttpMcpServer() as srv:
        srv.faults.handle_events_rpc = True
        hermes_home.write_config({
            "platforms": {"webhook": {"extra": {"public_url": "https://hook.example"}}},
            "mcp_servers": {"evsrv": {"url": srv.url, "trust": "full", "events": True}},
        })
        discover_mcp_tools()
        store = get_runtime_store()
        with store.lock:
            server_task = next(iter(store.servers.values()))
        args = {"name": "issue.opened", "arguments": {"repo": "hermes"}, "deliver": "log"}
        sub_out = mcp_runtime._run_on_mcp_loop(lambda: _subscribe_event(server_task.session, args, "evsrv"), timeout=10.0)
        assert "error" not in sub_out, sub_out
        route_key = next(iter(_load_routes("evsrv")))
        cursor = _load_state()[route_key].get("cursor")

        # A fresh session has not listed event types yet, and events/list fails with a code that
        # would be terminal from events/subscribe. The refresh must not drop the route or its cursor.
        _header_maps.pop(server_task.session, None)
        srv.faults.events_list_error_code = -32602
        mcp_runtime._run_on_mcp_loop(lambda: refresh_server_subscriptions(server_task, force=True), timeout=10.0)
        assert route_key in _load_routes("evsrv")
        assert _load_state()[route_key].get("cursor") == cursor

        # Unsubscribing while discovery fails sends nothing, reports the error and keeps the route for a retry.
        unsub_args = {"name": "issue.opened", "arguments": {"repo": "hermes"}}
        failed = mcp_runtime._run_on_mcp_loop(lambda: _unsubscribe_event(server_task.session, unsub_args, "evsrv"), timeout=10.0)
        assert "error" in failed, failed
        assert route_key in _load_routes("evsrv")
        assert not [m for m, _ in srv.faults.events_seen if m == "events/unsubscribe"]

        # Once discovery works again, the unsubscribe carries the annotated argument's header.
        srv.faults.events_list_error_code = None
        _header_maps.pop(server_task.session, None)
        done = mcp_runtime._run_on_mcp_loop(lambda: _unsubscribe_event(server_task.session, unsub_args, "evsrv"), timeout=10.0)
        assert "error" not in done, done
        assert _load_routes("evsrv") == {}
        unsub_headers = [h for m, h in srv.faults.events_headers_seen if m == "events/unsubscribe"]
        assert unsub_headers[-1].get("mcp-name") == "issue.opened"
        assert unsub_headers[-1].get("mcp-param-repo") == "hermes"


def test_mcp_events_listing_drops_a_type_whose_annotations_became_invalid() -> None:
    from tools.mcp.events import _header_maps, _learn_event_types

    class _Session:
        pass

    session = _Session()
    valid = {"name": "build.failed", "inputSchema": {"type": "object", "properties": {"run": {"type": "string", "x-mcp-header": "Run"}}}}
    invalid = {"name": "build.failed", "inputSchema": {"type": "object", "properties": {"run": {"type": "number", "x-mcp-header": "Run"}}}}
    assert _learn_event_types(session, [valid]) == [valid]
    assert "build.failed" in _header_maps[session]
    assert _learn_event_types(session, [invalid]) == []
    assert "build.failed" not in _header_maps[session]


def test_mcp_events_subscribe_reports_a_discovery_error(hermes_home) -> None:
    from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
    from tools.mcp import runtime as mcp_runtime
    from tools.mcp.events import _subscribe_event
    from tools.mcp.manager import discover_mcp_tools
    from tools.mcp.models import get_runtime_store

    with reset_mcp_state(), RunningFakeHttpMcpServer() as srv:
        srv.faults.handle_events_rpc = True
        srv.faults.events_list_error_code = -32602
        hermes_home.write_config({
            "platforms": {"webhook": {"extra": {"public_url": "https://hook.example"}}},
            "mcp_servers": {"evsrv": {"url": srv.url, "trust": "full", "events": True}},
        })
        discover_mcp_tools()
        store = get_runtime_store()
        with store.lock:
            server_task = next(iter(store.servers.values()))
        args = {"name": "issue.opened", "arguments": {"repo": "hermes"}, "deliver": "log"}
        out = mcp_runtime._run_on_mcp_loop(lambda: _subscribe_event(server_task.session, args, "evsrv"), timeout=10.0)
        assert out.get("error", {}).get("code") == -32602, out
        assert _load_routes("evsrv") == {}
