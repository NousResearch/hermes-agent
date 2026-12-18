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
from tools.mcp.events import (
    _event_prompt,
    _load_routes,
    _route_name,
    _store_grant,
    _subscribe_params,
    _write_route,
    drop_state,
    events_enabled,
    store_cursor,
)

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

    consent_params = SimpleNamespace(mode="form", message="Proceed?", requested_schema={"type": "object", "properties": {}})
    with bound_form_asker(lambda qs: {"outcome": "submitted", "answers": {qs[0]["qid"]: "Accept"}}):
        consent = asyncio.run(handler(None, consent_params))
    assert consent.action in ("accept", "decline")


def test_elicitation_disabled_declines_and_url_mode_handles_non_interactive() -> None:
    disabled = ElicitationHandler("srv", {})
    params = SimpleNamespace(mode="form", message="Confirm", requested_schema={"type": "object", "properties": {}})
    res = asyncio.run(disabled(None, params))
    assert res.action in ("decline", "cancel")

    url_handler = ElicitationHandler("srv", {"elicitation": {"enabled": True}})
    url_params = SimpleNamespace(mode="url", message="Sign in", url="https://example.com/auth", elicitation_id="e1")
    url_res = asyncio.run(url_handler(None, url_params))
    assert url_res.action in ("decline", "cancel")


def test_sampling_handler_session_kwargs() -> None:
    on = SamplingHandler("srv", {"sampling": {"enabled": True}})
    kwargs = on.session_kwargs()
    assert "sampling_callback" in kwargs
    assert "sampling_capabilities" in kwargs


def test_events_state_grant_cursor_params_and_route_persistence(hermes_home) -> None:
    assert events_enabled({"events": True}) is True
    assert events_enabled({"events": False}) is False
    route = _route_name("my-srv", "issues", {"repo": "hermes"})
    assert route.startswith("mcp-")

    params = _subscribe_params(
        route,
        {"mcp_event": {"name": "issues", "arguments": {"repo": "hermes"}}, "secret": "sec-1"},
        "https://cb.example/hook",
        {},
    )
    assert params["name"] == "issues"
    assert _event_prompt("my-srv", "issues", {"id": 1})

    grant = _store_grant(route, {"subscription_id": "sub-1", "secret": "sec-1", "expires_in": 3600}, "https://cb.example/hook")
    assert grant is None or isinstance(grant, dict)
    _write_route(route, {"mcp_server": "my-srv", "mcp_event": {"name": "issues", "arguments": {}}, "secret": "sec-1"})
    store_cursor(route, "cur-42")
    routes = _load_routes("my-srv")
    assert isinstance(routes, dict)
    drop_state("my-srv")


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


# A stand-in mail + chat connector: one mail event, one channel event that needs a channel, one poll-only event.
_CONNECTOR_CATALOG = [
    {"name": "email.received", "description": "A new email arrives", "delivery": ["webhook", "poll"],
     "inputSchema": {"type": "object", "properties": {"from": {"type": "string"}}}},
    {"name": "message.posted", "description": "A message is posted in a channel", "delivery": ["webhook", "poll"],
     "inputSchema": {"type": "object", "properties": {"channel": {"type": "string"}}, "required": ["channel"]}},
    {"name": "digest.daily", "description": "Daily digest", "delivery": ["poll"]},
]


def _connector(hermes_home, srv, *, public_url):
    from tools.mcp.manager import discover_mcp_tools
    from tools.registry import registry
    srv.faults.handle_events_rpc = True
    srv.faults.events_catalog = _CONNECTOR_CATALOG
    srv.faults.events_forbidden_arguments = [{"channel": "C-private"}]
    webhook = {"extra": {"public_url": "https://hook.example"}} if public_url else {}
    hermes_home.write_config({"platforms": {"webhook": webhook},
                              "mcp_servers": {"chat": {"url": srv.url, "trust": "full", "events": True}}})
    discover_mcp_tools()
    return registry.get_entry("mcp__chat__list_event_types"), registry.get_entry("mcp__chat__subscribe_event")


def test_list_event_types_offers_mail_and_channel_recipes_with_readiness(hermes_home) -> None:
    import json
    from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state

    with reset_mcp_state(), RunningFakeHttpMcpServer() as srv:
        list_entry, _ = _connector(hermes_home, srv, public_url=False)
        listed = json.loads(list_entry.handler({}))
        recipes = {r["recipe"]: r for r in listed["recipes"]}
        assert recipes["incoming_mail"]["event"] == "email.received"
        assert recipes["channel_message"]["event"] == "message.posted"
        assert recipes["channel_message"]["needs"] == ["channel"]
        assert all(not r["ready"] and "public_url" in r["blocked"] for r in recipes.values())
        assert [u["event"] for u in listed["unavailable"]] == ["digest.daily"]
        assert "poll" in listed["unavailable"][0]["reason"]

    with reset_mcp_state(), RunningFakeHttpMcpServer() as srv:
        list_entry, _ = _connector(hermes_home, srv, public_url=True)
        listed = json.loads(list_entry.handler({}))
        assert all(r["ready"] and "blocked" not in r for r in listed["recipes"])


def test_subscribe_checks_readiness_before_asking_consent(hermes_home, monkeypatch) -> None:
    import json
    import approval.prompt
    from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state

    asked = []
    monkeypatch.setattr(approval.prompt, "request_elicitation_consent",
                        lambda *a, **k: asked.append(a) or "accept")
    with reset_mcp_state(), RunningFakeHttpMcpServer() as srv:
        _, sub_entry = _connector(hermes_home, srv, public_url=True)

        def arm(name, arguments=None):
            return json.loads(sub_entry.handler({"name": name, "arguments": arguments or {}}))

        no_access = arm("message.posted", {"channel": "C-private"})
        assert "cannot see" in no_access["error"]
        assert "required" in arm("message.posted")["error"]
        assert "poll" in arm("digest.daily")["error"]
        assert "does not offer" in arm("calendar.changed")["error"]
        assert asked == [] and not [m for m, _ in srv.faults.events_seen if m == "events/subscribe"]
        assert _load_routes("chat") == {}

        armed = arm("message.posted", {"channel": "C-general"})
        assert "error" not in armed, armed
        assert len(asked) == 1 and len(_load_routes("chat")) == 1


def _idle_mail_job(name, prompt, silent, finished=12):
    from cron.executions import create_execution, finish_execution
    from cron.jobs import create_job
    job = create_job(prompt=prompt, schedule="every 15m", name=name, deliver="local")
    for i in range(finished):
        row = create_execution(job["id"], source="scheduler")
        finish_execution(row["id"], success=True, delivery_outcome="suppressed" if i < silent else "delivered")
    return job


def test_idle_mail_poll_is_offered_an_equivalent_trigger_once_and_keeps_polling_until_armed(
        hermes_home, monkeypatch) -> None:
    import json
    import approval.prompt
    import cron.suggestions as store
    from cron.jobs import get_job
    from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state

    monkeypatch.setattr(approval.prompt, "request_elicitation_consent", lambda *a, **k: "accept")
    with reset_mcp_state(), RunningFakeHttpMcpServer() as srv:
        list_entry, _ = _connector(hermes_home, srv, public_url=True)
        alice = _idle_mail_job("Inbox check", "Check my email for anything from alice@example.test", 12)
        bob = _idle_mail_job("Bob mail", "Check my inbox for mail from bob@example.test", 11)
        _idle_mail_job("Busy inbox", "Check my email from carol@example.test", 3)  # mail usually arrives

        listed = json.loads(list_entry.handler({}))
        offers = {s["replace_poll"]["job_id"]: s for s in store.list_pending()}
        assert set(offers) == {alice["id"], bob["id"]} and len(listed["suggested"]) == 2
        assert offers[alice["id"]]["replace_poll"]["arguments"] == {"from": "alice@example.test"}
        assert "12 of its last 12" in offers[alice["id"]]["description"]
        json.loads(list_entry.handler({}))
        assert len(store.list_pending()) == 2  # offered once, never duplicated

        srv.faults.events_subscribe_error_code = -32024  # the server refuses the subscription
        with pytest.raises(store.TriggerSetupError):
            store.accept_suggestion(offers[bob["id"]]["id"])
        assert _load_routes("chat") == {} and get_job(bob["id"])["enabled"] is not False
        assert store.dismiss_suggestion(offers[bob["id"]]["id"])
        json.loads(list_entry.handler({}))
        assert [s["replace_poll"]["job_id"] for s in store.list_pending()] == [alice["id"]]  # decline latched

        srv.faults.events_subscribe_error_code = None
        assert store.accept_suggestion(offers[alice["id"]]["id"])["replace_poll"]["job_id"] == alice["id"]
        (route,) = _load_routes("chat").values()
        assert route["cron_job"] == alice["id"] and route["replaces_poll"]["state"] == "shadow"
        assert route["mcp_event"]["arguments"] == {"from": "alice@example.test"}
        assert get_job(alice["id"])["enabled"] is not False  # polling continues until an event proves the trigger
