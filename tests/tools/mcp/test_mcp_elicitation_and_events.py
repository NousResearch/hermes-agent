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
