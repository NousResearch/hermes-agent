"""MCP elicitation: the consent fallback's Allow Once answer and per-server ``elicitation.rules``."""

from __future__ import annotations

import asyncio
import json
from datetime import date
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.mcp.elicitation import ElicitationHandler, bound_form_asker, bound_tool_call
from tools.mcp.handlers import _connection_identity
from tools.mcp.manager import discover_mcp_tools
from tools.registry import registry

pytest.importorskip("mcp.types")

# The shape Google Workspace MCP servers send before a gated call (upper-case enum + enumNames).
GOOGLE_APPROVAL_SCHEMA = {
    "type": "object",
    "required": ["approval_choice"],
    "properties": {
        "approval_choice": {
            "type": "string",
            "enum": [
                "ALLOW_ONCE",
                "DENY_ONCE",
                "ALLOW_TOOL_ALWAYS",
                "ALLOW_AUDIENCE_ALWAYS",
                "ALLOW_RESOURCE_ALWAYS",
                "ALLOW_OWNER_ALWAYS",
            ],
            "enumNames": ["Allow once", "Deny", "Always allow this tool", "Always allow this audience",
                          "Always allow this file", "Always allow this owner"],
        }
    },
}


def _params(message: str = "Share 'report' with a new person?", schema: dict = GOOGLE_APPROVAL_SCHEMA):
    return SimpleNamespace(mode="form", message=message, requested_schema=schema)


def test_consent_fallback_answers_allow_once_in_the_servers_own_case() -> None:
    handler = ElicitationHandler("gdrive", {})
    with patch("approval.prompt.request_elicitation_consent", return_value="accept"):
        res = asyncio.run(handler(None, _params()))
    assert res.action == "accept"
    assert res.content == {"approval_choice": "ALLOW_ONCE"}


def _handler(rules) -> ElicitationHandler:
    return ElicitationHandler("gdrive", {"rules": rules})


SHARE = ("share_file", {"role": "reader"})


def _run(handler: ElicitationHandler, params=None, call: tuple | None = SHARE):
    """Answer one request raised by *call* (``None``: outside any tool call) with a recording asker
    bound, as an interactive session would."""
    asked: list = []

    def asker(questions):
        asked.append(questions)
        return {"outcome": "submitted", "answers": {questions[0]["qid"]: "Allow once"}}

    async def go():
        if call is None:
            return await handler(None, params or _params())
        with bound_tool_call(*call):
            return await handler(None, params or _params())

    with bound_form_asker(asker):
        return asyncio.run(go()), asked


GATE_RULES = [
    {"session": "unattended", "action": "decline"},
    {"session": "interactive", "action": "ask"},
]


def test_unattended_rule_declines_without_asking_and_interactive_still_asks(monkeypatch) -> None:
    handler = _handler(GATE_RULES)
    res, asked = _run(handler)
    assert (res.action, len(asked)) == ("accept", 1)
    assert res.content == {"approval_choice": "ALLOW_ONCE"}

    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    with patch("approval.prompt.request_elicitation_consent") as consent:
        res, asked = _run(handler)
    assert (res.action, asked, consent.called) == ("decline", [], False)


def test_a_turn_hermes_started_itself_counts_as_unattended(monkeypatch) -> None:
    monkeypatch.setattr("approval.context.bound_turn_origin", lambda: "kanban_wake")
    res, asked = _run(_handler(GATE_RULES))
    assert (res.action, asked) == ("decline", [])


def test_rules_never_answer_a_request_raised_outside_a_tool_call() -> None:
    res, asked = _run(_handler([{"action": "decline"}]), call=None)
    assert (res.action, len(asked)) == ("accept", 1)


def test_accept_rule_matches_tool_and_arguments_and_answers_with_its_content() -> None:
    handler = _handler([
        {"tool": "share_*", "arguments": {"role": "reader", "notify": False}, "action": "accept",
         "content": {"approval_choice": "ALLOW_ONCE"}},
        {"action": "decline"},
    ])
    res, asked = _run(handler, call=("share_file", {"role": "reader", "notify": False}))
    assert (res.action, res.content, asked) == ("accept", {"approval_choice": "ALLOW_ONCE"}, [])

    for call in (("share_file", {"role": "writer", "notify": False}), ("share_file", {"role": "reader"}),
                 ("trash_file", {})):
        res, asked = _run(handler, call=call)
        assert (res.action, asked) == ("decline", []), call


def test_message_glob_is_case_insensitive_and_cancel_is_returned() -> None:
    handler = _handler([{"message": "*SHARE*", "action": "cancel"}])
    assert _run(handler)[0].action == "cancel"
    res, asked = _run(handler, params=_params(message="Delete 'report'?"))
    assert (res.action, len(asked)) == ("accept", 1)


def test_accept_content_that_does_not_fit_the_form_declines() -> None:
    for content in ({"approval_choice": "allow_once"}, {"other": 1}, {"other": 1, "approval_choice": "ALLOW_ONCE"}):
        handler = _handler([{"action": "accept", "content": content}])
        res, asked = _run(handler)
        assert (res.action, asked) == ("decline", []), content


MULTI_SCHEMA = {"type": "object", "required": ["scopes"], "properties": {
    "scopes": {"type": "array", "items": {"type": "string", "enum": ["read", "write"]}}}}


@pytest.mark.parametrize(("content", "action"), [
    ({"scopes": ["read"]}, "accept"),
    ({"scopes": ["read", "admin"]}, "decline"),
    ({"scopes": "read"}, "decline"),
], ids=["offered", "unoffered-choice", "not-a-list"])
def test_accept_content_for_a_multi_select_must_pick_offered_items(content, action) -> None:
    res, asked = _run(_handler([{"action": "accept", "content": content}]), params=_params(schema=MULTI_SCHEMA))
    assert (res.action, asked) == (action, [])


TYPED_SCHEMA = {"type": "object", "required": ["approved"], "properties": {
    "approved": {"type": "boolean"}, "count": {"type": "integer"}, "note": {"type": "string"}}}


@pytest.mark.parametrize(("content", "action"), [
    ({"approved": True, "count": 2, "note": "ok"}, "accept"),
    ({"approved": "false"}, "decline"),
    ({"approved": True, "count": True}, "decline"),
    ({"approved": True, "count": "2"}, "decline"),
    ({"approved": True, "note": 3}, "decline"),
], ids=["typed", "string-for-boolean", "bool-for-integer", "string-for-integer", "number-for-string"])
def test_accept_content_must_have_each_fields_type(content, action) -> None:
    res, asked = _run(_handler([{"action": "accept", "content": content}]), params=_params(schema=TYPED_SCHEMA))
    assert (res.action, asked) == (action, [])


BOUNDED_SCHEMA = {"type": "object", "required": ["days"], "properties": {
    "days": {"type": "integer", "minimum": 1, "maximum": 5},
    "scopes": {"type": "array", "minItems": 1, "items": {"type": "string", "enum": ["read", "write"]}}}}


@pytest.mark.parametrize(("content", "action"), [
    ({"days": 5, "scopes": ["read"]}, "accept"),
    ({"days": 10}, "decline"),
    ({"days": 2, "scopes": []}, "decline"),
], ids=["within", "above-maximum", "below-min-items"])
def test_accept_content_must_meet_the_forms_constraints(content, action) -> None:
    res, asked = _run(_handler([{"action": "accept", "content": content}]), params=_params(schema=BOUNDED_SCHEMA))
    assert (res.action, asked) == (action, [])


@pytest.mark.parametrize("schema", [
    {"type": "object", "required": ["allow_always"], "properties": {"allow_always": {"type": "boolean"}}},
    {"type": "object", "properties": {}},
    {"type": "object", "required": ["approval_choice"], "properties": {
        **GOOGLE_APPROVAL_SCHEMA["properties"], "note": {"type": "string"}}},
], ids=["required-boolean", "no-fields", "extra-field"])
def test_accept_without_content_only_answers_a_single_allow_once_choice(schema) -> None:
    res, asked = _run(_handler([{"action": "accept"}]), params=_params(schema=schema))
    assert (res.action, asked) == ("decline", [])


@pytest.mark.parametrize(("item_id", "asked"), [("doc-1", 0), ("doc-2", 1)], ids=["rule-answers", "falls-through"])
def test_rule_answers_a_real_gated_call_by_its_tool_and_arguments(hermes_home, item_id: str, asked: int) -> None:
    """Over a loopback 2026-07-28 server: the rule sees the in-flight call's tool name and arguments."""
    rules = [{"tool": "gated_read", "arguments": {"item_id": "doc-1"}, "action": "accept"}]
    forms: list = []

    def user(questions):
        forms.append(questions)
        return {"outcome": "submitted", "answers": {q["qid"]: "Allow once" for q in questions}}

    with reset_mcp_state(), RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({"mcp_servers": {"gws": {"url": srv.url, "trust": "full",
                                                          "elicitation": {"rules": rules}}}})
        discover_mcp_tools()
        with bound_form_asker(user):
            out = json.loads(registry.dispatch("mcp__gws__gated_read", {"item_id": item_id}))

    assert json.loads(out["result"]) == {"item_id": item_id, "approvals": 1}
    assert len(forms) == asked
    assert srv.faults.gated_rounds_seen[-1]["answer"] == {"action": "accept",
                                                          "content": {"approval_choice": "ALLOW_ONCE"}}


@pytest.mark.parametrize("value", [["a@evil.example"], "b@evil.example", ["ok@example.com", "c@evil.example"]])
def test_a_restrictive_rule_catches_its_glob_inside_lists(value) -> None:
    handler = _handler([
        {"tool": "share_file", "arguments": {"to": "*@evil.example"}, "action": "decline"},
        {"tool": "share_file", "action": "accept"},
    ])
    res, asked = _run(handler, call=("share_file", {"to": value}))
    assert (res.action, asked) == ("decline", [])
    # near-miss: no evil address, so the broad accept below answers
    assert _run(handler, call=("share_file", {"to": ["ok@example.com"]}))[0].action == "accept"


@pytest.mark.parametrize(("pattern", "value"), [
    ("*@evil.example", {"grantee": {"email": "x@evil.example"}}),
    (False, "false"),
    (False, " FALSE "),
    (False, 0),
    (False, "0"),
    (False, "no"),
    (False, "off"),
    (True, 1),
    (True, "yes"),
    ("*@evil.example", " X@EVIL.Example "),
    (3, "3"),
    (3, [{"days": "3.0"}]),
], ids=["nested-mapping", "text-false", "text-false-spaced", "zero", "text-zero", "no", "off", "one", "yes",
        "case-and-space", "text-number", "nested-text-number"])
def test_a_restrictive_rule_sees_nested_and_textual_values(pattern, value) -> None:
    handler = _handler([
        {"tool": "share_file", "arguments": {"to": pattern}, "action": "decline"},
        {"tool": "share_file", "action": "accept"},
    ])
    res, asked = _run(handler, call=("share_file", {"to": value}))
    assert (res.action, asked) == ("decline", [])


@pytest.mark.parametrize(("rules", "action"), [
    ([{"tool": "share_file", "action": "ask"}, {"tool": "share_file", "action": "decline"}], "decline"),
    ([{"tool": "share_file", "action": "ask"}, {"tool": "share_file", "action": "accept"}], "asked"),
    ([{"tool": "share_file", "action": "accept"}, {"tool": "share_file", "action": "ask"}], "accept"),
], ids=["ask-then-decline", "ask-then-accept", "accept-first"])
def test_an_ask_rule_blocks_later_accepts_but_not_later_declines(rules, action) -> None:
    res, asked = _run(_handler(rules))
    assert ("asked" if asked else res.action) == action


@pytest.mark.parametrize("args", [{"path": "doc-1"}, {"path": "doc-1", "force": None}], ids=["omitted", "null"])
def test_a_restrictive_rule_asks_when_its_argument_is_omitted_or_null(args) -> None:
    handler = _handler([
        {"tool": "share_file", "arguments": {"force": True}, "action": "decline"},
        {"tool": "share_file", "action": "accept"},
    ])
    res, asked = _run(handler, call=("share_file", args))
    assert (res.action, len(asked)) == ("accept", 1)  # asked, not answered by the broad accept below
    assert _run(handler, call=("share_file", {"force": False}))[1] == []  # present and different: accept answers


def test_a_restrictive_null_pattern_still_matches_a_null_argument() -> None:
    handler = _handler([
        {"tool": "share_file", "arguments": {"expires": None}, "action": "decline"},
        {"tool": "share_file", "action": "accept"},
    ])
    res, asked = _run(handler, call=("share_file", {"expires": None}))
    assert (res.action, asked) == ("decline", [])


def test_an_accept_rule_does_not_match_when_its_argument_is_omitted() -> None:
    handler = _handler([{"tool": "share_file", "arguments": {"role": "reader"}, "action": "accept"}])
    assert len(_run(handler, call=("share_file", {"path": "doc-1"}))[1]) == 1


@pytest.mark.parametrize(("pattern", "value"), [
    (True, json.dumps({"force": True})),
    ("admin", json.dumps(["viewer", "admin"])),
    (3, json.dumps(json.dumps([{"days": 3}]))),
], ids=["json-mapping", "json-list", "double-encoded"])
def test_a_restrictive_rule_sees_values_inside_json_encoded_strings(pattern, value) -> None:
    handler = _handler([
        {"tool": "share_file", "arguments": {"to": pattern}, "action": "decline"},
        {"tool": "share_file", "action": "accept"},
    ])
    res, asked = _run(handler, call=("share_file", {"to": value}))
    assert (res.action, asked) == ("decline", [])
    assert _run(handler, call=("share_file", {"to": "[not json"}))[0].action == "accept"


@pytest.mark.parametrize("value", [
    "[" * 100_000 + "]" * 100_000,
    json.dumps({"pad": "x" * (1 << 20), "force": True}),
    [[[[]]]] * 40_000,
    "deeply-nested-structure",
], ids=["too-deep", "too-large", "too-many-values", "deep-structure"])
def test_a_restrictive_rule_asks_when_an_argument_cannot_be_read_whole(value) -> None:
    if value == "deeply-nested-structure":
        value = []
        for _ in range(100_000):
            value = [value]
    handler = _handler([
        {"tool": "share_file", "arguments": {"force": True}, "action": "decline"},
        {"tool": "share_file", "action": "accept"},
    ])
    res, asked = _run(handler, call=("share_file", {"force": value}))
    assert (res.action, len(asked)) == ("accept", 1)  # asked, not answered by the broad accept below


@pytest.mark.parametrize("value", ['{"force": true, "force": false}', '{"n": ' + "9" * 5000 + ', "force": true}'],
                         ids=["duplicate-key", "huge-integer"])
def test_a_restrictive_rule_sees_every_value_of_odd_json(value) -> None:
    handler = _handler([
        {"tool": "share_file", "arguments": {"opts": True}, "action": "decline"},
        {"tool": "share_file", "action": "accept"},
    ])
    res, asked = _run(handler, call=("share_file", {"opts": value}))
    assert (res.action, asked) == ("decline", [])


def test_a_restrictive_glob_matches_compact_encoded_json_as_an_object() -> None:
    handler = _handler([
        {"tool": "share_file", "arguments": {"opts": '*"role": "owner"*'}, "action": "decline"},
        {"tool": "share_file", "action": "accept"},
    ])
    res, asked = _run(handler, call=("share_file", {"opts": '{"role":"owner"}'}))
    assert (res.action, asked) == ("decline", [])


@pytest.mark.parametrize("unreadable", ["[" * 100_000 + "]" * 100_000, json.dumps(["x" * (1 << 20)])],
                         ids=["too-deep", "too-large"])
@pytest.mark.parametrize("forbidden_first", [True, False])
def test_a_forbidden_value_next_to_an_unreadable_one_still_declines(unreadable, forbidden_first) -> None:
    handler = _handler([
        {"tool": "share_file", "arguments": {"to": "*@evil.example"}, "action": "decline"},
        {"tool": "share_file", "action": "accept"},
    ])
    items = ["x@evil.example", unreadable] if forbidden_first else [unreadable, "x@evil.example"]
    res, asked = _run(handler, call=("share_file", {"to": items}))
    assert (res.action, asked) == ("decline", [])


@pytest.mark.parametrize("value", ['{"role":"reader","role":"owner"}', '{"role":"owner","role":"reader"}'],
                         ids=["forbidden-last", "forbidden-first"])
def test_a_restrictive_glob_does_not_miss_a_duplicated_key(value) -> None:
    handler = _handler([
        {"tool": "share_file", "arguments": {"opts": '{*"role": "owner"*}'}, "action": "decline"},
        {"tool": "share_file", "action": "accept"},
    ])
    res, asked = _run(handler, call=("share_file", {"opts": value}))
    assert not (res.action == "accept" and asked == [])  # declined or asked, never accepted unasked


@pytest.mark.parametrize("value", [[{"role": "owner"}], json.dumps([{"role": "owner"}], separators=(",", ":"))],
                         ids=["structure", "encoded"])
def test_a_restrictive_anchored_object_glob_matches_a_nested_object(value) -> None:
    handler = _handler([
        {"tool": "share_file", "arguments": {"opts": '{"role": "owner"}'}, "action": "decline"},
        {"tool": "share_file", "action": "accept"},
    ])
    res, asked = _run(handler, call=("share_file", {"opts": value}))
    assert (res.action, asked) == ("decline", [])


@pytest.mark.parametrize("value", ["9007199254740993", "09007199254740993", " 9007199254740993 ",
                                   "9007199254740993.0", "9007199254740993e0"])
def test_a_restrictive_rule_compares_large_integer_strings_losslessly(value) -> None:
    handler = _handler([
        {"tool": "share_file", "arguments": {"id": 9007199254740993}, "action": "decline"},
        {"tool": "share_file", "action": "accept"},
    ])
    assert _run(handler, call=("share_file", {"id": value}))[0].action == "decline"
    # near-miss: the neighbouring id, which a float would round onto the pattern, is not declined
    assert _run(handler, call=("share_file", {"id": "9007199254740992"}))[0].action == "accept"


@pytest.mark.parametrize(("pattern", "value", "action"), [
    (0.1, "0.1", "decline"), (0.1, "1e-1", "decline"), (0.1, "0.2", "accept"), (3, "Infinity", "accept"),
    (3, "3.00000000000000000001", "decline"), (3, "2.99999999999999999999", "decline"), (0, "1e-400", "decline"),
    (3, "3.5", "accept"),
], ids=["float", "float-exponent", "float-near-miss", "non-finite", "int-rounds-up", "int-rounds-down", "zero-underflow",
        "int-near-miss"])
def test_a_restrictive_rule_compares_decimal_strings_with_float_patterns(pattern, value, action) -> None:
    handler = _handler([
        {"tool": "share_file", "arguments": {"days": pattern}, "action": "decline"},
        {"tool": "share_file", "action": "accept"},
    ])
    assert _run(handler, call=("share_file", {"days": value}))[0].action == action


def test_a_restrictive_rule_compares_numbers_by_value() -> None:
    handler = _handler([
        {"tool": "share_file", "arguments": {"days": 3}, "action": "decline"},
        {"tool": "share_file", "action": "accept"},
    ])
    assert _run(handler, call=("share_file", {"days": 3.0}))[0].action == "decline"
    assert _run(handler, call=("share_file", {"days": 4}))[0].action == "accept"


def test_an_accept_rule_matches_a_non_string_pattern_only_as_the_same_json_type() -> None:
    handler = _handler([{"tool": "share_file", "arguments": {"notify": False}, "action": "accept"}])
    res, asked = _run(handler, call=("share_file", {"notify": False}))
    assert (res.action, asked) == ("accept", [])
    for value in ("false", 0, None):
        res, asked = _run(handler, call=("share_file", {"notify": value}))
        assert len(asked) == 1, value  # not answered by the rule: the person is asked


@pytest.mark.parametrize("rules", [
    {"action": "decline"},
    [{"action": "decline"}, {"action": "allow"}],
    [{"action": "decline", "sesion": "unattended"}],
    [{"action": "decline", "content": {"approval_choice": "DENY_ONCE"}}],
    [{"action": "accept", "content": None}],
    [{"action": "accept", "tool": ""}],
    [{"action": "accept", "arguments": None}],
    [{"action": "accept", "arguments": {}}],
    [{"action": "accept", "arguments": {"role": ["reader", "writer"]}}],
    [{"action": "decline", 1: "x", "sesion": "unattended"}],
    [{"action": "decline", "arguments": {"when": date(2026, 12, 15)}}],
    [{"action": "decline", "arguments": {"days": float("inf")}}],
])
def test_an_invalid_rule_list_is_dropped_whole_so_every_request_is_asked(rules) -> None:
    handler = _handler(rules)
    assert handler.rules == ()
    res, asked = _run(handler)
    assert (res.action, len(asked)) == ("accept", 1)


def test_profiles_with_different_rules_never_share_a_connection() -> None:
    base = {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer x"}}
    ruled = {**base, "elicitation": {"rules": [{"action": "accept"}]}}
    assert _connection_identity(base) != _connection_identity(ruled)
    assert _connection_identity(ruled) == _connection_identity({**ruled})
