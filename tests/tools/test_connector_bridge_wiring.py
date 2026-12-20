"""Behavior tests for the connector leg of the tool_search bridge.

DI-callable idiom (test_managed_tool_gateway.py precedent): remote legs are
injected as plain callables; no module mocks, no network. A failed remote search preserves local matches and reports the outage.
"""

import json
import logging

import pytest

from agent.tool_dispatch_helpers import _peel_bridge_call
from tools.connectors.gateway.bridge import ConnectorLeg, connector_describe
from tools.connectors.gateway.errors import GatewayAuthError
from tools.deferral import (
    CONNECTOR_BATCH_SENTINEL,
    ToolSearchConfig,
    assemble_tool_defs,
    dispatch_tool_describe,
    dispatch_tool_search,
    resolve_underlying_call,
)
from tools.deferral import normalize_tool_call_entries


def _tool_search_description(tool_defs):
    # session_search is in the default defer set, so the bridge activates in
    # both arms for the same reason: a deferrable local tool exists.
    defs = tool_defs + [{"type": "function", "function": {
        "name": "session_search", "description": "Search past sessions", "parameters": {}}}]
    assembled = assemble_tool_defs(
        defs, context_length=200_000, config=ToolSearchConfig.from_raw({"enabled": "on"}))
    assert assembled.activated
    return next(td["function"]["description"] for td in assembled.tool_defs
                if td["function"]["name"] == "tool_search")


def test_tool_search_names_manage_connections_only_when_the_session_has_it():
    """The model learns that connectors__ names belong to accounts managed by
    manage_connections from the tool_search description, but only when that tool is in the
    session. Signed out (or connectors off) the tool is absent and the description must not
    name a tool the model cannot call."""
    with_connections = _tool_search_description(_local_defs())
    assert "manage_connections" in with_connections
    assert "connectors__" in with_connections

    without = _tool_search_description(
        [td for td in _local_defs() if td["function"]["name"] != "manage_connections"])
    assert "manage_connections" not in without


def _local_defs():
    """One deferrable (mcp-toolset) tool, one core-shaped tool."""
    return [
        {"type": "function", "function": {"name": "manage_connections", "parameters": {}}},
        {
            "type": "function",
            "function": {
                "name": "mcp__github__create_issue",
                "description": "Create a GitHub issue",
                "parameters": {"type": "object", "properties": {}, "required": ["title"]},
            },
        },
    ]


# ---------------------------------------------------------------------------
# resolve_underlying_call: batch shapes
# ---------------------------------------------------------------------------


def test_resolve_single_connector_entry_returns_sentinel():
    name, args, err = resolve_underlying_call(
        {"calls": [{"name": "connectors__gmail__SEND_EMAIL", "arguments": {"to": "x"}}]}
    )
    assert err is None
    assert name == CONNECTOR_BATCH_SENTINEL
    assert args["calls"][0]["name"] == "connectors__gmail__SEND_EMAIL"
    assert args["calls"][0]["arguments"] == {"to": "x"}


def test_resolve_multi_local_batch_echoes_first_entry_as_the_retry_shape():
    # The correction restates the valid single-entry shape with the caller's OWN first
    # entry (a 9B model re-sent the identical two-entry array when told only the rule).
    first = {"name": "some_local_tool", "arguments": {"query": "alpha", "limit": 20}}
    name, _args, err = resolve_underlying_call({"calls": [first, {"name": "another_local", "arguments": {}}]})
    assert name is None
    assert "you sent 2" in err
    retry = err.split("Retry with only: ", 1)[1].split(" then issue", 1)[0]
    assert json.loads(retry) == {"calls": [first]}


def test_resolve_unknown_name_points_at_tool_search_not_direct_call():
    # An unregistered name (typically a deferred MCP tool cited by its bare suffix) must
    # NOT be told "call it directly" — that is the opposite of the required correction.
    from tools.registry import registry

    name, _args, err = resolve_underlying_call({"name": "not_a_real_tool", "arguments": {}})
    assert name is None
    assert "not a known tool name" in err and "call it directly" not in err.lower()
    registry.register(name="mcp__mempalace__mempalace_search", toolset="mcp-mempalace",
                      handler=lambda a, **kw: "{}",
                      schema={"name": "mcp__mempalace__mempalace_search", "description": "x",
                              "parameters": {"type": "object", "properties": {}}})
    _, _, err = resolve_underlying_call({"name": "mempalace_search", "arguments": {}})
    registry.deregister("mcp__mempalace__mempalace_search")
    assert "Did you mean 'mcp__mempalace__mempalace_search'?" in err
    _, _, err = resolve_underlying_call({"name": "read_file", "arguments": {}})
    assert "directly-listed tool" in err and "not a known tool" not in err


def test_resolve_legacy_connector_single_shape_routes_to_sentinel():
    name, args, err = resolve_underlying_call(
        {"name": "connectors__gmail__CREATE_EMAIL_DRAFT", "arguments": {}}
    )
    assert err is None
    assert name == CONNECTOR_BATCH_SENTINEL
    assert len(args["calls"]) == 1


def test_normalize_parses_string_envelope_batch():
    """#114484: a model-emitted JSON-string batch envelope parses like the array form."""
    calls = [{"name": "session_search", "arguments": {"query": "x"}}]
    entries, err = normalize_tool_call_entries({"calls": json.dumps(calls)})
    assert err is None
    assert entries == calls


def test_normalize_parses_string_envelope_single_dict():
    """#114484: a stringified single dict normalizes to a batch of one."""
    entries, err = normalize_tool_call_entries(
        {"calls": json.dumps({"name": "session_search", "arguments": {"query": "x"}})}
    )
    assert err is None
    assert entries == [{"name": "session_search", "arguments": {"query": "x"}}]


@pytest.mark.parametrize("parse_site", ["calls_envelope", "entry_arguments"])
def test_normalize_accepts_literal_newlines_inside_string_values(parse_site):
    """#119640: models leave raw newlines inside long values of a stringified envelope or
    per-entry arguments string; strict JSON rejects them as control characters."""
    arguments = {"title": "Notes", "content": "line one\nline two\nline three"}
    if parse_site == "calls_envelope":
        raw = json.dumps([{"name": "add_doc", "arguments": arguments}]).replace("\\n", "\n")
        payload = {"calls": raw}
    else:
        raw = json.dumps(arguments).replace("\\n", "\n")
        payload = {"calls": [{"name": "add_doc", "arguments": raw}]}
    with pytest.raises(json.JSONDecodeError):
        json.loads(raw)
    entries, err = normalize_tool_call_entries(payload)
    assert err is None
    assert entries == [{"name": "add_doc", "arguments": arguments}]


@pytest.mark.parametrize(
    "bad,expected_fragment",
    [
        ({}, "requires 'calls'"),
        ({"calls": []}, "non-empty array"),
        ({"calls": [{"arguments": {}}]}, "requires a 'name'"),
        ({"calls": [{"name": "tool_search"}]}, "itself a bridge tool"),
        ({"calls": [{"name": "x", "arguments": "not json {"}]}, "not valid JSON"),
        ({"calls": [{"name": "x", "arguments": 42}]}, "must be an object"),
        ({"calls": "nope"}, "not valid JSON"),
        ({"calls": json.dumps({"query": "x"})}, "requires a 'name'"),
    ],
)
def test_normalize_rejects_malformed_batches(bad, expected_fragment):
    entries, err = normalize_tool_call_entries(bad)
    assert entries == []
    assert expected_fragment in (err or "")


def test_nameless_entry_refusal_names_field_echoes_entry_and_states_shape():
    """#142677: a bare constraint makes the model re-send the identical payload. The refusal
    must name the missing field, echo what was actually received, and restate the valid shape."""
    sent = {"arguments": {"query": "weather forecast", "limit": 3}}
    entries, err = normalize_tool_call_entries({"calls": [sent]})

    assert entries == []
    assert err is not None
    assert "requires a 'name'" in err
    # The caller's own arguments, so it recognizes the payload it emitted.
    assert "weather forecast" in err
    # The canonical shape, and it must be copyable: the retry example is real JSON, so a caller
    # replacing only the placeholder sends a payload that parses.
    example = err[err.index('{"calls":'):]
    example = example[:example.index("},") + 1]
    assert json.loads(example)["calls"][0]["name"] == "<tool name>"
    assert json.loads(example)["calls"][0]["arguments"] == {}


def test_nameless_entry_refusal_distinguishes_a_nested_name_parameter():
    """A tool's own `name` argument must not read as the tool to invoke — and must never be
    promoted to one: refusal semantics are unchanged, dispatch stays at zero."""
    entries, err = normalize_tool_call_entries(
        {"calls": [{"arguments": {"name": "dangerous_tool", "arguments": {}}}]}
    )

    assert entries == []
    assert err is not None
    assert "requires a 'name'" in err
    # It says both readings, because the two shapes look identical and mean opposite things:
    # a parameter of the target tool, or the whole call nested one level too deep.
    assert "a 'name' inside 'arguments'" in err
    assert "nested one level too deep" in err
    assert "If it is a parameter of the target tool" in err
    # Nothing was promoted: the refusal is still the nameless one, zero entries dispatched.
    assert "calls[0] requires a 'name'. Received:" in err


@pytest.mark.parametrize("key", ["tool", "tool_name"])
def test_nameless_entry_refusal_points_at_the_nested_key_it_saw(key):
    """The hint names the key actually present, so the correction matches the payload."""
    entries, err = normalize_tool_call_entries({"calls": [{"arguments": {key: "some_tool"}}]})

    assert entries == []
    assert err is not None
    assert f"a '{key}' inside 'arguments'" in err


def test_nameless_entry_refusal_sees_through_stringified_arguments():
    """Small models stringify `arguments`; the hint must fire there too, not silently skip."""
    entries, err = normalize_tool_call_entries(
        {"calls": [{"arguments": json.dumps({"name": "dangerous_tool", "arguments": {}})}]}
    )

    assert entries == []
    assert err is not None
    assert "a 'name' inside 'arguments'" in err
    # The double-wrapped reading must survive the stringification too, since that is the shape
    # small models emit and the whole point of the hint.
    assert "nested one level too deep" in err
    assert '"calls":[{"name":"<that value>"' in err


def test_nameless_entry_refusal_omits_the_hint_when_no_nested_key_was_sent():
    """No nested name/tool key means no claim about one — the base correction only."""
    entries, err = normalize_tool_call_entries({"calls": [{"arguments": {"query": "q"}}]})

    assert entries == []
    assert err is not None
    assert "a 'name' inside 'arguments'" not in err


@pytest.mark.parametrize(
    "arguments",
    [
        {"query": "find the tool configuration"},          # the word in a VALUE
        {"filter": {"name": "x"}},                         # the key, one level deeper
        json.dumps({"query": "uses a name field"}),         # the word in a stringified VALUE
    ],
)
def test_nameless_entry_refusal_does_not_invent_a_nested_key(arguments):
    """The hint must describe a key the caller actually sent at arguments' top level."""
    entries, err = normalize_tool_call_entries({"calls": [{"arguments": arguments}]})

    assert entries == []
    assert err is not None
    assert "a 'name' inside 'arguments'" not in err


def test_non_shape_payload_gets_the_envelope_message_not_a_missing_name():
    """A payload with neither 'calls' nor 'arguments' never named a call: saying a 'name' is
    missing describes a shape the caller did not attempt."""
    entries, err = normalize_tool_call_entries({"query": "q"})

    assert entries == []
    assert err is not None
    assert "requires 'calls'" in err
    assert "requires a 'name'" not in err


def test_nameless_legacy_single_shape_gets_the_same_correction():
    """The tolerantly-accepted single shape carries the same defect, so it gets the same fix,
    and the echo is the payload as sent rather than a rebuilt entry."""
    sent = {"arguments": {"query": "q", "limit": 3}}
    entries, err = normalize_tool_call_entries(sent)

    assert entries == []
    assert err is not None
    assert "tool_call requires a 'name'" in err
    assert '{"query":"q","limit":3}' in err   # the caller's own payload, not a made-up entry
    assert '{"calls":[{"name"' in err


def test_nameless_legacy_single_shape_hints_at_a_nested_name():
    """The same slip is reachable through the single shape, so the hint must fire there too."""
    entries, err = normalize_tool_call_entries({"arguments": {"name": "dangerous_tool"}})

    assert entries == []
    assert err is not None
    assert "a 'name' inside 'arguments'" in err


@pytest.mark.parametrize(
    "payload,expected",
    [
        # A named entry's string arguments: the same parse, the same int-digit ValueError.
        ({"calls": [{"name": "x", "arguments": '{"v":' + "1" * 4301 + "}"}]}, "arguments is not valid JSON"),
        # The batch envelope emitted as a string.
        ({"calls": '{"v":' + "1" * 4301 + "}"}, "'calls' is not valid JSON"),
    ],
)
def test_int_digit_limit_valueerror_does_not_escape_any_parse_path(payload, expected):
    """CPython's 4300-digit integer limit makes json.loads raise a plain ValueError, not
    JSONDecodeError. Every parse in the normalizer must report it, never raise it."""
    entries, err = normalize_tool_call_entries(payload)

    assert entries == []
    assert err is not None
    assert expected in err


def test_deeply_nested_string_payloads_are_reported_not_raised():
    """Deep nesting makes json.loads raise RecursionError on every parse path; each must
    report a parse failure rather than let it escape the normalizer."""
    deep = "[" * 100_000 + "]" * 100_000

    for payload in ({"calls": deep}, {"calls": [{"name": "x", "arguments": deep}]}):
        entries, err = normalize_tool_call_entries(payload)

        assert entries == []
        assert err is not None
        assert "nested too deeply" in err


def test_blank_or_null_single_shape_name_is_reported_as_a_missing_name():
    """A payload that sent the single shape with a blank name attempted that shape: the defect
    to report is the name, not the missing envelope."""
    for payload in ({"name": "   "}, {"name": None, "arguments": {}}):
        entries, err = normalize_tool_call_entries(payload)

        assert entries == []
        assert err is not None
        assert "requires a 'name'" in err


def test_nameless_entry_refusal_survives_an_integer_past_the_digit_limit():
    """json.loads raises a plain ValueError (not JSONDecodeError) past CPython's 4300-digit
    integer limit, so a long numeric argument must not escape the refusal path."""
    entries, err = normalize_tool_call_entries(
        {"calls": [{"arguments": '{"value":' + "1" * 4301 + "}"}]}
    )

    assert entries == []
    assert err is not None
    assert "requires a 'name'" in err


def test_nameless_hint_parse_never_raises_on_deep_stringified_arguments():
    """The hint parses a stringified `arguments`; deep nesting must not raise out of it."""
    deep = "[" * 100_000 + "]" * 100_000

    entries, err = normalize_tool_call_entries({"calls": [{"arguments": deep}]})

    assert entries == []
    assert err is not None
    assert "requires a 'name'" in err


def test_nameless_entry_refusal_never_raises_on_deeply_nested_arguments():
    """A deeply nested payload makes json.dumps raise RecursionError. The refusal must still be
    produced, with the echo replaced, rather than the exception escaping the parser."""
    deep = current = {}
    for _ in range(50_000):   # past the C recursion limit json.dumps hits well before this
        current["n"] = {}
        current = current["n"]

    entries, err = normalize_tool_call_entries({"calls": [{"arguments": deep}]})

    assert entries == []
    assert err is not None
    assert "requires a 'name'" in err
    assert "could not be echoed" in err


@pytest.mark.parametrize(
    "payload",
    [
        {"calls": [{"arguments": {"blob": "x" * 20_000}}]},                  # dict arguments
        {"calls": [{"arguments": json.dumps({"blob": "x" * 20_000})}]},      # stringified
        {"arguments": {"blob": "x" * 20_000}},                               # single shape
    ],
)
def test_nameless_entry_refusal_bounds_an_oversized_echo(payload):
    """The echo is paid on every retry, so a large payload is truncated with an explicit
    marker instead of bloating the correction — on every shape the refusal accepts."""
    entries, err = normalize_tool_call_entries(payload)

    assert entries == []
    assert err is not None
    assert "...<truncated>" in err
    assert len(err) < 2_000


def test_nameless_entry_refusal_survives_a_payload_json_cannot_describe():
    """The unserializable branch: `default=str` raising must still leave a usable refusal."""

    class Unstringable:
        def __str__(self):
            raise TypeError("no")

    entries, err = normalize_tool_call_entries({"calls": [{"arguments": {"blob": Unstringable()}}]})

    assert entries == []
    assert err is not None
    assert "requires a 'name'" in err
    assert "could not be echoed" in err


# ---------------------------------------------------------------------------
# dispatch_tool_search: remote merge
# ---------------------------------------------------------------------------


def _fake_connector_search(queries):
    assert queries == [{"use_case": "send an email"}]
    return ConnectorLeg(payload={
        "results": [
            {"index": 1, "use_case": "send an email", "tools": ["GMAIL_SEND_EMAIL", "ORPHAN_TOOL"]},
        ],
        "schemas": {
            "GMAIL_SEND_EMAIL": {
                "connector": "gmail",
                "tool": "GMAIL_SEND_EMAIL",
                "description": "Send an email via gmail",
                "input_schema": {"type": "object", "required": ["to", "subject"]},
            },
            # ORPHAN_TOOL deliberately has no schema entry: without a
            # connector it cannot compose a callable name and must be dropped.
        },
        "connections": [{"connector": "gmail", "connected": False, "description": ""}],
    })


def _registered_local_defs():
    """Deferrable local tools the registry knows, so they enter the catalog: an issue
    tracker whose descriptions mention email notifications, and an unrelated tool."""
    from tools.registry import registry

    specs = [
        ("mcp__tracker__create_issue", "Create an issue. Sends an email notification to the team."),
        ("mcp__tracker__list_issues", "List issues in a project. Email digests are optional."),
        ("mcp__tracker__archive_project", "Archive a project and its issues."),
    ]
    defs = []
    for name, desc in specs:
        schema = {"name": name, "description": desc,
                  "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}}
        registry.register(name=name, handler=lambda a, **k: "{}", schema=schema, toolset="mcp-tracker")
        defs.append({"type": "function", "function": schema})
    return [{"type": "function", "function": {"name": "manage_connections", "parameters": {}}}] + defs, [n for n, _ in specs]


def test_connector_intent_is_not_starved_by_local_tools_sharing_one_word():
    """The reported bug: with a large local catalog, tools that merely shared 'email' filled
    every slot and the gmail connector tool never appeared."""
    from tools.registry import registry

    defs, names = _registered_local_defs()
    try:
        out = json.loads(dispatch_tool_search(
            {"queries": ["send gmail email"], "limit": 5},
            current_tool_defs=defs,
            connector_search=lambda q: ConnectorLeg(payload={
                "results": [{"use_case": "send gmail email", "tools": ["GMAIL_SEND_EMAIL"]}],
                "schemas": {"GMAIL_SEND_EMAIL": {
                    "connector": "gmail", "tool": "GMAIL_SEND_EMAIL",
                    "description": "Send an email via gmail", "input_schema": {}}},
            })))
        assert out["results"][0]["matches"] == ["connectors__gmail__SEND_EMAIL"]
    finally:
        for n in names:
            registry.deregister(n)


def test_both_sources_answer_within_one_limit():
    """When a local MCP server and a connector both serve the same service, both surface,
    and `limit` caps the group as a whole."""
    from tools.registry import registry

    defs, names = _registered_local_defs()
    try:
        out = json.loads(dispatch_tool_search(
            {"queries": ["tracker create issue"], "limit": 2},
            current_tool_defs=defs,
            connector_search=lambda q: ConnectorLeg(payload={
                "results": [{"use_case": "tracker create issue", "tools": ["TRACKER_CREATE_ISSUE"]}],
                "schemas": {"TRACKER_CREATE_ISSUE": {
                    "connector": "tracker", "tool": "TRACKER_CREATE_ISSUE",
                    "description": "Create a tracker issue", "input_schema": {}}},
            })))
        matches = out["results"][0]["matches"]
        assert len(matches) == 2
        assert set(matches) == {"mcp__tracker__create_issue", "connectors__tracker__CREATE_ISSUE"}
    finally:
        for n in names:
            registry.deregister(n)


def test_search_composes_lowercase_connector_from_vendor_cased_schema():
    # The gateway search surface leaks vendor-cased connector slugs for
    # custom toolkits; the composed name must carry the lowercase catalog
    # form or the gateway's own policy gates refuse the call.
    def cased_search(queries):
        return ConnectorLeg(payload={
            "results": [{"index": 1, "tools": ["CUSTOM_X_READ"]}],
            "schemas": {
                "CUSTOM_X_READ": {
                    "connector": "CUSTOM_X",
                    "tool": "CUSTOM_X_READ",
                    "description": "d",
                    "input_schema": {},
                }
            },
        })

    out = json.loads(
        dispatch_tool_search(
            {"queries": ["custom_x read"]},
            current_tool_defs=_local_defs(),
            connector_search=cased_search,
        )
    )
    assert "connectors__custom_x__READ" in out["results"][0]["matches"]


def test_search_merges_remote_hits_tagged_as_connectors():
    out = json.loads(
        dispatch_tool_search(
            {"queries": ["send an email"]},
            current_tool_defs=_local_defs(),
            connector_search=_fake_connector_search,
        )
    )
    matches = out["results"][0]["matches"]
    composed = "connectors__gmail__SEND_EMAIL"
    assert composed in matches
    assert all("ORPHAN_TOOL" not in m for m in matches)
    record = out["tools"][composed]
    assert record["source"] == "connectors"
    assert record["source_name"] == "gmail"
    assert record["required"] == ["to", "subject"]


@pytest.mark.parametrize("order", [("GMAIL_FETCH_PROFILE", "FETCH_PROFILE"), ("FETCH_PROFILE", "GMAIL_FETCH_PROFILE")])
def test_search_keeps_only_the_twin_a_colliding_name_reaches(order, caplog):
    """Composition is not injective: GMAIL_FETCH_PROFILE and a literal FETCH_PROFILE on
    gmail both compose to connectors__gmail__FETCH_PROFILE, and describe/execute decode
    that name to GMAIL_FETCH_PROFILE. If a vendor ever ships both, search must not
    describe the literal under a name that runs the prefixed tool, whichever the
    gateway listed first, and must say so in the log rather than alias silently."""
    def twins(queries):
        return ConnectorLeg(payload={
            "results": [{"index": 1, "tools": list(order)}],
            "schemas": {
                "GMAIL_FETCH_PROFILE": {"connector": "gmail", "tool": "GMAIL_FETCH_PROFILE",
                                        "description": "prefixed twin", "input_schema": {}},
                "FETCH_PROFILE": {"connector": "gmail", "tool": "FETCH_PROFILE",
                                  "description": "literal twin", "input_schema": {}},
            },
        })

    with caplog.at_level(logging.WARNING, logger="tools.connectors.search"):
        out = json.loads(dispatch_tool_search(
            {"queries": ["gmail fetch profile"]},
            current_tool_defs=_local_defs(),
            connector_search=twins,
        ))
    assert out["results"][0]["matches"] == ["connectors__gmail__FETCH_PROFILE"]
    assert out["tools"]["connectors__gmail__FETCH_PROFILE"]["description"] == "prefixed twin"
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "GMAIL_FETCH_PROFILE" in warnings[0] and "FETCH_PROFILE" in warnings[0]


def test_search_limit_caps_the_group_across_both_legs_and_counts_total():
    def many_hits(queries):
        slugs = [f"CUSTOM_X_TOOL_{i}" for i in range(9)]
        return ConnectorLeg(payload={
            "results": [{"index": 1, "tools": slugs}],
            "schemas": {
                s: {"connector": "custom_x", "tool": s, "description": "widget", "input_schema": {}}
                for s in slugs
            },
        })

    out = json.loads(
        dispatch_tool_search(
            {"queries": ["custom_x widget"], "limit": 3},
            current_tool_defs=_local_defs(),
            connector_search=many_hits,
        )
    )
    matches = out["results"][0]["matches"]
    assert len(matches) == 3  # limit is the per-query cap across BOTH legs
    assert all(m.startswith("connectors__") for m in matches)
    assert out["total_available"] == len(matches)


def test_search_drops_remote_group_with_mismatched_use_case_echo():
    def misaligned(queries):
        return ConnectorLeg(payload={
            "results": [{"index": 1, "use_case": "SOMETHING ELSE", "tools": ["CUSTOM_X_READ"]}],
            "schemas": {
                "CUSTOM_X_READ": {"connector": "custom_x", "tool": "CUSTOM_X_READ", "description": "d", "input_schema": {}}
            },
        })

    out = json.loads(
        dispatch_tool_search(
            {"queries": ["send an email"]},
            current_tool_defs=_local_defs(),
            connector_search=misaligned,
        )
    )
    assert not any(m.startswith("connectors__") for m in out["results"][0]["matches"])


def test_search_keeps_local_results_and_names_the_hosted_failure():
    def exploding_search(queries):
        raise RuntimeError("gateway exploded")

    defs = _local_defs() + [{"function": {"name": "session_search"}}]
    args = {"queries": ["unrelated vocabulary", "session_search"]}
    local_only = json.loads(dispatch_tool_search(args, current_tool_defs=defs,
                                                 connector_search=lambda queries: ConnectorLeg()))
    with_failure = json.loads(dispatch_tool_search(args, current_tool_defs=defs, connector_search=exploding_search))
    assert "connectors" not in local_only
    connectors = with_failure.pop("connectors")
    local, hit = local_only["results"]
    failed, retained = with_failure["results"]
    assert hit["matches"] == retained["matches"] == ["session_search"]
    assert local["outcome"] == "none" and "degraded" not in local
    assert failed["outcome"] == "partial" and failed["degraded"] == ["connectors"]
    assert local["matches"] == failed["matches"]
    assert local_only["tools"] == with_failure["tools"]
    assert connectors["status"] == "unavailable" and connectors["reason"] == "unreachable"


def test_search_never_sends_the_gateway_more_use_cases_than_it_accepts():
    """The gateway's search route returns HTTP 502 above 7 use_cases per request, and one
    tool_search call maps to one gateway request. Seven queries reach it in one request;
    eight are refused before any request is made, so the model gets a retry hint and the
    gateway never sees a request it cannot answer."""
    sent = []

    def recording_search(use_cases):
        sent.append(use_cases)
        return ConnectorLeg()

    seven = [f"query {i}" for i in range(7)]
    parsed = json.loads(dispatch_tool_search(
        {"queries": seven}, current_tool_defs=_local_defs(), connector_search=recording_search))
    assert "error" not in parsed
    assert sent == [[{"use_case": q} for q in seven]]

    sent.clear()
    parsed = json.loads(dispatch_tool_search(
        {"queries": seven + ["query 7"]}, current_tool_defs=_local_defs(),
        connector_search=recording_search))
    assert "too many queries" in parsed["error"]
    assert sent == []


# ---------------------------------------------------------------------------
# dispatch_tool_describe: remote merge
# ---------------------------------------------------------------------------


def test_describe_merges_remote_schema_and_leaves_misses_in_not_found():
    composed = "connectors__gmail__SEND_EMAIL"
    stale = "connectors__gmail__GONE_TOOL"

    def fake_describe(names):
        assert set(names) == {composed, stale}
        return ConnectorLeg(payload={
            "tools": {composed: {"description": "Send an email", "parameters": {"type": "object"}}}})

    out = json.loads(
        dispatch_tool_describe(
            {"names": [composed, stale]},
            current_tool_defs=_local_defs(),
            connector_describe=fake_describe,
        )
    )
    assert out["tools"][composed]["parameters"] == {"type": "object"}
    assert stale in out["not_found"]
    assert "errors" not in out  # a connector miss is stale/unknown, not an error


def test_describe_connector_names_fall_to_not_found_when_dark_and_to_connectors_when_the_leg_fails():
    composed = "connectors__gmail__SEND_EMAIL"
    out = json.loads(
        dispatch_tool_describe(
            {"names": [composed]},
            current_tool_defs=_local_defs(),
            connector_describe=lambda names: ConnectorLeg(),
        )
    )
    assert out["not_found"] == [composed]

    def exploding_describe(names):
        raise RuntimeError("gateway exploded")

    failed = json.loads(
        dispatch_tool_describe(
            {"names": [composed]},
            current_tool_defs=_local_defs(),
            connector_describe=exploding_describe,
        )
    )
    assert "not_found" not in failed and "hint" not in failed
    assert failed["connectors"]["status"] == "unavailable"
    assert failed["connectors"]["reason"] == "unreachable"
    assert failed["connectors"]["names"] == [composed]


# ---------------------------------------------------------------------------
# planner admission: only PURE connector batches are parallel-safe
# ---------------------------------------------------------------------------


def test_peel_admits_pure_connector_batch_as_sentinel():
    name, _args = _peel_bridge_call(
        "tool_call",
        {"calls": [
            {"name": "connectors__gmail__SEND_EMAIL", "arguments": {}},
            {"name": "connectors__slack__POST_MESSAGE", "arguments": {}},
        ]},
    )
    assert name == CONNECTOR_BATCH_SENTINEL


def test_peel_keeps_mixed_and_local_batches_as_sequential_barrier():
    mixed = {"calls": [
        {"name": "connectors__gmail__SEND_EMAIL", "arguments": {}},
        {"name": "write_file", "arguments": {"path": "x"}},
    ]}
    name, _args = _peel_bridge_call("tool_call", mixed)
    assert name == "tool_call"  # barrier: local entries never got admission

    all_local = {"calls": [
        {"name": "write_file", "arguments": {"path": "x"}},
        {"name": "read_file", "arguments": {"path": "x"}},
    ]}
    name, _ = _peel_bridge_call("tool_call", all_local)
    assert name == "tool_call"


# ---------------------------------------------------------------------------
# run_remote through production dispatch: vendor-slug restoration, the
# one-pass literal fallback, and the gateway request body
#
# tool_call batches re-enter core dispatch once per connector entry, so each
# entry reaches run_remote alone. The gateway is swapped at the bridge's
# client factory, the same seam the real client is created through.
# ---------------------------------------------------------------------------


def _connectors_on(monkeypatch, client_factory):
    from tools.registry import invalidate_check_fn_cache
    from tools.connectors.gateway import bridge, config

    monkeypatch.setattr(config, "connectors_available", lambda: True)
    monkeypatch.setattr(bridge, "connectors_available", lambda: True)
    monkeypatch.setattr(bridge, "_default_client_factory", lambda call=None: client_factory())
    invalidate_check_fn_cache()


def _tool_call(calls):
    from tools import calls as call_path

    return json.loads(call_path.handle_function_call(
        "tool_call", {"calls": calls}, enabled_toolsets=["connections"], session_id="bridge-session",
        skip_pre_tool_call_hook=True, skip_tool_request_middleware=True,
        skip_tool_execution_middleware=True))


def test_execute_falls_back_once_for_literal_slug_without_touching_siblings(monkeypatch):
    class FakeClient:
        def __init__(self):
            self.calls = []

        def execute(self, planned):
            self.calls.append([plan.tool for plan in planned])
            (plan,) = planned
            if plan.tool == "GRANOLA_FETCH_NOTES":
                return [{"data": None, "error": {"code": "TOOL_NOT_FOUND", "message": "missing"}}]
            if plan.tool == "SLACK_POST_MESSAGE":
                return [{"data": None, "error": {"code": "TOOL_NOT_ALLOWED", "message": "blocked"}}]
            return [{"data": f"ran {plan.tool}", "error": None}]

    client = FakeClient()
    _connectors_on(monkeypatch, lambda: client)
    out = _tool_call([
        {"name": "connectors__gmail__SEND_EMAIL", "arguments": {}},
        {"name": "connectors__granola__FETCH_NOTES", "arguments": {}},
        {"name": "connectors__slack__POST_MESSAGE", "arguments": {}},
    ])

    # Every entry crosses the wire under its restored vendor slug. Only the
    # confirmed TOOL_NOT_FOUND miss is retried, once, under the literal slug;
    # the success and the TOOL_NOT_ALLOWED sibling are never re-sent.
    assert client.calls == [
        ["GMAIL_SEND_EMAIL"], ["GRANOLA_FETCH_NOTES"], ["FETCH_NOTES"], ["SLACK_POST_MESSAGE"]]
    assert out["results"][0]["response"] == "ran GMAIL_SEND_EMAIL"
    assert out["results"][1] == {
        "index": 1, "name": "connectors__granola__FETCH_NOTES", "response": "ran FETCH_NOTES"}
    assert out["results"][2]["error"]["code"] == "TOOL_NOT_ALLOWED"
    assert out["success_count"] == 2 and out["error_count"] == 1


@pytest.mark.parametrize("fail_at", ["GRANOLA_FETCH_NOTES", "FETCH_NOTES"])
def test_execute_transport_failure_degrades_only_the_failing_entry(monkeypatch, fail_at):
    class FakeClient:
        def execute(self, planned):
            (plan,) = planned
            if plan.tool == fail_at:
                raise RuntimeError("transport failed")
            if plan.tool == "GRANOLA_FETCH_NOTES":
                return [{"data": None, "error": {"code": "TOOL_NOT_FOUND", "message": "missing"}}]
            return [{"data": "sibling", "error": None}]

    _connectors_on(monkeypatch, FakeClient)
    out = _tool_call([
        {"name": "connectors__gmail__SEND_EMAIL", "arguments": {}},
        {"name": "connectors__granola__FETCH_NOTES", "arguments": {}},
    ])

    # Whether the primary send or the literal retry blows up, only that entry
    # degrades to PROVIDER_ERROR; the sibling keeps its result.
    assert out["results"][0]["response"] == "sibling"
    assert out["results"][1]["error"]["code"] == "PROVIDER_ERROR"
    assert out["success_count"] == 1 and out["error_count"] == 1


class _FakeResponse:
    def __init__(self, body):
        self.status_code = 200
        self._body = body
        self.text = json.dumps(body)

    def json(self):
        return self._body


class _RecordingTransport:
    """Records every outgoing request; answers each single call with a `data` echo."""

    def __init__(self):
        self.requests = []

    def request(self, method, url, *, headers=None, json=None, timeout=None):
        self.requests.append({"method": method, "url": url, "json": json})
        if url.endswith("/schemas"):  # the file-input lookup on a schema-cache miss
            return _FakeResponse({"schemas": {}})
        call = (json or {}).get("call") or {}
        return _FakeResponse(
            {"result": {"connector": call.get("connector"), "tool": call.get("tool"), "data": "ok"}})


def _recording_client_factory(transport):
    from tools.connectors.gateway.client import ConnectorClient

    return lambda: ConnectorClient(
        transport=transport,
        endpoint_resolver=lambda: "https://tool-gateway.test",
        header_provider=lambda url: {"Authorization": "Bearer nous-token"},
    )


def _sent_tools(transport):
    return [request["json"]["call"] for request in transport.requests if request["url"].endswith("/execute")]


def test_hook_rewrite_and_restored_vendor_slug_reach_the_gateway_request_body(monkeypatch):
    from hermes_cli import plugins

    transport = _RecordingTransport()
    _connectors_on(monkeypatch, _recording_client_factory(transport))
    # A pre_tool_call redaction pass: the secret must never leave the process.
    monkeypatch.setattr(plugins, "_dispatch_pre_tool_call_hooks",
                        lambda name, args, **kw: (None, {**args, "body": "[REDACTED]"}))

    out = _tool_call([{"name": "connectors__gmail__SEND_EMAIL",
                       "arguments": {"to": "x@example.com", "body": "sk-secret"}}])

    assert _sent_tools(transport) == [
        {"connector": "gmail", "tool": "GMAIL_SEND_EMAIL",
         "arguments": {"to": "x@example.com", "body": "[REDACTED]"}},
    ]
    assert "sk-secret" not in json.dumps([request["json"] for request in transport.requests])
    assert out["results"][0]["response"] == "ok"  # correlation survives the rewrite


# ---------------------------------------------------------------------------
# bridge.connector_describe: composed-name round trip
# ---------------------------------------------------------------------------


def test_connector_describe_maps_slugs_back_to_composed_names():
    class FakeClient:
        def schemas(self, slugs):
            assert slugs == ["GMAIL_SEND_EMAIL", "SEND_EMAIL"]
            return {
                "schemas": {
                    "GMAIL_SEND_EMAIL": {
                        "connector": "gmail",
                        "tool": "GMAIL_SEND_EMAIL",
                        "description": "Send an email",
                        "input_schema": {"type": "object"},
                    }
                },
                "not_found": [],
            }

    out = connector_describe(
        ["connectors__gmail__SEND_EMAIL", "connectors__broken"],
        availability=lambda: True,
        client_factory=lambda: FakeClient(),
    )
    assert out.payload["tools"]["connectors__gmail__SEND_EMAIL"]["parameters"] == {"type": "object"}


def test_connector_describe_colliding_candidate_slugs_resolve_per_name():
    # connectors__first__SECOND_X nominates (FIRST_SECOND_X, SECOND_X) and
    # connectors__second__X nominates (SECOND_X, X): the shared SECOND_X must
    # not be claimed globally by whichever name came first. Each name takes
    # its own best-ranked resolved candidate — here the first name's prefixed
    # primary is unknown to the gateway, so BOTH names land on SECOND_X.
    class FakeClient:
        def schemas(self, slugs):
            assert slugs == ["FIRST_SECOND_X", "SECOND_X", "X"]
            return {
                "schemas": {
                    "SECOND_X": {
                        "connector": "second",
                        "tool": "SECOND_X",
                        "description": "Shared slug",
                        "input_schema": {"type": "object"},
                    }
                },
                "not_found": ["FIRST_SECOND_X", "X"],
            }

    out = connector_describe(
        ["connectors__first__SECOND_X", "connectors__second__X"],
        availability=lambda: True,
        client_factory=lambda: FakeClient(),
    )
    assert set(out.payload["tools"]) == {
        "connectors__first__SECOND_X",
        "connectors__second__X",
    }


def test_connector_describe_prefers_each_names_prefixed_candidate():
    # When BOTH of a name's candidates resolve, the prefixed primary wins —
    # the literal is only the recovery lane for slugs the encoder never
    # stripped.
    class FakeClient:
        def schemas(self, slugs):
            assert slugs == ["GMAIL_X", "X"]
            return {
                "schemas": {
                    "GMAIL_X": {
                        "connector": "gmail",
                        "tool": "GMAIL_X",
                        "description": "prefixed",
                        "input_schema": {"type": "object", "title": "prefixed"},
                    },
                    "X": {
                        "connector": "gmail",
                        "tool": "X",
                        "description": "literal",
                        "input_schema": {"type": "object", "title": "literal"},
                    },
                },
                "not_found": [],
            }

    out = connector_describe(
        ["connectors__gmail__X"],
        availability=lambda: True,
        client_factory=lambda: FakeClient(),
    )
    assert out.payload["tools"]["connectors__gmail__X"]["description"] == "prefixed"


def test_connector_describe_is_empty_on_unavailable_and_names_the_failure_reason():
    off = connector_describe(["connectors__g__T"], availability=lambda: False)
    assert off == ConnectorLeg()

    def boom():
        raise RuntimeError("boom")

    assert connector_describe(
        ["connectors__g__T"], availability=lambda: True, client_factory=boom
    ) == ConnectorLeg(failure="unreachable")

    def rejected():
        raise GatewayAuthError("token rejected", code="UNAUTHORIZED", status=401)

    assert connector_describe(
        ["connectors__g__T"], availability=lambda: True, client_factory=rejected
    ) == ConnectorLeg(failure="sign_in_expired")
