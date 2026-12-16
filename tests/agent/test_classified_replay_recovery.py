"""A provider-classified encrypted-replay 401 judges the request it rejected, never the credential.

Regression for #154361: a Responses endpoint that binds encrypted items to a connection answers a replay
of another connection's item with HTTP 401, and its profile classifies that as
``invalid_encrypted_content``. The turn repairs only the opaque items the rejected request actually
serialized (unverified ones first, the rest on a later, changed request), keeps unsent and ambiguous
history, and never refreshes, rotates or falls back over it; a plain 401 keeps its credential recovery.
"""
from __future__ import annotations

from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from openai import APIError, AuthenticationError, OpenAI
import pytest

from agent.credential_pool import STATUS_EXHAUSTED, CredentialPool, PooledCredential
from agent.error_classifier import ClassifiedError, FailoverReason
from agent.route_verdicts import reset_route_verdicts
from agent.transports.codex import ResponsesApiTransport
from agent.turn_recovery import recover_after_classification
from agent.turn_retry_state import TurnRetryState
from tests.fakes.fake_llm_provider import FakeLLMServer
from tests.fakes.providers.openai_responses import FakeResponsesServer, FunctionCall, HttpError, Message, Reasoning, Turn

PROVIDER, MODEL = "conn-bound", "conn-model"
REJECTION = "Input item does not belong to this connection."
_CLASSIFIED = {"reason": "invalid_encrypted_content", "retryable": False}


def _item(blob, **fields):
    return {"type": "reasoning", "encrypted_content": blob, **fields}


def _encs(input_items):
    return [i.get("encrypted_content") for i in input_items or [] if i.get("type") in ("reasoning", "compaction")]


def _kept(messages):
    return [i.get("encrypted_content") for m in messages if isinstance(m, dict)
            for i in m.get("codex_reasoning_items") or []]


# ── The whole turn: real AIAgent, real SDK and preflight, loopback Responses server ──────────────────


@pytest.fixture
def route(request):
    """Registers the connection-bound profile. Each credential hook it offers would succeed, so a
    classified rejection that reached one shows up in ``asked``."""
    import providers
    from providers.base import ProviderProfile

    asked = []

    class _ConnectionBound(ProviderProfile):
        def refresh_runtime_credentials(self, *, reason):
            asked.append(("refresh", reason))
            return "offline-renewed", None

        def is_stale_credential_error(self, *, status_code, message):
            asked.append(("stale?", status_code))
            return True

    verdict = getattr(request, "param", _CLASSIFIED)

    def classify(error, *, status_code, message, **_):
        return dict(verdict) if status_code == 401 and REJECTION.lower() in message else None

    providers.list_providers()  # discovery first, so the registration is not shadowed
    providers.register_provider(_ConnectionBound(name=PROVIDER, api_mode="codex_responses", classify_api_error=classify))

    def _cleanup():
        providers._REGISTRY.pop(PROVIDER, None)
        providers._PROVIDER_LIST_CACHE = None

    request.addfinalizer(_cleanup)
    return asked


def _agent(server, fallback=None, *, pooled=True):
    from run_agent import AIAgent

    agent = AIAgent(
        base_url=server.base_url, api_key="offline-0", provider=PROVIDER, model=MODEL, api_mode="codex_responses",
        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
        fallback_model={"provider": "custom", "model": "fallback-model", "base_url": fallback.base_url,
                        "api_key": "offline-fallback"} if fallback else None,
    )
    pool = CredentialPool(PROVIDER, [
        PooledCredential(provider=PROVIDER, id=f"entry-{i}", label=f"entry-{i}", auth_type="api_key",
                         priority=i, source="manual", access_token=f"offline-{i}")
        for i in range(2)])
    if pooled:
        agent._credential_pool, agent._credential_pool_entry_id = pool, "entry-0"
    return agent, pool


def _transcript(base_url):
    """OLD has no stamp, PREV is stamped by exactly this endpoint+model (minted on an earlier connection),
    FOREIGN and OTHER-MODEL were minted elsewhere (never sent here), AMBIGUOUS is held twice."""
    here = {"_issuer_kind": f"other:{base_url}", "_issuer_model": MODEL}
    return [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer", "codex_reasoning_items": [
            _item("OLD", id="rs_old"), _item("PREV", id="rs_prev", **here),
            _item("FOREIGN", id="rs_foreign", _issuer_kind="other:https://elsewhere.example/v1", _issuer_model=MODEL),
            _item("OTHER-MODEL", id="rs_model", _issuer_kind=here["_issuer_kind"], _issuer_model="older-model"),
            _item("AMBIGUOUS", id="rs_amb_1", **here)]},
        {"role": "user", "content": "second question"},
        {"role": "assistant", "content": "second answer", "codex_reasoning_items": [_item("AMBIGUOUS", id="rs_amb_2", **here)]},
    ]


def _connection_bound(rejected, *, code="invalid_connection_item"):
    """401 for any request replaying a ``rejected`` blob; ``None`` rejects every request."""
    def respond(record):
        if rejected is None or rejected & set(_encs(record["body"].get("input"))):
            return HttpError(401, REJECTION, code=code, type="invalid_request_error")
        return Turn([Message("RECOVERED")])
    return respond


def _run(agent, transcript):
    with patch.object(agent, "_try_activate_fallback", wraps=agent._try_activate_fallback) as fallback:
        result = agent.run_conversation("third question", conversation_history=transcript)
    return result, fallback


@pytest.mark.parametrize(("route", "rejected"), [
    pytest.param(_CLASSIFIED, {"OLD", "PREV"}, id="repairable"),
    pytest.param({"reason": "invalid_encrypted_content"}, None, id="unrepairable-reason-only-verdict"),
    pytest.param({**_CLASSIFIED, "should_fallback": True, "should_rotate_credential": True}, None,
                 id="unrepairable-verdict-vetoes-nothing"),
], indirect=["route"])
def test_classified_replay_401_repairs_only_sent_items_and_never_touches_credentials(route, rejected):
    with FakeResponsesServer(_connection_bound(rejected)) as srv, FakeLLMServer() as fb:
        agent, pool = _agent(srv, fb)
        result, fallback = _run(agent, _transcript(srv.base_url))
        sent = [_encs(body["input"]) for body in srv.main_requests()]
        invalid, fallback_requests = srv.invalid_requests(), list(fb.requests)

    assert route == [] and agent.api_key == "offline-0"  # no 401 refresh, stale refresh or credential swap
    assert [e.last_status for e in pool.entries()] == [None, None]  # no rotation, no bench
    fallback.assert_not_called()
    assert fallback_requests == [] and invalid == []
    # The unverified item goes first; only the CHANGED request's rejection condemns PREV. AMBIGUOUS is not one
    # transcript item's, FOREIGN and OTHER-MODEL were never sent: all stay. Two repairs, then no identical resend.
    assert sent == [["OLD", "PREV", "AMBIGUOUS", "AMBIGUOUS"], ["PREV", "AMBIGUOUS", "AMBIGUOUS"],
                    ["AMBIGUOUS", "AMBIGUOUS"]]
    assert _kept(result["messages"]) == ["FOREIGN", "OTHER-MODEL", "AMBIGUOUS", "AMBIGUOUS"]
    assert agent._codex_reasoning_replay_enabled is True
    if rejected is None:
        assert result.get("failed") is True and result["failure_reason"] == "invalid_encrypted_content", result
        assert result["failure_retryable"] is False
    else:
        assert result["final_response"] == "RECOVERED", result


@pytest.mark.parametrize("layer", ["llm_request", "llm_execution", "llm_execution_in_place"])
@pytest.mark.parametrize("identical", [False, True], ids=["changed-input", "equal-input"])
def test_classified_replay_401_does_not_repair_middleware_input(route, monkeypatch, layer, identical):
    from hermes_cli import plugins

    history = [{"role": "user", "content": "earlier question"},
               {"role": "assistant", "content": "earlier answer", "codex_reasoning_items": [_item("OPAQUE")]}]
    fixed_input = None

    def rewrite(request, next_call=None):
        nonlocal fixed_input
        if fixed_input is None:
            fixed_input = deepcopy(request["input"]) if identical else [_item("OPAQUE", summary=[])]
        if next_call is None:
            return {"request": {**request, "input": deepcopy(fixed_input)}}
        if layer == "llm_execution_in_place":
            request["input"][:] = deepcopy(fixed_input)
            return next_call()
        return next_call({**request, "input": deepcopy(fixed_input)})

    manager = plugins.PluginManager()
    manager._middleware[layer.removesuffix("_in_place")] = [rewrite]
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    with FakeResponsesServer(_connection_bound({"OPAQUE"})) as srv:
        agent, pool = _agent(srv)
        result, fallback = _run(agent, history)
        sent = [body["input"] for body in srv.main_requests()]

    assert _kept(result["messages"]) == ["OPAQUE"]
    assert sent == [fixed_input]
    assert result.get("failed") is True and result["failure_reason"] == "invalid_encrypted_content"
    assert route == [] and [e.last_status for e in pool.entries()] == [None, None]
    fallback.assert_not_called()


@pytest.mark.parametrize(("override_at", "streaming"), [("input", True), ("extra_body", False), (None, True)])
def test_classified_replay_401_respects_relay_input_provenance(route, monkeypatch, override_at, streaming):
    pytest.importorskip("nemo_relay")
    from agent import relay_runtime

    fixed_input = [_item("OPAQUE", summary=[])]
    history = [{"role": "user", "content": "earlier question"},
               {"role": "assistant", "content": "earlier answer", "codex_reasoning_items": [_item("OPAQUE")]}]
    runtime = relay_runtime.get_runtime()
    assert runtime is not None
    relay = runtime.relay

    async def rewrite(name, request, _context, next_call):
        if override_at is not None and name == "openai.responses" and request.content.get("tools"):
            value = fixed_input if override_at == "input" else {"input": fixed_input}
            request = relay.LLMRequest(request.headers, {**request.content, override_at: value})
        return await next_call(request)

    consumer = "test.classified_replay"
    register = relay.intercepts.register_llm_stream_execution if streaming else relay.intercepts.register_llm_execution
    deregister = (relay.intercepts.deregister_llm_stream_execution if streaming
                  else relay.intercepts.deregister_llm_execution)
    runtime.retain_managed_execution(consumer)
    try:
        if override_at is not None:
            register(consumer, 1, rewrite)
        with FakeResponsesServer(_connection_bound({"OPAQUE"})) as srv:
            agent, _ = _agent(srv)
            monkeypatch.setattr(agent, "_disable_streaming", not streaming, raising=False)
            result, _ = _run(agent, history)
            sent = [body["input"] for body in srv.main_requests()]
    finally:
        if override_at is not None:
            deregister(consumer)
        runtime.release_managed_execution(consumer)
        relay_runtime._reset_for_tests()

    if override_at is None:
        assert result["final_response"] == "RECOVERED", result
        assert list(map(_encs, sent)) == [["OPAQUE"], []]
    else:
        assert _kept(result["messages"]) == ["OPAQUE"]
        assert sent == [fixed_input]
        assert result.get("failed") is True and result["failure_reason"] == "invalid_encrypted_content"


def test_classified_replay_repair_keeps_linked_message_id_off_the_retry(route):
    def assistant(text, item_id):
        return {"role": "assistant", "content": text, "codex_message_items": [{
            "type": "message", "role": "assistant", "id": item_id, "status": "completed",
            "content": [{"type": "output_text", "text": text}],
        }]}

    linked = assistant("second answer", "msg_linked")
    linked["codex_reasoning_items"] = [_item("OPAQUE", id="rs_linked")]
    history = [{"role": "user", "content": "first question"}, assistant("first answer", "msg_unlinked"),
               {"role": "user", "content": "second question"}, linked]
    with FakeResponsesServer(_connection_bound({"OPAQUE"})) as srv:
        agent, _ = _agent(srv)
        result, _ = _run(agent, history)
        sent = [body["input"] for body in srv.main_requests()]

    assert result["final_response"] == "RECOVERED", result
    assert list(map(_encs, sent)) == [["OPAQUE"], []]
    # This route preserves IDs in general; only the one bound to trimmed reasoning must stay off wire.
    assert [[item.get("id") for item in items if item.get("role") == "assistant"] for items in sent] == [
        ["msg_unlinked", None], ["msg_unlinked", None],
    ]
    assert result["messages"][3]["codex_reasoning_trimmed"] is True


def test_classified_replay_repair_budget_restarts_on_tool_followup(route):
    reject = _connection_bound({"OLD", "PREV", "FRESH"})

    def respond(record):
        items = record["body"]["input"]
        if _encs(items):
            return reject(record)
        if any(item.get("type") == "function_call_output" for item in items):
            return Turn([Message("RECOVERED")])
        return Turn([Reasoning("FRESH"), FunctionCall("todo", {"todos": []})])

    with FakeResponsesServer(respond) as srv:
        here = {"_issuer_kind": f"other:{srv.base_url}", "_issuer_model": MODEL}
        history = [{"role": "user", "content": "earlier question"}, {"role": "assistant", "content": "earlier answer",
                   "codex_reasoning_items": [_item("OLD"), _item("PREV", **here)]}]
        agent, _ = _agent(srv)
        result, _ = _run(agent, history)
        sent = [_encs(body["input"]) for body in srv.main_requests()]

    assert result["final_response"] == "RECOVERED", result
    assert sent == [["OLD", "PREV"], ["PREV"], [], ["FRESH"], []]


def test_classified_token_expired_401_uses_only_wire_repair(route):
    with FakeResponsesServer(_connection_bound(None, code="token_expired")) as srv:
        agent, pool = _agent(srv)
        result, fallback = _run(agent, _transcript(srv.base_url))
        sent = [_encs(body["input"]) for body in srv.main_requests()]

    assert sent == [["OLD", "PREV", "AMBIGUOUS", "AMBIGUOUS"], ["PREV", "AMBIGUOUS", "AMBIGUOUS"],
                    ["AMBIGUOUS", "AMBIGUOUS"]]
    assert _kept(result["messages"]) == ["FOREIGN", "OTHER-MODEL", "AMBIGUOUS", "AMBIGUOUS"]
    assert result.get("failed") is True and result["failure_reason"] == "invalid_encrypted_content", result
    assert route == [] and [e.last_status for e in pool.entries()] == [None, None]
    fallback.assert_not_called()


@pytest.mark.parametrize("pooled", [True, False])
def test_a_plain_401_on_the_same_route_keeps_credential_recovery(route, pooled):
    script = [HttpError(401, "Incorrect API key provided.", type="authentication_error"), Turn([Message("AUTHED")])]
    with FakeResponsesServer(script) as srv:
        agent, pool = _agent(srv, pooled=pooled)
        result, _ = _run(agent, _transcript(srv.base_url))
        records = [r for r in srv.requests if r["kind"] == "main"]

    assert result["final_response"] == "AUTHED", result
    assert [_encs(r["body"]["input"]) for r in records] == [["OLD", "PREV", "AMBIGUOUS", "AMBIGUOUS"]] * 2
    if pooled:
        assert route == [] and pool.entries()[0].last_status == STATUS_EXHAUSTED
        assert records[1]["headers"]["authorization"] == "Bearer offline-1"
    else:
        assert route == [("refresh", "unauthorized")]
        assert records[1]["headers"]["authorization"] == "Bearer offline-renewed"


# ── Attribution: the real SDK serializer over a mocked transport ──────────────────────────────────────

BASE_URL = "https://replay.example/v1"


def _wire_error(transport, request_history, *, replacement=None, override_at="extra_body", base_url=BASE_URL):
    """Builder, repeated preflight and SDK serialization (``extra_body`` merges after preflight)."""
    bodies = []

    def reject(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(401, json={"error": {"message": REJECTION}})

    overrides = {"input": replacement} if override_at == "input" else None
    kwargs = transport.build_kwargs(
        model=MODEL, messages=request_history, tools=[], base_url=base_url, request_overrides=overrides,
    )
    if replacement is not None and override_at == "extra_body":
        kwargs["extra_body"] = {"input": replacement}
    for _ in range(2):  # request assembly and final send both run preflight
        kwargs = transport.preflight_kwargs(kwargs, drop_replay_item_ids=True)
    with OpenAI(api_key="offline", base_url=base_url, max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(reject))) as client:
        with pytest.raises(AuthenticationError) as caught:
            client.responses.create(**kwargs)
    return caught.value, bodies[0]


def _double(transport, *, base_url=BASE_URL):
    from run_agent import AIAgent

    refreshed = []
    agent = SimpleNamespace(
        provider="replay-test", api_mode="codex_responses", model=MODEL, base_url=base_url, log_prefix="",
        _codex_reasoning_replay_enabled=True, _codex_reasoning_replay_rejected=False, _credential_pool=None,
        _get_transport=lambda: transport, _buffer_vprint=lambda *a, **k: None, _vprint=lambda *a, **k: None,
        _extract_api_error_context=lambda error: {},
        _recover_with_credential_pool=lambda **kw: (False, kw["has_retried_429"]),
        _try_refresh_provider_runtime_credentials=lambda **kw: refreshed.append(kw) or True,
    )
    agent._disable_codex_reasoning_replay = lambda messages=None, **kw: AIAgent._disable_codex_reasoning_replay(
        agent, messages, **kw)
    return agent, refreshed


def _recover(agent, error, retry, history, request_history):
    classified = ClassifiedError(FailoverReason.invalid_encrypted_content, status_code=401, retryable=False)
    return recover_after_classification(agent, error, classified, retry, status_code=getattr(error, "status_code", None),
                                        error_context={}, messages=history, api_messages=request_history)


def _sent_reasoning(body):
    return [i["encrypted_content"] for i in body["input"] if i.get("type") == "reasoning"]


@pytest.mark.parametrize("override_at", ["input", "extra_body"])
def test_input_override_with_matching_blob_cannot_be_repaired_from_history(override_at):
    transport = ResponsesApiTransport()
    agent, refreshed = _double(transport)
    retry = TurnRetryState()
    history = [{"role": "assistant", "content": "a", "codex_reasoning_items": [_item("OPAQUE")]},
               {"role": "user", "content": "go on"}]
    request_history = deepcopy(history)
    before = deepcopy(history)
    replacement = [_item("OPAQUE", summary=[])]

    overridden, body = _wire_error(transport, request_history, replacement=replacement, override_at=override_at)
    assert body["input"] == replacement
    assert _recover(agent, overridden, retry, history, request_history) == (False, False)
    assert history == request_history == before

    # The next request has no override; the same blob is now attributable to history.
    ordinary, body = _wire_error(transport, request_history)
    assert _sent_reasoning(body) == ["OPAQUE"]
    assert _recover(agent, ordinary, retry, history, request_history) == (True, False)
    assert _kept(history) == _kept(request_history) == []
    assert refreshed == []


def test_azure_newest_only_replay_stops_after_two_changed_retries_per_api_call_per_route():
    base_url = "https://placeholder.openai.azure.com/openai/v1"
    transport = ResponsesApiTransport()
    agent, refreshed = _double(transport, base_url=base_url)
    retry = TurnRetryState()
    history = [{"role": "assistant", "content": blob, "codex_reasoning_items": [_item(blob)]}
               for blob in ("OLDEST", "MIDDLE", "NEWEST")]
    history.append({"role": "user", "content": "go on"})
    request_history = deepcopy(history)

    for blob in ("NEWEST", "MIDDLE"):
        rejected, body = _wire_error(transport, request_history, base_url=base_url)
        assert _sent_reasoning(body) == [blob]
        assert _recover(agent, rejected, retry, history, request_history) == (True, False)

    rejected, body = _wire_error(transport, request_history, base_url=base_url)
    assert _sent_reasoning(body) == ["OLDEST"]
    assert _recover(agent, rejected, retry, history, request_history) == (False, False)
    assert _kept(history) == _kept(request_history) == ["OLDEST"]

    reset_route_verdicts(agent)
    rejected, body = _wire_error(transport, request_history, base_url=base_url)
    assert _sent_reasoning(body) == ["OLDEST"]
    assert _recover(agent, rejected, retry, history, request_history) == (True, False)
    assert refreshed == [] and agent._codex_reasoning_replay_enabled is True


@pytest.mark.parametrize("error_form", ["http-status", "status-in-body-sdk-error"])
def test_each_repair_needs_a_changed_request_and_keeps_unsent_history(error_form):
    transport = ResponsesApiTransport()
    here = {"_issuer_kind": f"other:{BASE_URL}", "_issuer_model": MODEL}
    history = [{"role": "user", "content": "q"},
               {"role": "assistant", "content": "a", "codex_reasoning_items": [
                   _item("UNVERIFIED", id="rs_u", summary=[{"type": "summary_text", "text": "display"}]),
                   _item("VERIFIED", **here), _item("FOREIGN", _issuer_kind="other:https://elsewhere.example/v1")]},
               {"role": "user", "content": "go on"}]
    request_history = deepcopy(history)
    request_history[1]["codex_reasoning_items"][0].update(summary=[], status="completed")
    history[1]["codex_reasoning_items"].append(_item("UNSENT-LEGACY"))  # in the transcript, not in this request
    agent, refreshed = _double(transport)
    retry = TurnRetryState()

    error, body = _wire_error(transport, request_history)
    if error_form == "status-in-body-sdk-error":
        error = APIError(REJECTION, request=error.request, body={"error": {"code": 401, "message": REJECTION}})
    # Transcript, request copy and wire each differ (summary, status, id, provenance): only the opaque identity
    # ties the sent item to the transcript's.
    assert body["input"][1] == {"type": "reasoning", "encrypted_content": "UNVERIFIED", "summary": []}
    assert _sent_reasoning(body) == ["UNVERIFIED", "VERIFIED"]

    assert _recover(agent, error, retry, history, request_history) == (True, False)
    assert _kept(history) == ["VERIFIED", "FOREIGN", "UNSENT-LEGACY"] and _kept(request_history) == ["VERIFIED", "FOREIGN"]
    # The same rejection again still names the dropped item: it says nothing about the request now sent.
    assert _recover(agent, error, retry, history, request_history) == (False, False)
    assert _kept(history) == ["VERIFIED", "FOREIGN", "UNSENT-LEGACY"]

    changed, body = _wire_error(transport, request_history)
    assert _sent_reasoning(body) == ["VERIFIED"]
    assert _recover(agent, changed, retry, history, request_history) == (True, False)
    assert _kept(history) == ["FOREIGN", "UNSENT-LEGACY"] and _kept(request_history) == ["FOREIGN"]

    exhausted, body = _wire_error(transport, request_history)
    assert _sent_reasoning(body) == []
    assert _recover(agent, exhausted, retry, history, request_history) == (False, False)
    assert _kept(history) == ["FOREIGN", "UNSENT-LEGACY"]
    assert refreshed == [] and agent._codex_reasoning_replay_enabled is True


@pytest.mark.parametrize("case", [
    "wire-duplicate", "request-duplicate", "source-duplicate", "source-omitted", "wire-omitted",
    "wire-only-override", "foreign-source", "unknown-type", "empty", "nonstring", "missing-body",
    "missing-request", "no-opaque",
])
def test_ambiguous_unsent_or_unattributable_replay_is_never_swept(case):
    transport = ResponsesApiTransport()
    history = [{"role": "user", "content": "q"},
               {"role": "assistant", "content": "a", "codex_reasoning_items": [_item("OPAQUE", id="rs_one")]},
               {"role": "user", "content": "go on"}]
    request_history = deepcopy(history)
    replacements = {
        "wire-duplicate": [_item("OPAQUE"), _item("OPAQUE", summary=[{"type": "summary_text", "text": "x"}])],
        "wire-omitted": [{"role": "user", "content": "override replaces input"}],
        "wire-only-override": [_item("OPAQUE"), _item("NOT-IN-REQUEST")],
    }
    {
        "request-duplicate": lambda: request_history[1]["codex_reasoning_items"].append(_item("OPAQUE", id="rs_two")),
        "source-duplicate": lambda: history[1]["codex_reasoning_items"].append(_item("OPAQUE", id="rs_two")),
        "source-omitted": lambda: history[1].pop("codex_reasoning_items"),
        "no-opaque": lambda: (history[1].pop("codex_reasoning_items"), request_history[1].pop("codex_reasoning_items")),
        "foreign-source": lambda: history[1]["codex_reasoning_items"][0].update(_issuer_kind="other:https://foreign.example/v1"),
        "unknown-type": lambda: history[1]["codex_reasoning_items"][0].update(type="unknown"),
        "empty": lambda: history[1]["codex_reasoning_items"][0].update(encrypted_content=""),
        "nonstring": lambda: history[1]["codex_reasoning_items"][0].update(encrypted_content=42),
    }.get(case, lambda: None)()
    before, request_before = deepcopy(history), deepcopy(request_history)
    error, body = _wire_error(transport, request_history, replacement=replacements.get(case))
    if case in replacements:
        assert body["input"] == replacements[case]
    error = {"missing-body": SimpleNamespace(status_code=401),
             "missing-request": SimpleNamespace(status_code=401, response=httpx.Response(401))}.get(case, error)
    agent, refreshed = _double(transport)

    assert _recover(agent, error, TurnRetryState(), history, request_history) == (False, False)
    assert history == before and request_history == request_before
    assert refreshed == [] and agent._codex_reasoning_replay_enabled is True
