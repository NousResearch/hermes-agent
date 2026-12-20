"""#154360 part A: an agent's key and its ``CredentialRoute`` travel together.

The route a resolution hands out rides ``runtime["credential_route"]`` into the agent, the
``_primary_runtime`` snapshot, a pool rotation and a voice turn's swap and restore. A rejected
request renews only the row whose route the request actually carried: the error records that
route, renewal changes only its generation, and nothing else is renewed or benched; a 401 that keeps
failing benches that row once its auth episode's cap is reached. Sessions that renew one row at once
all retry with the route installed first. Real agent, real auth store in the test HERMES_HOME, real
OpenAI SDK serializer behind a mock transport, and the turn's own recovery chain; fake secrets only.
New SDK names are imported inside fixtures and tests, so a missing one fails per test.
"""

from __future__ import annotations

import dataclasses
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from openai import APIStatusError, OpenAI

from agent import auxiliary_client
from agent.agent_runtime_helpers import recover_with_credential_pool, restore_primary_runtime
from agent.credential_pool import read_credential_pool, write_credential_pool
from agent.error_classifier import FailoverReason
from agent.turn_api_call import perform_api_call
from agent.turn_retry_state import TurnRetryState
from hermes_cli import runtime_provider as rp
from providers.base import ProviderProfile
from run_agent import AIAgent
from tests.agent.test_pool_route_runtime import (
    BEARER, GRANT, OPERATOR, OTHER, PROVIDER, SOURCE, TARGET, _home, _row, _saved, _use)

OPENROUTER_URL = "https://openrouter.ai/api/v1"
RENEWED = "fake-renewed-bearer"
MESSAGES = [{"role": "user", "content": "hi"}]


@pytest.fixture(autouse=True)
def _isolated_caches():
    auxiliary_client._client_cache.clear()
    try:
        from agent.credential_pool import runtime
    except ImportError:
        runtime = None
    before = set(runtime._HELD) if runtime is not None else set()
    yield
    auxiliary_client._client_cache.clear()
    if runtime is not None:
        with runtime._LOCK:
            for key in set(runtime._HELD) - before:
                runtime._HELD.pop(key, None)


@pytest.fixture
def pair(monkeypatch):
    """A provider whose hook returns typed pairs, renews the selected row and recognizes a stale
    credential error. It has no ambient login unless a test adds one (``_with_ambient_login``)."""
    from providers.base import PoolRuntimeCredential

    class PairProfile(ProviderProfile):
        def prepare_pool_entry(self, entry, api_key):
            self.prepared.append((entry.id, api_key))
            return self.by_row.get(entry.id, self.pair)

        def refresh_pool_runtime_credentials(self, entry, *, reason):
            self.renewed.append((entry.id, entry.access_token, reason))
            return self.renewal

        def is_stale_credential_error(self, *, status_code, message):
            return "stale credential" in message

    profile = PairProfile(name=PROVIDER, base_url=SOURCE, credential_pool_base_urls=(SOURCE, TARGET))
    profile.prepared, profile.renewed, profile.by_row, profile.ambient = [], [], {}, []
    profile.pair = PoolRuntimeCredential(BEARER, TARGET)
    profile.renewal = PoolRuntimeCredential(RENEWED)
    _use(monkeypatch, profile)
    return profile


def _with_ambient_login(monkeypatch, profile):
    """Give the provider an ambient login (``refresh_runtime_credentials``) the test asserts never runs."""
    def refresh_runtime_credentials(self, *, reason):
        self.ambient.append(reason)
        return ("fake-ambient-key", None)

    monkeypatch.setattr(type(profile), "refresh_runtime_credentials", refresh_runtime_credentials)


def _agent(forward=True, **kwargs):
    """The agent every surface builds from a resolution, through the runtime's own keys (``forward``:
    with the runtime's credential route, as the gateway passes it)."""
    runtime = rp.resolve_runtime_provider(requested=PROVIDER, target_model="fixture-model")
    if forward:
        kwargs["credential_route"] = runtime["credential_route"]
    with patch("model_tools.get_tool_definitions", return_value=[]), \
            patch("model_tools.check_toolset_requirements", return_value={}), \
            patch("agent.process_bootstrap.OpenAI"), \
            patch("agent.context_compressor.get_model_context_length", return_value=200_000):
        return AIAgent(model="fixture-model", provider=runtime["provider"], base_url=runtime["base_url"],
                       api_key=runtime["api_key"], api_mode=runtime.get("api_mode"),
                       credential_pool=runtime["credential_pool"], quiet_mode=True, skip_context_files=True, skip_memory=True, **kwargs)


def _together(agent):
    """The key and endpoint the agent sends are its route's."""
    route = agent._credential_route
    assert (agent.api_key, agent.base_url) == (route.key, route.base_url)
    assert (agent._client_kwargs["api_key"], agent._client_kwargs["base_url"]) == (route.key, route.base_url)
    assert agent._credential_pool_entry_id == route.credential_id
    return route


def _no_stale_route(agent):
    """Off the pool (a fallback, an unpooled voice endpoint) no pool route outlives its key."""
    route = agent._credential_route
    assert route is None or (route.key, route.base_url) == (agent.api_key, agent.base_url)


def _dispatch(agent, monkeypatch, *, status_code=401, wire_key=None, message="fake rejected request"):
    """One request through the turn's real path (perform_api_call, the middleware continuation, the
    OpenAI SDK's serializer); the transport answers ``status_code``. Returns the error and what went out."""
    sent = []

    def answer(request):
        sent.append((request.url.host, request.headers.get("Authorization")))
        return httpx.Response(status_code, json={"error": {"message": message}})

    with OpenAI(api_key=agent.api_key, base_url=agent.base_url, max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(answer))) as client:
        monkeypatch.setattr(agent, "_interruptible_api_call", lambda kwargs: client.chat.completions.create(**kwargs))
        monkeypatch.setattr(agent, "_disable_streaming", True, raising=False)
        monkeypatch.setattr(agent, "_has_pending_redirect", lambda: False, raising=False)
        headers = {"Authorization": f"Bearer {wire_key}"} if wire_key else {}
        kwargs = dict(model=agent.model, messages=MESSAGES, extra_headers=headers)
        with pytest.raises(APIStatusError) as failure:
            perform_api_call(agent, api_kwargs=kwargs, _original_api_kwargs=kwargs, _llm_middleware_trace=[],
                             _moa_prepared_request=None, _retry=TurnRetryState(), thinking_spinner=None,
                             retry_count=0, api_call_count=0, api_request_id="fixture-request",
                             effective_task_id="fixture-task", turn_id="fixture-turn", interrupted=False)
    return failure.value, sent


def _turn_recovery(agent, error, status_code=401):
    """The rejected request as the turn's own recovery chain takes it (recover_after_classification):
    ``(retry_now, recovered_with_pool)``."""
    from agent.error_classifier import classify_api_error
    from agent.turn_recovery import recover_after_classification

    return recover_after_classification(agent, error, classify_api_error(error, provider=PROVIDER), TurnRetryState(),
                                        status_code=status_code, error_context=None, messages=[], api_messages=[])


def _dispatched(error):
    from agent.credential_pool.dispatch import dispatched_route

    return dispatched_route(error)


def _statuses():
    return {row["id"]: row.get("last_error_code") for row in read_credential_pool(PROVIDER)}


# --- transport: the route rides the runtime into the agent -----------------------------------


def test_forwarding_keeps_the_runtime_route_with_its_key(tmp_path, monkeypatch, pair):
    from gateway.platforms.api_server import _apply_runtime_agent_overrides, _resolve_request_runtime_agent_kwargs
    from gateway.run import _runtime_agent_kwargs

    _home(tmp_path, monkeypatch)
    _saved(_row())
    runtime = rp.resolve_runtime_provider(requested=PROVIDER, target_model="fixture-model")
    route = runtime["credential_route"]
    assert _runtime_agent_kwargs(runtime)["credential_route"] is route
    selected = _resolve_request_runtime_agent_kwargs(PROVIDER, target_model="fixture-model")  # an API request's provider
    assert _apply_runtime_agent_overrides({}, selected)["credential_route"] == route
    agent = _agent()
    assert agent._credential_route == route
    _together(agent)
    assert agent._primary_runtime["credential_route"] == route  # the snapshot carries it with the key


def test_an_agent_built_without_the_forwarded_route_reads_it_from_its_pool(tmp_path, monkeypatch, pair):
    """Surfaces that build agents without forwarding the route (cron, curator, ACP, ...) bind a pool."""
    _home(tmp_path, monkeypatch)
    _saved(_row())
    runtime = rp.resolve_runtime_provider(requested=PROVIDER, target_model="fixture-model")
    agent = _agent(forward=False)
    assert agent._credential_route == runtime["credential_route"]
    assert _together(agent).provenance == "pool_derived"


# --- key and route travel together: rotation and snapshot restore ----------------------------


def test_a_rotation_installs_the_next_rows_key_and_route_together(tmp_path, monkeypatch, pair):
    from providers.base import PoolRuntimeCredential

    _home(tmp_path, monkeypatch)
    _saved(_row(), _row("two", access_token="fake-second-grant", priority=1))
    pair.by_row["two"] = PoolRuntimeCredential("fake-second-bearer", SOURCE)
    agent = _agent()
    first = _together(agent)
    second = next(row for row in agent._credential_pool.entries() if row.id == "two")
    assert agent._swap_credential(second) is True
    route = _together(agent)
    assert (route.credential_id, route.key, route.base_url) == ("two", "fake-second-bearer", SOURCE)
    assert route.generation != first.generation


def test_a_refused_swap_keeps_the_current_key_and_never_installs_the_stored_grant(tmp_path, monkeypatch, pair):
    _home(tmp_path, monkeypatch)
    _saved(_row(), _row("two", access_token="fake-second-grant", priority=1))
    pair.by_row["two"] = None
    agent = _agent()
    second = next(row for row in agent._credential_pool.entries() if row.id == "two")
    assert agent._swap_credential(second) is False
    assert agent.api_key == BEARER and _together(agent).credential_id == "one"


def test_a_rate_limit_rotation_benches_the_dispatched_row_and_moves_key_and_route(tmp_path, monkeypatch, pair):
    from providers.base import PoolRuntimeCredential

    _home(tmp_path, monkeypatch)
    _saved(_row(), _row("two", access_token="fake-second-grant", priority=1))
    pair.by_row["two"] = PoolRuntimeCredential("fake-second-bearer", TARGET)
    agent = _agent()
    error, _sent = _dispatch(agent, monkeypatch, status_code=429)
    assert _dispatched(error) == agent._credential_route
    assert recover_with_credential_pool(agent, status_code=429, has_retried_429=True, dispatch=_dispatched(error),
                                        classified_reason=FailoverReason.rate_limit) == (True, False)
    assert _together(agent).credential_id == "two"
    assert _statuses() == {"one": 429, "two": None}


def test_restoring_the_primary_installs_the_rows_current_route_with_its_key(tmp_path, monkeypatch, pair):
    _home(tmp_path, monkeypatch)
    _saved(_row())
    agent = _agent(fallback_model={"provider": "openrouter", "model": "fixture/fallback"})
    first = _together(agent)
    client = MagicMock(base_url=OPENROUTER_URL, api_key="fake-fallback-key")
    with patch("agent.auxiliary_client.resolve_provider_client", return_value=(client, "fixture/fallback")):
        assert agent._try_activate_fallback() is True
    assert agent.api_key == "fake-fallback-key"
    _no_stale_route(agent)
    # Another session in this process renews the row while this one is on its fallback.
    peer = _agent()
    error, _sent = _dispatch(peer, monkeypatch)
    assert _turn_recovery(peer, error)[0]
    renewed = _together(peer)
    with patch("agent.process_bootstrap.OpenAI"):
        assert restore_primary_runtime(agent) is True
    route = _together(agent)
    assert (agent.provider, route) == (PROVIDER, renewed)
    assert (route.key, route.generation != first.generation) == (RENEWED, True)


# --- renewal changes only the generation, and only for the dispatched row ---------------------


@pytest.mark.parametrize("same_bearer", [False, True], ids=["new-bearer", "same-bearer"])
def test_a_401_renews_the_dispatched_row_changing_only_its_generation(tmp_path, monkeypatch, pair, same_bearer):
    from providers.base import PoolRuntimeCredential

    home = _home(tmp_path, monkeypatch)
    _saved(_row())
    _with_ambient_login(monkeypatch, pair)
    if same_bearer:
        pair.renewal = PoolRuntimeCredential(BEARER)
    agent = _agent()
    before = _together(agent)
    error, sent = _dispatch(agent, monkeypatch)
    assert sent == [("api.business.example", f"Bearer {BEARER}")]
    assert _dispatched(error) == before
    assert _turn_recovery(agent, error) == (True, True)
    after = _together(agent)
    assert pair.renewed == [("one", GRANT, "unauthorized")]
    assert after.key == (BEARER if same_bearer else RENEWED)
    assert after.generation != before.generation
    assert dataclasses.replace(after, key=before.key, generation=before.generation) == before
    assert (_statuses(), pair.ambient) == ({"one": None}, [])
    text = (home / "auth.json").read_text(encoding="utf-8")
    assert BEARER not in text and RENEWED not in text


def test_a_401_renews_the_row_the_request_carried_not_the_pool_cursor(tmp_path, monkeypatch, pair):
    _home(tmp_path, monkeypatch)
    pool = _saved(_row(), _row("two", access_token="fake-second-grant", priority=1))
    agent = _agent()
    assert pool.commit("two") is not None  # the shared cursor moves to another row
    error, _sent = _dispatch(agent, monkeypatch)
    assert _turn_recovery(agent, error)[0]
    assert pair.renewed == [("one", GRANT, "unauthorized")]
    assert _together(agent).credential_id == "one"


def test_a_401_the_route_did_not_send_renews_and_benches_nothing(tmp_path, monkeypatch, pair):
    _home(tmp_path, monkeypatch)
    _saved(_row())
    _with_ambient_login(monkeypatch, pair)
    agent = _agent()
    before = _together(agent)
    error, sent = _dispatch(agent, monkeypatch, wire_key="fake-request-hook-key")  # a request hook replaced the bearer
    assert sent == [("api.business.example", "Bearer fake-request-hook-key")]
    assert _dispatched(error) is None
    assert _turn_recovery(agent, error) == (False, False)
    assert (pair.renewed, pair.ambient, _statuses(), agent._credential_route) == ([], [], {"one": None}, before)


def test_a_stale_dispatch_installs_the_current_route_without_renewing_or_benching(tmp_path, monkeypatch, pair):
    _home(tmp_path, monkeypatch)
    _saved(_row())
    agent = _agent()
    error, _sent = _dispatch(agent, monkeypatch)
    assert _turn_recovery(agent, error)[0]
    current = _together(agent)
    assert _turn_recovery(agent, error)[0]  # the same rejected request again: its route is no longer current
    assert pair.renewed == [("one", GRANT, "unauthorized")]
    assert (_statuses(), _together(agent)) == ({"one": None}, current)


def test_a_declined_renewal_benches_only_the_dispatched_row_though_a_sibling_shares_its_bearer(tmp_path, monkeypatch, pair):
    _home(tmp_path, monkeypatch)
    _saved(_row(), _row("two", access_token="fake-second-grant", priority=1))  # both exchange to BEARER
    pair.renewal = None
    agent = _agent()
    error, _sent = _dispatch(agent, monkeypatch)
    assert _turn_recovery(agent, error)[0]
    assert pair.renewed == [("one", GRANT, "unauthorized")]
    assert _statuses() == {"one": 401, "two": None}
    assert _together(agent).credential_id == "two"


@pytest.mark.parametrize("named", [OTHER, OPERATOR, TARGET + "/extra"],
                         ids=["undeclared-endpoint", "relay", "declared-origin-extra-path"])
def test_a_renewal_naming_an_endpoint_outside_its_origins_is_never_installed(tmp_path, monkeypatch, pair, named):
    """The renewed key would go to an endpoint the provider never declared: it is dropped like a decline,
    and the dispatched row is benched."""
    from providers.base import PoolRuntimeCredential

    _home(tmp_path, monkeypatch)
    _saved(_row())
    pair.renewal = PoolRuntimeCredential(RENEWED, named)
    agent = _agent()
    error, _sent = _dispatch(agent, monkeypatch)
    assert _turn_recovery(agent, error) == (False, False)
    assert (pair.renewed, _statuses()) == ([("one", GRANT, "unauthorized")], {"one": 401})
    assert RENEWED not in (agent.api_key, agent._client_kwargs["api_key"]) and named not in str(agent.base_url)


def test_a_renewal_receives_a_copy_and_may_move_to_another_declared_origin(tmp_path, monkeypatch, pair):
    """The renewal hook receives a copy of the row (mutations never reach the live row or store) and may
    move the route to another endpoint the provider declared."""
    from providers.base import PoolRuntimeCredential

    _home(tmp_path, monkeypatch)
    _saved(_row())
    pair.renewal = PoolRuntimeCredential(RENEWED, SOURCE)
    orig_renew = type(pair).refresh_pool_runtime_credentials

    def mutating_renew(self, entry, *, reason):
        entry.access_token = RENEWED
        return orig_renew(self, entry, reason=reason)

    monkeypatch.setattr(type(pair), "refresh_pool_runtime_credentials", mutating_renew)
    agent = _agent()
    assert agent.base_url == TARGET
    error, _sent = _dispatch(agent, monkeypatch)
    assert _turn_recovery(agent, error)[0]
    assert (_together(agent).key, _together(agent).base_url) == (RENEWED, SOURCE)
    assert agent._credential_pool.entries()[0].access_token == GRANT
    assert read_credential_pool(PROVIDER)[0]["access_token"] == GRANT


def test_a_401_after_the_row_is_signed_in_again_prepares_its_new_grant(tmp_path, monkeypatch, pair):
    """Another process signs the row in again while this session still sends the old grant's derived key:
    its 401 prepares the row from the new grant and retries, and benches nothing."""
    from providers.base import PoolRuntimeCredential

    _home(tmp_path, monkeypatch)
    _saved(_row())
    agent = _agent()
    old = _together(agent)
    write_credential_pool(PROVIDER, [_row(access_token="fake-new-grant").to_dict()])
    agent._credential_pool.set_extra("one", note="this session's pool reads the new grant")
    pair.pair = PoolRuntimeCredential("fake-new-grant-bearer", TARGET)
    error, _sent = _dispatch(agent, monkeypatch)
    assert _dispatched(error) == old
    assert _turn_recovery(agent, error)[0]
    assert (pair.renewed, pair.prepared[-1], _statuses()) == ([], ("one", "fake-new-grant"), {"one": None})
    assert _together(agent).key == "fake-new-grant-bearer"


def test_sessions_renewing_one_row_at_once_both_retry_with_the_route_installed_first(tmp_path, monkeypatch, pair):
    """Two sessions sent the same derived key and got 401s. The second renews the row while the first
    one's renewal runs (the hook performs that recovery once): the first then takes the route the
    second installed instead of benching the row it just renewed."""
    _home(tmp_path, monkeypatch)
    _saved(_row())
    first, second = _agent(), _agent()
    error_first, _sent = _dispatch(first, monkeypatch)
    error_second, _sent = _dispatch(second, monkeypatch)
    renew = type(pair).refresh_pool_runtime_credentials

    def renew_while_the_other_session_recovers(self, entry, *, reason):
        monkeypatch.setattr(type(pair), "refresh_pool_runtime_credentials", renew)
        assert _turn_recovery(second, error_second)[0]
        return renew(self, entry, reason=reason)

    monkeypatch.setattr(type(pair), "refresh_pool_runtime_credentials", renew_while_the_other_session_recovers)
    assert _turn_recovery(first, error_first)[0]
    assert (len(pair.renewed), _statuses()) == (2, {"one": None})
    assert _together(first) == _together(second)


def test_an_agent_keeps_its_route_after_another_session_renews_its_row(tmp_path, monkeypatch, pair):
    """The agent re-binds its pool (agent init, fallback activation, a /model switch and an env refresh
    all re-sync) after another session renewed the row: it still sends its key with its own route, so its
    next 401 installs the row's current route and never runs the provider's ambient login."""
    from agent.credential_pool.dispatch import sync_credential_pool_entry_id

    _home(tmp_path, monkeypatch)
    _saved(_row())
    _with_ambient_login(monkeypatch, pair)
    agent, peer = _agent(), _agent()
    mine = _together(agent)
    error, _sent = _dispatch(peer, monkeypatch)
    assert _turn_recovery(peer, error)[0]
    renewed = _together(peer)
    sync_credential_pool_entry_id(agent)
    assert (agent._credential_route, agent.api_key) == (mine, BEARER)
    _together(agent)
    error, _sent = _dispatch(agent, monkeypatch)
    assert _turn_recovery(agent, error)[0]
    assert (_together(agent), pair.renewed, pair.ambient) == (renewed, [("one", GRANT, "unauthorized")], [])


# --- a 401 that keeps failing ends in the row's bench, as an OAuth row's does --------------------


_SERVED = {"id": "fixture", "object": "chat.completion", "created": 0, "model": "fixture-model",
           "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
ANSWER = {**_SERVED, "choices": [{"index": 0, "finish_reason": "stop",
                                  "message": {"role": "assistant", "content": "fixture answer"}}]}
TOOL_CALL = {**_SERVED, "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
    "role": "assistant", "content": None,
    "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "fixture_tool", "arguments": "{}"}}]}}]}


def _turn(agent, monkeypatch, answers):
    """One real turn (run_conversation and its own recovery) whose upstream gives ``answers`` in order, a
    status code or a served body, then ANSWER. Returns the turn's result and the key each request carried."""
    sent = []

    def api_call(kwargs):
        sent.append(agent.api_key)
        answer = answers[len(sent) - 1] if len(sent) <= len(answers) else ANSWER
        if isinstance(answer, tuple):
            status, body = answer[0], {"error": {"message": answer[1]}}
        elif isinstance(answer, int):
            status, body = answer, {"error": {"message": "fake rejected request"}}
        else:
            status, body = 200, answer
        transport = httpx.MockTransport(lambda _request: httpx.Response(status, json=body))
        with OpenAI(api_key=agent.api_key, base_url=agent.base_url, max_retries=0,
                    http_client=httpx.Client(transport=transport)) as client:
            return client.chat.completions.create(**kwargs)

    for name, value in (("_interruptible_api_call", api_call), ("_disable_streaming", True),
                        ("_persist_session", lambda *_a, **_k: None), ("_save_trajectory", lambda *_a, **_k: None),
                        ("_cleanup_task_resources", lambda *_a, **_k: None)):
        monkeypatch.setattr(agent, name, value, raising=False)
    return agent.run_conversation("hi"), sent


def test_an_upstream_that_keeps_answering_401_benches_the_row_after_the_episode_cap(tmp_path, monkeypatch, pair):
    """Every renewed key is rejected too (the account lost access). The turn renews the dispatched row
    as often as an OAuth row may refresh in one auth episode, then benches it and ends: a bounded number
    of requests, never a renewal loop. The upstream would answer after eight rejections."""
    from agent.credential_auth_recovery import _MAX_AUTH_REFRESH_ATTEMPTS as CAP

    _home(tmp_path, monkeypatch)
    _saved(_row())
    result, sent = _turn(_agent(), monkeypatch, [401] * 8)
    assert (len(sent), len(pair.renewed), _statuses()) == (CAP + 1, CAP, {"one": 401})
    assert result.get("completed") is not True


def test_a_served_response_ends_the_auth_episode_so_a_later_401_renews_again(tmp_path, monkeypatch, pair):
    """401s up to the episode's cap, each renewed, then a served response (a tool call): the episode ends,
    as for an OAuth row, so the next 401 renews again instead of benching, and the turn completes."""
    from agent.credential_auth_recovery import _MAX_AUTH_REFRESH_ATTEMPTS as CAP

    _home(tmp_path, monkeypatch)
    _saved(_row())
    result, sent = _turn(_agent(), monkeypatch, [401] * CAP + [TOOL_CALL, 401])
    assert (len(sent), len(pair.renewed), _statuses()) == (CAP + 3, CAP + 1, {"one": None})
    assert result.get("completed") is True


def test_the_episode_cap_rotates_to_a_second_row_with_its_own_recovery_budget(tmp_path, monkeypatch, pair):
    """Once row one hits the 401 episode cap it benches and rotates to row two, whose episode budget is
    counted independently."""
    from agent.credential_auth_recovery import _MAX_AUTH_REFRESH_ATTEMPTS as CAP
    from providers.base import PoolRuntimeCredential

    _home(tmp_path, monkeypatch)
    _saved(_row("one"), _row("two", access_token="fake-second-grant", priority=1))
    pair.by_row["two"] = PoolRuntimeCredential("fake-second-bearer", TARGET)
    result, _sent = _turn(_agent(), monkeypatch, [401] * (CAP + 1) + [401])
    assert result.get("completed") is True
    assert _statuses() == {"one": 401, "two": None}
    assert [row_id for row_id, _grant, _reason in pair.renewed] == ["one"] * CAP + ["two"]


def test_alternating_401s_across_rows_keep_independent_episode_counts(tmp_path, monkeypatch, pair):
    """A 401 recovery on row two never resets row one's per-row episode counter."""
    from agent.credential_auth_recovery import _MAX_AUTH_REFRESH_ATTEMPTS as CAP
    from providers.base import PoolRuntimeCredential

    _home(tmp_path, monkeypatch)
    _saved(_row("one"), _row("two", access_token="fake-second-grant", priority=1))
    pair.by_row["two"] = PoolRuntimeCredential("fake-second-bearer", TARGET)
    monkeypatch.setattr(type(pair), "refresh_pool_runtime_credentials",
                        lambda self, entry, *, reason: (
                            self.renewed.append((entry.id, entry.access_token, reason))
                            or PoolRuntimeCredential(f"fake-renewed-{entry.id}-{len(self.renewed)}")))
    agent = _agent()
    rows = {row.id: row for row in agent._credential_pool.entries()}
    error, _sent = _dispatch(agent, monkeypatch)
    assert _turn_recovery(agent, error) == (True, True)
    assert agent._swap_credential(rows["two"]) is True
    error, _sent = _dispatch(agent, monkeypatch)
    assert _turn_recovery(agent, error) == (True, True)
    assert agent._swap_credential(rows["one"]) is True
    for _ in range(CAP - 1):
        error, _sent = _dispatch(agent, monkeypatch)
        assert _turn_recovery(agent, error) == (True, True)
    error, _sent = _dispatch(agent, monkeypatch)
    assert _turn_recovery(agent, error) == (True, True)
    assert _statuses() == {"one": 401, "two": None}
    assert _together(agent).credential_id == "two"


def test_signing_in_again_at_the_episode_cap_prepares_the_new_grant_before_benching(tmp_path, monkeypatch, pair):
    """After the old grant spends its 401 episode budget, a new login on disk resets that row's episode
    so the new grant is prepared instead of benched; if the new grant also keeps 401ing, it still caps
    and benches."""
    from agent.credential_auth_recovery import _MAX_AUTH_REFRESH_ATTEMPTS as CAP
    from providers.base import PoolRuntimeCredential

    _home(tmp_path, monkeypatch)
    _saved(_row())
    agent = _agent()
    for _ in range(CAP):
        error, _sent = _dispatch(agent, monkeypatch)
        assert _turn_recovery(agent, error) == (True, True)
    write_credential_pool(PROVIDER, [_row(access_token="fake-new-grant").to_dict()])
    pair.pair = PoolRuntimeCredential("fake-new-grant-bearer", TARGET)
    pair.renewal = PoolRuntimeCredential("fake-new-grant-renewed", TARGET)
    error, _sent = _dispatch(agent, monkeypatch)
    assert _turn_recovery(agent, error) == (True, True)
    assert (_statuses(), pair.prepared[-1], _together(agent).key) == (
        {"one": None}, ("one", "fake-new-grant"), "fake-new-grant-bearer")
    for _ in range(CAP - 1):
        error, _sent = _dispatch(agent, monkeypatch)
        assert _turn_recovery(agent, error) == (True, True)
    error, _sent = _dispatch(agent, monkeypatch)
    assert _turn_recovery(agent, error) == (False, False)
    assert _statuses() == {"one": 401}


def test_an_entitlement_403_on_a_derived_route_neither_renews_nor_benches(tmp_path, monkeypatch, pair):
    """An organization-entitlement 403 is not a transient auth failure: skip renewal and leave the row
    unbenched, matching plain rows."""
    _home(tmp_path, monkeypatch)
    _saved(_row())
    msg = "OAuth authentication is currently not allowed for this organization"
    result, sent = _turn(_agent(), monkeypatch, [(403, msg)] * 4)
    assert (len(sent), pair.renewed, _statuses()) == (1, [], {"one": None})
    assert result.get("completed") is not True


@pytest.mark.parametrize("ambient", [False, True], ids=["no-ambient-login", "ambient-login"])
@pytest.mark.parametrize("renews", [False, True], ids=["declined", "renewed"])
def test_a_stale_credential_error_repairs_only_the_dispatched_row(tmp_path, monkeypatch, pair, renews, ambient):
    """The stale-error self-heal (turn_api_error, reason="stale") asks the derived key's own provider and
    renews the row the request carried, whether or not the provider has an ambient login; a failed repair
    neither benches the row nor switches to that ambient login."""
    from agent.error_classifier import classify_api_error
    from agent.turn_api_error import settle_unrecovered_error
    from providers.base import PoolRuntimeCredential

    _home(tmp_path, monkeypatch)
    _saved(_row())
    if ambient:
        _with_ambient_login(monkeypatch, pair)
    pair.renewal = PoolRuntimeCredential(RENEWED) if renews else None
    agent = _agent()
    before = _together(agent)
    error, sent = _dispatch(agent, monkeypatch, status_code=400, message="stale credential")
    assert sent == [("api.business.example", f"Bearer {BEARER}")]
    verdict = settle_unrecovered_error(
        agent, api_error=error, classified=classify_api_error(error, provider=PROVIDER), _retry=TurnRetryState(),
        status_code=400, error_msg=str(error), is_context_length_error=False, is_rate_limited=False,
        _is_zai_coding_overload=False, _provider=PROVIDER, _base=agent.base_url, _model=agent.model, messages=[],
        api_messages=[], api_kwargs={}, active_system_prompt="", conversation_history=None, approx_tokens=10,
        retry_count=0, max_retries=3, compression_attempts=0, api_call_count=1)
    assert (pair.renewed, pair.ambient, _statuses()) == ([("one", GRANT, "stale")], [], {"one": None})
    assert (verdict.action == "continue") is renews
    after = _together(agent)
    assert (after.key, after.credential_id) == ((RENEWED if renews else BEARER), "one")
    assert renews or after == before


def test_a_string_hooks_401_keeps_the_existing_rotation(tmp_path, monkeypatch):
    """A guard, passing on the base commit too: a string hook's key carries no derived route, so its 401
    takes the pool's existing recovery and rotates to the next row."""
    class StringHook(ProviderProfile):  # the historical (released Copilot) shape: exchange and update the row
        def prepare_pool_entry(self, entry, api_key):
            if api_key.startswith("fake-exchanged-"):
                return api_key
            entry.access_token = "fake-exchanged-" + api_key
            return entry.access_token

    _home(tmp_path, monkeypatch)
    _use(monkeypatch, StringHook(name=PROVIDER, base_url=SOURCE))
    _saved(_row(), _row("two", access_token="fake-second-grant", priority=1))
    agent = _agent(forward=False)
    assert agent.api_key == "fake-exchanged-" + GRANT
    error, _sent = _dispatch(agent, monkeypatch)
    assert _turn_recovery(agent, error)[0]
    assert (agent.api_key, _statuses()) == ("fake-exchanged-fake-second-grant", {"one": 401, "two": None})


def test_sync_credential_pool_entry_id_leaves_unhooked_pools_untouched(tmp_path, monkeypatch):
    """A guard, passing on the base commit too: syncing an unhooked provider's agent never reads auth.json
    or mutates its pool entries, whether no derived routes are held or another hooked provider holds one."""
    from agent.agent_runtime_helpers import sync_credential_pool_entry_id
    from agent.credential_pool import PooledCredential, load_pool
    from hermes_cli import auth as auth_mod

    class StringHook(ProviderProfile):
        def prepare_pool_entry(self, entry, api_key):
            entry.access_token = "fake-exchanged-" + api_key
            return entry.access_token

    _home(tmp_path, monkeypatch)
    write_credential_pool("openrouter", [
        PooledCredential(provider="openrouter", id="r1", label="r1", priority=0, source="manual",
                         auth_type="api_key", access_token="fake-k1").to_dict(),
    ])
    pool = load_pool("openrouter")
    pool.select()
    write_credential_pool("openrouter", [
        PooledCredential(provider="openrouter", id="r1", label="r1", priority=0, source="manual",
                         auth_type="api_key", access_token="fake-k2").to_dict(),
    ])

    for populate_other in (False, True):
        if populate_other:
            _use(monkeypatch, StringHook(name=PROVIDER, base_url=SOURCE))
            _saved(_row())
            rt = rp.resolve_runtime_provider(requested=PROVIDER, target_model="fixture-model")
            assert rt["api_key"] == "fake-exchanged-" + GRANT
        reads = []
        orig_read = auth_mod.read_credential_pool
        monkeypatch.setattr(auth_mod, "read_credential_pool",
                            lambda provider_id=None, _o=orig_read, _r=reads: _r.append(provider_id) or _o(provider_id))
        agent = SimpleNamespace(_credential_pool=pool, _credential_pool_entry_id=None,
                                _credential_route=None, api_key="fake-k1")
        sync_credential_pool_entry_id(agent)
        monkeypatch.setattr(auth_mod, "read_credential_pool", orig_read)
        assert reads == []
        assert pool.entries()[0].access_token == "fake-k1"
        assert agent._credential_pool_entry_id == "r1"


# --- failures around a request never lose the error or leak its text ---------------------------


def test_tagging_a_failed_request_never_replaces_its_error():
    """An httpx error raised before a request was attached (its ``.request`` raises RuntimeError) reaches the
    caller as itself, untagged."""
    from agent.credential_pool.dispatch import dispatched_route, tag_dispatched_route
    from hermes_cli.route_identity import CredentialRoute

    route = CredentialRoute(PROVIDER, PROVIDER, base_url=TARGET, key=BEARER, provenance="pool_derived",
                            origins=frozenset({SOURCE, TARGET}), credential_id="one", generation="g1")
    original = httpx.ReadTimeout("fake read timeout")
    with pytest.raises(httpx.ReadTimeout) as caught:
        with tag_dispatched_route(SimpleNamespace(_credential_route=route)):
            raise original
    assert caught.value is original and dispatched_route(original) is None


def test_dispatch_tagging_requires_matching_origin_path_method_and_single_auth_header():
    """A failed request is attributed to the route only for POST requests to the route's exact origin and
    path carrying its key in either Authorization or x-api-key (never both)."""
    from agent.credential_pool.dispatch import dispatched_route, tag_dispatched_route
    from hermes_cli.route_identity import CredentialRoute

    route = CredentialRoute(PROVIDER, PROVIDER, base_url=TARGET + "/v1", key=BEARER, provenance="pool_derived",
                            origins=frozenset({SOURCE, TARGET}), credential_id="one", generation="g1")

    def tag(method, url, headers):
        request = httpx.Request(method, url, headers=headers)
        error = httpx.HTTPStatusError("401", request=request, response=httpx.Response(401, request=request))
        with pytest.raises(httpx.HTTPStatusError), tag_dispatched_route(SimpleNamespace(_credential_route=route)):
            raise error
        return dispatched_route(error)

    assert tag("POST", TARGET + "/v1/chat/completions", {"Authorization": f"Bearer {BEARER}"}) == route
    assert tag("POST", TARGET + "/v1/messages", {"x-api-key": BEARER}) == route
    assert tag("POST", OTHER + "/v1/chat/completions", {"Authorization": f"Bearer {BEARER}"}) is None
    assert tag("POST", TARGET + "/v2/chat/completions", {"Authorization": f"Bearer {BEARER}"}) is None
    assert tag("GET", TARGET + "/v1/models", {"Authorization": f"Bearer {BEARER}"}) is None
    assert tag("POST", TARGET + "/v1/messages", {"Authorization": f"Bearer {BEARER}", "x-api-key": BEARER}) is None


def test_failures_inside_pool_routes_are_logged_by_type_never_by_text(tmp_path, monkeypatch, pair, caplog):
    """A plugin's failing renewal hook, a core error under the producer and a failed pool reload each leave
    a debug line naming the exception type; the exception text, which may carry a secret, is never logged."""
    from agent.credential_pool import dispatch, runtime

    secret = "fake-secret-in-error-text"

    def raising(error):
        def fail(*_args, **_kwargs):
            raise error
        return fail

    _home(tmp_path, monkeypatch)
    pool = _saved(_row())
    route = rp.choose_pool_key(pool, PROVIDER).route
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(type(pair), "refresh_pool_runtime_credentials", raising(KeyError(secret)))
    assert runtime.renew_route(pool, route, reason="unauthorized") is None
    monkeypatch.setattr(rp, "choose_pool_key", raising(TypeError(secret)))
    with pytest.raises(runtime.PoolRouteRefused):
        runtime.pool_send(PROVIDER, pool)
    dispatch.reload_scoped_pool(SimpleNamespace(_credential_pool=None, _credential_route=route), raising(OSError(secret)))
    logged = " ".join(record.getMessage() for record in caplog.records if record.name.startswith("agent.credential_pool"))
    assert [name for name in ("KeyError", "TypeError", "OSError") if name not in logged] == []
    assert secret not in caplog.text


# --- a voice turn swaps the route and the pool binding together -------------------------------


VOICE_ROUTES = {
    "same-pooled-provider": {"provider": "main", "model": "voice-model"},
    "unpooled-endpoint": {"provider": "custom", "base_url": "https://voice.example/v1", "model": "voice-model",
                          "api_key": "fake-voice-key"},
}


@pytest.mark.parametrize("voice", list(VOICE_ROUTES))
def test_a_voice_turn_restores_the_main_route_with_its_pool_binding(tmp_path, monkeypatch, pair, voice):
    _home(tmp_path, monkeypatch, auxiliary={"voice_chat": VOICE_ROUTES[voice]},
          custom_providers=[{"name": "voice", "base_url": "https://voice.example/v1",
                             "models": {"voice-model": {"context_length": 128000}}}])
    from agent.voice_turn_route import begin_voice_turn_route, end_voice_turn_route

    _saved(_row())
    agent = _agent()
    main_pool, main_route = agent._credential_pool, _together(agent)
    agent._voice_turn_pending = True
    begin_voice_turn_route(agent, MESSAGES, "system")
    assert agent._turn_route_task == "voice_chat"
    if voice == "unpooled-endpoint":
        assert (agent.api_key, agent._credential_pool) == ("fake-voice-key", None)
    else:  # the voice bind takes the main row's derived key with its route (PoolChoice -> the producer)
        assert _together(agent) == main_route
    _no_stale_route(agent)  # the main route never stays paired with the voice turn's key
    end_voice_turn_route(agent)
    assert agent._credential_pool is main_pool
    assert _together(agent) == main_route
    # The restored binding serves the main route's next request: sent, attributed and renewed on its row.
    error, sent = _dispatch(agent, monkeypatch)
    assert sent == [("api.business.example", f"Bearer {BEARER}")]
    assert _turn_recovery(agent, error)[0]
    assert pair.renewed == [("one", GRANT, "unauthorized")]
    assert (agent._credential_pool, _together(agent).key) == (main_pool, RENEWED)
