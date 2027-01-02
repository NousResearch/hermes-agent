"""A prompt-cache keep-alive goes out on the credential a request sent now would carry.

The warmer arms on the agent's client of the moment and fires minutes to an hour later. Credentials
rotate in between (Anthropic OAuth tokens about every 8 h, a pool row renewed by another process, Nous
agent keys hourly), so replaying the armed client sends a revoked token: the keep-alive 401s and
warming stops for the session (#159767). Real agent credential code and the real Anthropic SDK; only
the wire (``httpx.Client.send``) and the OAuth refresh POST are stand-ins.
"""

import json
import os
import threading
import time
from pathlib import Path

import httpx
import pytest

from agent import anthropic_adapter, anthropic_credentials
from agent.credential_pool import PooledCredential, load_pool
from agent.prompt_cache_clock import context_witness
from agent.prompt_cache_lifecycle.warmer import PromptCacheWarmer, _Budget, _Run
from run_agent import AIAgent

ARMED = "sk-ant-oat01-armed-test-only"
RENEWED = "sk-ant-oat01-renewed-test-only"
ROTATED = "sk-ant-oat01-rotated-test-only"
_BASE = "https://api.anthropic.com"
_REQUEST = {"model": "claude-test", "max_tokens": 64, "system": [
    {"type": "text", "text": "STABLE PREFIX", "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
    "messages": [{"role": "user", "content": "hi"}]}


class _Sent(list):
    on_send = None


@pytest.fixture
def wire(monkeypatch):
    """Anthropic's answer to each bearer: ``accepted`` serves, anything else is a revoked OAuth token.
    A callable in ``sent.on_send`` runs while the request is on the wire (a turn acting meanwhile)."""
    sent, accepted = _Sent(), set()

    def send(client, request, **kwargs):
        sent.append(request)
        if sent.on_send is not None:
            hook, sent.on_send = sent.on_send, None
            hook()
        if request.headers.get("Authorization", "").removeprefix("Bearer ") not in accepted:
            return httpx.Response(401, request=request, json={"type": "error", "error": {
                "type": "authentication_error", "message": "OAuth access token has been revoked."}})
        return httpx.Response(200, request=request, json={
            "id": "msg_warm", "type": "message", "role": "assistant", "model": "claude-test",
            "content": [{"type": "text", "text": "."}], "stop_reason": "max_tokens", "stop_sequence": None,
            "usage": {"input_tokens": 3, "output_tokens": 1, "cache_read_input_tokens": 5000}})

    monkeypatch.setattr(httpx.Client, "send", send)
    return sent, accepted


def _agent(*, pool=None):
    agent = AIAgent.__new__(AIAgent)
    agent.provider, agent.model, agent.api_mode = "anthropic", "claude-test", "anthropic_messages"
    agent.base_url = agent._anthropic_base_url = _BASE
    agent.api_key = agent._anthropic_api_key = ARMED
    agent._credential_pool = pool
    agent._credential_pool_entry_id = "bound" if pool is not None else None
    agent._oauth_1m_beta_disabled = False
    agent._anthropic_client = anthropic_adapter.build_anthropic_client(ARMED, _BASE)
    return agent


def _armed(agent) -> tuple[PromptCacheWarmer, _Run]:
    """A warmer whose live run is admitted to send (the state ``_refresh`` calls ``_send`` in)."""
    warmer = PromptCacheWarmer(agent)
    warmer._run = _Run(
        api_kwargs=dict(_REQUEST), client=agent._anthropic_client, model=agent.model, cached_tokens=5000,
        uncached_tokens=3, ttl_s=3600.0, deadline_at=time.time() + 600, is_current=lambda: True,
        api_mode="anthropic_messages", witness=context_witness(agent), budget=_Budget(turn=1), idle_ok=True,
        refresh_deadline_at=time.time() + 600,
        billing={"session_id": None, "source": "cli", "provider": "anthropic", "base_url": _BASE,
                 "model": agent.model, "api_mode": "anthropic_messages", "api_key": ARMED, "reset_epoch": 0},
    )
    return warmer, warmer._run


@pytest.fixture
def bound_pool(tmp_path, monkeypatch):
    """One OAuth pool row the agent is bound to (the reporter's two-login pool, reduced to its bound row)."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = Path(os.environ["HERMES_HOME"])
    (home / "config.yaml").write_text("model:\n  provider: anthropic\n", encoding="utf-8")
    row = PooledCredential(
        provider="anthropic", id="bound", label="bound", auth_type="oauth", priority=0, source="manual:hermes_pkce",
        access_token=ARMED, refresh_token="fake-refresh", expires_at_ms=int((time.time() + 8 * 3600) * 1000),
        base_url=_BASE)
    (home / "auth.json").write_text(json.dumps({
        "credential_pool": {"anthropic": [row.to_dict()]}, "suppressed_sources": {"anthropic": ["claude_code"]},
    }), encoding="utf-8")
    monkeypatch.setattr(anthropic_credentials, "refresh_anthropic_oauth_pure",
                        lambda *a, **k: pytest.fail("a fresh row must not be renewed by POST"))
    return home, load_pool("anthropic")


def test_keepalive_after_a_pool_row_renewal_sends_the_renewed_token_and_the_same_bytes(wire, bound_pool):
    """The reporter's case: another process renewed the bound OAuth row while the chat idled, which
    revoked the armed token. The keep-alive must carry the renewed token, change nothing else on the
    wire, and leave the agent on the renewed credential."""
    sent, accepted = wire
    home, pool = bound_pool
    agent = _agent(pool=pool)
    warmer, run = _armed(agent)
    accepted.add(ARMED)
    warmer._send(run)  # the keep-alive while the armed token was live
    store = json.loads((home / "auth.json").read_text(encoding="utf-8-sig"))
    store["credential_pool"]["anthropic"][0].update(access_token=RENEWED, refresh_token="fake-refresh-next")
    (home / "auth.json").write_text(json.dumps(store), encoding="utf-8")
    accepted.clear()
    accepted.add(RENEWED)

    reply = warmer._send(run)

    assert reply.usage.cache_read_input_tokens == 5000
    before, after = sent
    assert after.headers["Authorization"] == f"Bearer {RENEWED}"
    assert after.content == before.content  # byte-identical body: the cache key is untouched
    assert ({k: v for k, v in after.headers.items() if k != "authorization"}
            == {k: v for k, v in before.headers.items() if k != "authorization"})
    assert agent._anthropic_api_key == run.billing["api_key"] == RENEWED and run.client is agent._anthropic_client


@pytest.mark.parametrize("renewed_works", [True, False])
def test_a_401_gets_the_loops_one_refresh_and_exactly_one_resend(wire, monkeypatch, renewed_works):
    """A token revoked before its local expiry: the pre-request step finds nothing newer, the 401 gets the
    turn loop's one forced refresh, and the keep-alive is resent once on the renewed token, never again."""
    sent, accepted = wire
    if renewed_works:
        accepted.add(RENEWED)
    monkeypatch.setattr(anthropic_credentials, "resolve_anthropic_token", lambda **_: ARMED)
    refreshed = []
    monkeypatch.setattr(anthropic_credentials, "refresh_anthropic_token_for_failed_key",
                        lambda failed: refreshed.append(failed) or RENEWED)
    agent = _agent()
    warmer, run = _armed(agent)

    if renewed_works:
        assert warmer._send(run).usage.cache_read_input_tokens == 5000
    else:
        with pytest.raises(Exception, match="revoked"):
            warmer._send(run)
    assert [r.headers["Authorization"] for r in sent] == [f"Bearer {ARMED}", f"Bearer {RENEWED}"]
    assert refreshed == [ARMED] and sent[0].content == sent[1].content
    assert agent._anthropic_api_key == RENEWED



@pytest.mark.parametrize("meanwhile", ["turn rotated the key", "turn cancelled the run"])
def test_a_late_401_never_renews_or_resends_past_the_turn(wire, monkeypatch, meanwhile):
    """The keep-alive's 401 lands after the turn moved on. Rotated: the 401 judged the old key, so the
    current one is not renewed again (a second forced refresh would spend its grant); the keep-alive
    resends once on it. Cancelled: the turn owns the credential and the next request, so nothing is
    renewed and nothing is resent."""
    sent, accepted = wire
    accepted.add(RENEWED)
    agent = _agent()
    monkeypatch.setattr(anthropic_credentials, "resolve_anthropic_token", lambda **_: agent._anthropic_api_key)
    monkeypatch.setattr(anthropic_credentials, "refresh_anthropic_token_for_failed_key",
                        lambda failed: pytest.fail(f"renewed {failed} after the turn moved on"))
    warmer, run = _armed(agent)

    def turn_acts():
        if meanwhile == "turn cancelled the run":
            warmer.cancel("turn started")
            return
        agent.api_key = agent._anthropic_api_key = RENEWED
        agent._anthropic_client = anthropic_adapter.build_anthropic_client(RENEWED, _BASE)
    sent.on_send = turn_acts

    if meanwhile == "turn rotated the key":
        assert warmer._send(run).usage.cache_read_input_tokens == 5000
        assert [r.headers["Authorization"] for r in sent] == [f"Bearer {ARMED}", f"Bearer {RENEWED}"]
    else:
        with pytest.raises(Exception, match="revoked"):
            warmer._send(run)
        assert len(sent) == 1


@pytest.mark.parametrize("post_works", [True, False])
def test_a_pool_row_revoked_before_expiry_is_renewed_and_never_rotated(wire, bound_pool, monkeypatch, post_works):
    """A bound pool row's token revoked hours before its local expiry: the keep-alive's 401 gets the turn
    loop's forced refresh of that row and one resend on its new token. When the refresh fails the agent
    stays on its row: a keep-alive never rotates to (or benches for) another account."""
    sent, accepted = wire
    home, _ = bound_pool
    store = json.loads((home / "auth.json").read_text(encoding="utf-8-sig"))
    other = PooledCredential(
        provider="anthropic", id="other", label="other", auth_type="oauth", priority=1, source="manual:hermes_pkce",
        access_token="sk-ant-oat01-other-test-only", refresh_token="fake-refresh-other",
        expires_at_ms=int((time.time() + 8 * 3600) * 1000), base_url=_BASE)
    store["credential_pool"]["anthropic"].append(other.to_dict())
    (home / "auth.json").write_text(json.dumps(store), encoding="utf-8")
    accepted.update({RENEWED, other.access_token})
    posts = []

    def post(refresh_token, **_):
        posts.append(refresh_token)
        if not post_works:
            raise RuntimeError("refresh rejected")
        return {"access_token": RENEWED, "refresh_token": "fake-refresh-next",
                "expires_at_ms": int((time.time() + 8 * 3600) * 1000)}
    monkeypatch.setattr(anthropic_credentials, "refresh_anthropic_oauth_pure", post)
    agent = _agent(pool=load_pool("anthropic"))
    warmer, run = _armed(agent)

    if post_works:
        assert warmer._send(run).usage.cache_read_input_tokens == 5000
        assert [r.headers["Authorization"] for r in sent] == [f"Bearer {ARMED}", f"Bearer {RENEWED}"]
        assert sent[0].content == sent[1].content and agent._anthropic_api_key == RENEWED
    else:
        with pytest.raises(Exception):
            warmer._send(run)
        assert len(sent) == 1 and agent._anthropic_api_key == ARMED
    assert posts == ["fake-refresh"] and agent._credential_pool_entry_id == "bound"


def test_a_rotation_during_the_send_keeps_the_borrowed_transport_until_it_returns(wire, monkeypatch):
    """The turn renews the credential while the keep-alive is on the wire and the reply still arrives (the
    first send serves it). Closing the client it replaced would close the transport the send is using
    (#180014): the old client stays open for the send and is closed as it returns."""
    sent, accepted = wire
    accepted.add(ARMED)
    monkeypatch.setattr(anthropic_credentials, "resolve_anthropic_token", lambda **_: ARMED)
    agent = _agent()
    warmer, run = _armed(agent)
    old_client = agent._anthropic_client
    during = []

    def rotate():
        agent._adopt_anthropic_token(RENEWED)
        during.append(old_client.is_closed())
    sent.on_send = rotate

    assert warmer._send(run).usage.cache_read_input_tokens == 5000
    assert len(sent) == 1 and during == [False] and agent._anthropic_client is not old_client
    assert old_client.is_closed()  # the send returned: the retired client is closed after it, never during
    assert not agent._client_retirees


def test_a_swap_before_any_anthropic_client_exists_installs_one_and_retires_nothing():
    """A pool row can be adopted before this agent built an Anthropic client: the swap installs the row's
    client and retires nothing, instead of dereferencing the absent one."""
    agent = _agent()
    agent._anthropic_client = None
    built = []

    def build(token, base_url):
        built.append((token, base_url))
        return anthropic_adapter.build_anthropic_client(token, base_url)
    agent._build_direct_anthropic_client = build
    row = PooledCredential(
        provider="anthropic", id="next", label="next", auth_type="oauth", priority=0, source="manual:hermes_pkce",
        access_token=RENEWED, refresh_token="fake-refresh-next",
        expires_at_ms=int((time.time() + 8 * 3600) * 1000), base_url=_BASE)

    assert agent._swap_credential(row) is True
    assert built == [(RENEWED, _BASE)] and agent._anthropic_api_key == RENEWED
    assert not agent._anthropic_client.is_closed() and not getattr(agent, "_client_retirees", {})


def test_a_rotation_during_the_401_resend_keeps_the_borrowed_transport_until_it_returns(wire, monkeypatch):
    """The 401 path borrows its own client: the first send 401s on the armed token, the loop renews to
    RENEWED, and the turn rotates again to ROTATED while the resend is on the wire. The resend keeps its
    transport until it returns, and each replaced client is closed after its own send."""
    sent, accepted = wire
    accepted.add(RENEWED)
    agent = _agent()
    warmer, run = _armed(agent)
    first, during, borrowed = agent._anthropic_client, [], []
    monkeypatch.setattr(anthropic_credentials, "resolve_anthropic_token", lambda **_: agent._anthropic_api_key)

    def rotate_on_resend():
        borrowed.append(agent._anthropic_client)  # the client this resend borrowed
        agent._adopt_anthropic_token(ROTATED)
        during.append(borrowed[0].is_closed())

    def refresh(failed):
        assert failed == ARMED
        sent.on_send = rotate_on_resend  # fires while the resend is on the wire
        return RENEWED
    monkeypatch.setattr(anthropic_credentials, "refresh_anthropic_token_for_failed_key", refresh)

    assert warmer._send(run).usage.cache_read_input_tokens == 5000
    assert [r.headers["Authorization"] for r in sent] == [f"Bearer {ARMED}", f"Bearer {RENEWED}"]
    assert during == [False] and borrowed[0] is not first
    assert first.is_closed() and borrowed[0].is_closed() and not agent._client_retirees


def test_teardown_shuts_the_sockets_of_a_still_borrowed_retiree_and_leaves_its_close_to_the_send():
    """A client retired under an in-flight keep-alive is never closed on the teardown thread: that FD release
    can land under the sending thread's live SSL BIO (#29507, #70773). Teardown shuts its sockets so the send
    unwinds, and the send's own release closes it."""
    from types import SimpleNamespace

    from agent.client_lifecycle import borrow_client, close_retired_clients, release_client, retire_client

    closed, shut = [], []
    client = SimpleNamespace(close=lambda: closed.append("old"))
    agent = AIAgent.__new__(AIAgent)
    borrow_client(agent, client)
    retire_client(agent, client, client.close)

    close_retired_clients(agent, shut.append)

    assert closed == [] and shut == [client] and agent._client_retirees
    release_client(agent, client)
    assert closed == ["old"] and not agent._client_retirees


def test_teardown_sweep_with_nothing_retired_never_waits_for_a_credential_renewal():
    """``AIAgent.close`` must not queue behind a renewal that holds the credential lock when no client was
    ever retired: the empty sweep returns at once."""
    from agent.client_lifecycle import close_retired_clients, credential_refresh_lock

    agent = AIAgent.__new__(AIAgent)
    held, release = threading.Event(), threading.Event()

    def renew():
        with credential_refresh_lock(agent):
            held.set()
            release.wait(10)
    renewing = threading.Thread(target=renew, daemon=True)
    renewing.start()
    try:
        assert held.wait(10)
        started = time.monotonic()
        close_retired_clients(agent)
        assert time.monotonic() - started < 2.0  # a locked sweep would wait out the renewal
    finally:
        release.set()
        renewing.join(10)


def test_a_401_during_a_slow_pool_swap_renews_the_row_that_issued_the_key(wire, bound_pool, monkeypatch):
    """A pool swap builds the incoming row's client before publishing it. A keep-alive that 401s on the old
    key while that build is still running is attributed to the row that issued the key: the incoming row id
    is published with its client, never ahead of it, so only the issuing row's refresh token is spent and
    the incoming row stays usable."""
    sent, accepted = wire
    home, _ = bound_pool
    incoming = PooledCredential(
        provider="anthropic", id="next", label="next", auth_type="oauth", priority=1, source="manual:hermes_pkce",
        access_token=RENEWED, refresh_token="refresh-of-the-incoming-row",
        expires_at_ms=int((time.time() + 3000) * 1000), base_url=_BASE)
    store = json.loads((home / "auth.json").read_text(encoding="utf-8"))
    store["credential_pool"]["anthropic"].append(incoming.to_dict())
    (home / "auth.json").write_text(json.dumps(store), encoding="utf-8")
    rotations = []

    def post(refresh_token, **_):
        rotations.append(refresh_token)
        return {"access_token": ROTATED, "refresh_token": "rotated-next",
                "expires_at_ms": int((time.time() + 8 * 3600) * 1000)}
    monkeypatch.setattr(anthropic_credentials, "refresh_anthropic_oauth_pure", post)
    agent = _agent(pool=load_pool("anthropic"))
    warmer, run = _armed(agent)
    accepted.add(ROTATED)
    monkeypatch.setattr(anthropic_credentials, "resolve_anthropic_token", lambda **_: agent._anthropic_api_key)
    next_row = next(entry for entry in agent._credential_pool.entries() if entry.id == "next")
    during, real_build = [], agent._build_direct_anthropic_client

    def build(token, base_url):
        if not during:  # the swap's own build: a keep-alive 401s on the old key while it runs
            during.append((agent._credential_pool_entry_id, agent.api_key))
            assert warmer._send(run).usage.cache_read_input_tokens == 5000
        return real_build(token, base_url)
    agent._build_direct_anthropic_client = build

    assert agent._swap_credential(next_row) is True
    assert during == [("bound", ARMED)] and len(sent) == 2
    assert rotations == ["fake-refresh"]  # the issuing row's grant, never the incoming row's
    assert agent._credential_pool_entry_id == "next" and agent._anthropic_api_key == RENEWED


def test_a_relayed_connect_failure_401_is_not_a_rejected_key(monkeypatch):
    """A proxy's 401 that relays its failed upstream connection never judged the key (the turn loop
    classifies it as a timeout): the keep-alive renews nothing and does not resend."""
    def send(client, request, **kwargs):
        sent.append(request)
        return httpx.Response(401, request=request, json={"error": {
            "message": "Authentication Error, All connection attempts failed", "type": "auth_error", "code": "401"}})
    sent = []
    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(anthropic_credentials, "resolve_anthropic_token", lambda **_: ARMED)
    monkeypatch.setattr(anthropic_credentials, "refresh_anthropic_token_for_failed_key", lambda failed: RENEWED)
    agent = _agent()
    warmer, run = _armed(agent)

    with pytest.raises(Exception, match="connection attempts failed"):
        warmer._send(run)
    assert len(sent) == 1 and agent._anthropic_api_key == ARMED
