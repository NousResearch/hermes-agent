"""A prompt-cache keep-alive goes out on the credential a request sent now would carry.

The warmer arms on the agent's client of the moment and fires minutes to an hour later. Credentials
rotate in between (Anthropic OAuth tokens about every 8 h, a pool row renewed by another process, Nous
agent keys hourly), so replaying the armed client sends a revoked token: the keep-alive 401s and
warming stops for the session (#159767). Real agent credential code and the real Anthropic SDK; only
the wire (``httpx.Client.send``) and the OAuth refresh POST are stand-ins.
"""

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from agent import anthropic_adapter, anthropic_credentials
from agent.credential_pool import PooledCredential, load_pool
from agent.prompt_cache_clock import context_witness
from agent.prompt_cache_lifecycle.warmer import PromptCacheWarmer, _Budget, _Run
from run_agent import AIAgent

ARMED = "sk-ant-oat01-armed-test-only"
RENEWED = "sk-ant-oat01-renewed-test-only"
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


def _warm_decision():
    """A keep-alive that is cheaper than the miss it prevents, so admission is about the run, not the price."""
    return SimpleNamespace(action="warm", warm_cost=0.01, miss_cost=0.10, expected_savings=0.09)


def _refresh_priced(warmer, run, monkeypatch):
    """Run ``_refresh`` with a fixed warm decision and without folding the reply into the clock."""
    monkeypatch.setattr(warmer, "_evaluate", lambda _: _warm_decision())
    monkeypatch.setattr(warmer, "_record", lambda *_args: "test complete")
    warmer._refresh(run)


@pytest.mark.parametrize("stop", ["cancel", "expiry"])
def test_refresh_does_not_send_after_losing_admission_during_credential_refresh(wire, monkeypatch, stop):
    """Regression for #163794: renewal runs before the reservation, so a cancel or a missed refresh
    deadline during that renewal sends nothing, reserves nothing, and leaves no in-flight timestamp."""
    sent, accepted = wire
    accepted.add(ARMED)
    agent = _agent()
    warmer, run = _armed(agent)
    monkeypatch.setattr(warmer, "_evaluate", lambda _: _warm_decision())

    def refresh():
        if stop == "cancel":
            warmer.cancel("turn started")
        else:
            run.refresh_deadline_at = 0

    monkeypatch.setattr(agent, "_refresh_request_credentials", refresh)
    warmer._refresh(run)

    assert not sent
    assert run.budget.used == 0 and run.budget.spent_usd == 0
    assert run.tool_warms == 0 and warmer.last_sent_at is None


@pytest.mark.parametrize("stop", ["cancel", "expiry"])
def test_refresh_does_not_renew_after_losing_admission_while_waiting_for_the_credential_lock(
        wire, monkeypatch, stop):
    """A cancel or a missed deadline while waiting for the credential lock is visible before any
    renewal (#163794). The keep-alive is not renewed, sent, or reserved."""
    from agent import client_lifecycle

    sent, accepted = wire
    accepted.add(ARMED)
    agent = _agent()
    warmer, run = _armed(agent)
    monkeypatch.setattr(warmer, "_evaluate", lambda _: _warm_decision())

    @contextmanager
    def lock(_agent):
        if stop == "cancel":
            warmer.cancel("turn started")
        else:
            run.refresh_deadline_at = 0
        yield

    monkeypatch.setattr(client_lifecycle, "credential_refresh_lock", lock)
    monkeypatch.setattr(agent, "_refresh_request_credentials",
                        lambda: pytest.fail("renewed a stale keep-alive"))
    warmer._refresh(run)

    assert not sent
    assert run.budget.used == 0 and run.budget.spent_usd == 0
    assert warmer.last_sent_at is None


def test_refresh_does_not_renew_after_a_tool_wait_ends_on_an_idle_budget_that_cannot_pay(wire, monkeypatch):
    """The tool wait can end while the keep-alive waits for the credential lock. Admission then draws
    on the idle budget, before any renewal, and refuses when that budget cannot pay (#163794)."""
    from agent import client_lifecycle

    sent, _accepted = wire
    agent = _agent()
    warmer, run = _armed(agent)
    agent._executing_tools = True
    run.budget.spent_usd = 0.10
    monkeypatch.setattr(warmer, "_evaluate", lambda _: _warm_decision())

    @contextmanager
    def lock(_agent):
        agent._executing_tools = False
        yield

    monkeypatch.setattr(client_lifecycle, "credential_refresh_lock", lock)
    monkeypatch.setattr(agent, "_refresh_request_credentials",
                        lambda: pytest.fail("renewed a keep-alive with no idle budget"))
    warmer._refresh(run)

    assert not sent
    assert run.budget.ended and run.budget.used == 0 and run.budget.spent_usd == 0.10
    assert run.tool_warms == 0 and warmer.last_sent_at is None


def test_refresh_draws_the_idle_budget_when_the_tool_wait_ends_before_renewal(wire, monkeypatch):
    """The same wait, when the idle budget can still pay: renewal runs, and the reservation is the
    idle one taken immediately before dispatch, not the tool wait that already ended."""
    from agent import client_lifecycle

    sent, accepted = wire
    accepted.add(ARMED)
    agent = _agent()
    warmer, run = _armed(agent)
    agent._executing_tools = True
    renewed = []

    @contextmanager
    def lock(_agent):
        agent._executing_tools = False
        yield

    monkeypatch.setattr(client_lifecycle, "credential_refresh_lock", lock)
    monkeypatch.setattr(agent, "_refresh_request_credentials", lambda: renewed.append(True))
    _refresh_priced(warmer, run, monkeypatch)

    assert renewed == [True]
    assert [request.headers["Authorization"] for request in sent] == [f"Bearer {ARMED}"]
    assert run.budget.used == 1 and run.budget.spent_usd == _warm_decision().warm_cost
    assert run.tool_warms == 0 and run.tool_spent_usd == 0
    assert warmer.last_sent_at is None


@pytest.mark.parametrize("stop", ["cancel", "expiry", "unlock"])
def test_401_does_not_resend_after_losing_admission_during_renewal(wire, monkeypatch, stop):
    """A judged 401 renews under the credential lock, then rechecks admission before the resend.
    Cancel or expiry during that renewal, or a cancel as the lock is released, sends nothing more."""
    from agent import client_lifecycle, credential_auth_recovery

    sent, accepted = wire
    accepted.add(RENEWED)
    agent = _agent()
    warmer, run = _armed(agent)
    monkeypatch.setattr(agent, "_refresh_request_credentials", lambda: None)
    cancelled_on_unlock = []
    lock = client_lifecycle.credential_refresh_lock(agent)

    @contextmanager
    def credential_lock(_agent):
        with lock:
            yield
        if stop == "unlock" and agent._anthropic_api_key == RENEWED:
            warmer.cancel("turn started")
            cancelled_on_unlock.append(True)

    monkeypatch.setattr(client_lifecycle, "credential_refresh_lock", credential_lock)

    def renew(*_args):
        if stop == "cancel":
            warmer.cancel("turn started")
        elif stop == "expiry":
            run.refresh_deadline_at = 0
        else:
            assert agent._adopt_anthropic_token(RENEWED)
        return SimpleNamespace(refreshed=True)

    monkeypatch.setattr(credential_auth_recovery, "refresh_after_401", renew)
    _refresh_priced(warmer, run, monkeypatch)

    assert len(sent) == 1
    assert warmer.last_sent_at is None
    assert cancelled_on_unlock == ([True] if stop == "unlock" else [])


def test_401_does_not_renew_after_losing_admission_under_the_credential_lock(wire, monkeypatch):
    """Cancellation while waiting for the 401 renewal's credential lock is rechecked before any
    renewal, so a stale keep-alive neither refreshes the key nor resends."""
    from agent import client_lifecycle, credential_auth_recovery

    sent, _accepted = wire
    agent = _agent()
    warmer, run = _armed(agent)
    lock_entered = []
    monkeypatch.setattr(agent, "_refresh_request_credentials", lambda: None)

    @contextmanager
    def lock(_agent):
        if sent:
            lock_entered.append(True)
            warmer.cancel("turn started")
        yield

    monkeypatch.setattr(client_lifecycle, "credential_refresh_lock", lock)
    monkeypatch.setattr(credential_auth_recovery, "refresh_after_401",
                        lambda *_args: pytest.fail("renewed a cancelled keep-alive"))
    _refresh_priced(warmer, run, monkeypatch)

    assert len(sent) == 1
    assert lock_entered == [True]
    assert warmer.last_sent_at is None
    assert run.budget.used == 1  # the request that 401'd was reserved; nothing further was


@pytest.mark.parametrize("idle_exhausted,tool_finished,cancel_on_unlock", [
    (False, "renewal", False),
    (True, "renewal", False),
    (True, "401", False),
    (True, "unlock", False),
    (False, "renewal", True),
])
def test_401_retry_uses_the_current_budget_after_the_tool_wait_ends(
        wire, monkeypatch, idle_exhausted, tool_finished, cancel_on_unlock):
    """The resend is admitted against the budget in force after the credential lock, not the tool
    wait the first send drew on. An idle budget that cannot pay, or a cancel as the lock is
    released, does not resend; a tool wait that ends before the 401 is even classified does not renew."""
    from agent import client_lifecycle, credential_auth_recovery

    sent, accepted = wire
    accepted.add(RENEWED)
    agent = _agent()
    warmer, run = _armed(agent)
    agent._executing_tools = True
    decision = _warm_decision()
    run.budget.spent_usd = decision.miss_cost if idle_exhausted else 0
    renewals = []
    if tool_finished == "401":
        sent.on_send = lambda: setattr(agent, "_executing_tools", False)

    lock = client_lifecycle.credential_refresh_lock(agent)

    @contextmanager
    def credential_lock(_agent):
        with lock:
            yield
        if renewals:
            if tool_finished == "unlock":
                agent._executing_tools = False
            if cancel_on_unlock:
                warmer.cancel("turn started")

    monkeypatch.setattr(client_lifecycle, "credential_refresh_lock", credential_lock)
    monkeypatch.setattr(agent, "_refresh_request_credentials", lambda: None)

    def renew(*_args):
        renewals.append(True)
        if tool_finished == "renewal":
            agent._executing_tools = False
        assert agent._adopt_anthropic_token(RENEWED)
        return SimpleNamespace(refreshed=True)

    monkeypatch.setattr(credential_auth_recovery, "refresh_after_401", renew)
    monkeypatch.setattr(warmer, "_evaluate", lambda _: decision)
    monkeypatch.setattr(warmer, "_record", lambda *_args: "test complete")
    warmer._refresh(run)

    assert renewals == ([] if tool_finished == "401" else [True])
    bearers = [request.headers["Authorization"] for request in sent]
    if cancel_on_unlock:
        assert bearers == [f"Bearer {ARMED}"]
        assert run.budget.used == 0 and run.budget.spent_usd == 0
        assert run.tool_warms == 1 and run.tool_spent_usd == decision.warm_cost
    elif idle_exhausted:
        assert bearers == [f"Bearer {ARMED}"]
        assert run.budget.ended and run.budget.used == 0
        assert run.budget.spent_usd == decision.miss_cost
        assert run.tool_warms == 1 and run.tool_spent_usd == decision.warm_cost
    else:
        assert bearers == [f"Bearer {ARMED}", f"Bearer {RENEWED}"]
        assert run.budget.used == 1 and run.budget.spent_usd == decision.warm_cost
        assert run.tool_warms == 0 and run.tool_spent_usd == 0
