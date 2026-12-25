"""Completion wake turns wait briefly after a final reply (#166435)."""

from types import SimpleNamespace

import pytest

from gateway.platforms import base_delivery_ledger
from gateway.run_notifications import GatewayNotificationsMixin

SESSION = "agent:main:local:dm:chat-1"


class _Runner:
    _CompletionClaim = GatewayNotificationsMixin._CompletionClaim
    _completion_delivery_ready = GatewayNotificationsMixin._completion_delivery_ready
    _completion_settle_pending = GatewayNotificationsMixin._completion_settle_pending
    _preflight_completion_delivery = GatewayNotificationsMixin._preflight_completion_delivery
    _completion_settle_settings = staticmethod(GatewayNotificationsMixin._completion_settle_settings)
    _completion_delivery_identity = staticmethod(GatewayNotificationsMixin._completion_delivery_identity)
    config = SimpleNamespace(multiplex_profiles=False)

    def __init__(self, now: float):
        self.now = now
        self._completion_clock = lambda: self.now
        self.adapters = {}
        self.adapter = SimpleNamespace(name="local")

    async def _classify_completion_target(self, *_args):
        return "deliver"

    def _build_process_event_source(self, _evt):
        return SimpleNamespace(platform=SimpleNamespace(value="local"), profile=None)

    def _resolve_injection_adapter(self, *_args):
        return self.adapter


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    config = {"display": {"completion_settle_seconds": 5, "completion_settle_cap_seconds": 120}}
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda: config)
    monkeypatch.setattr("gateway.wake.adapter_supports_push", lambda _adapter: True)
    monkeypatch.setattr(base_delivery_ledger, "_LAST_FINAL_REPLY_AT", {SESSION: 100.0})
    return config


def _delegation(delegation_id="delegation-1"):
    return {"type": "async_delegation", "session_key": SESSION, "delegation_id": delegation_id}


async def _preflight(runner, evt):
    return await GatewayNotificationsMixin._settled_completion_preflight(runner, evt, runner._CompletionClaim())


@pytest.mark.asyncio
async def test_completion_right_after_reply_is_deferred_before_any_claim(monkeypatch):
    monkeypatch.setattr("agent.subagents.background.claim_completion_delivery",
                        lambda *_a, **_k: pytest.fail("durable row claimed during the settle window"))
    claim = await _preflight(_Runner(now=100.1), _delegation())
    assert (claim.proceed, claim.early_result, claim.defer, claim.claim_id) == (False, False, True, "")


def test_completion_is_released_once_the_window_passed():
    runner = _Runner(now=104.9)
    assert runner._completion_settle_pending(_delegation()) is True
    runner.now = 105.0
    assert runner._completion_settle_pending(_delegation()) is False


def test_cap_releases_a_completion_even_if_replies_keep_coming(_env):
    _env["display"]["completion_settle_cap_seconds"] = 10
    runner = _Runner(now=100.1)
    assert runner._completion_settle_pending(_delegation()) is True  # first deferral starts the hold
    runner.now = 109.0
    base_delivery_ledger._LAST_FINAL_REPLY_AT[SESSION] = 108.9  # the user keeps chatting
    assert runner._completion_settle_pending(_delegation()) is True
    runner.now = 110.2
    base_delivery_ledger._LAST_FINAL_REPLY_AT[SESSION] = 110.1
    assert runner._completion_settle_pending(_delegation()) is False
    assert runner._completion_settle_pending(_delegation("delegation-2")) is True  # a new completion holds anew


def test_zero_window_keeps_immediate_delivery(_env):
    _env["display"]["completion_settle_seconds"] = 0
    assert _Runner(now=100.1)._completion_settle_pending(_delegation()) is False


def test_session_without_a_recent_reply_is_not_delayed():
    base_delivery_ledger._LAST_FINAL_REPLY_AT.clear()
    assert _Runner(now=100.1)._completion_settle_pending(_delegation()) is False
    other = {**_delegation(), "session_key": "agent:main:local:dm:other"}
    base_delivery_ledger._LAST_FINAL_REPLY_AT[SESSION] = 100.0
    assert _Runner(now=100.1)._completion_settle_pending(other) is False


@pytest.mark.asyncio
async def test_background_process_completion_uses_the_same_window():
    evt = {"type": "completion", "session_key": SESSION, "session_id": "proc-1", "started_at": 1}
    claim = await _preflight(_Runner(now=100.1), evt)
    assert (claim.proceed, claim.defer) == (False, True)


@pytest.mark.asyncio
async def test_successful_final_send_records_the_reply_time(monkeypatch):
    base_delivery_ledger._LAST_FINAL_REPLY_AT.clear()
    monkeypatch.setattr(base_delivery_ledger.time, "monotonic", lambda: 42.0)
    monkeypatch.setattr(base_delivery_ledger, "stop_reply_clock", lambda *_a: None)

    async def bracket(_adapter, _event, _key, _text, send, **_kw):
        return await send(delivery, None, {}), delivery

    async def send_ok(**_kw):
        return SimpleNamespace(success=True)

    async def send_failed(**_kw):
        return SimpleNamespace(success=False)

    monkeypatch.setattr(base_delivery_ledger, "ledger_bracket", bracket)
    event = SimpleNamespace(source=SimpleNamespace(chat_id="chat-1"))
    delivery = SimpleNamespace(name="local", _send_with_retry=send_failed)
    await base_delivery_ledger.send_ledgered_final(None, event, SESSION, "hi", {}, reply_to=None,
                                                   is_ephemeral_response=False)
    assert base_delivery_ledger.last_final_reply_at(SESSION) is None
    delivery._send_with_retry = send_ok
    await base_delivery_ledger.send_ledgered_final(None, event, SESSION, "hi", {}, reply_to=None,
                                                   is_ephemeral_response=False)
    assert base_delivery_ledger.last_final_reply_at(SESSION) == 42.0
