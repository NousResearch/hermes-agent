"""Cluster gates on cron's standalone fallback, follow-up to the #125363 merge (#126156):

1. ANY retryable live-lane rejection — not just the reconnect-only ``send_path_degraded``
   string — keeps the payload for redelivery when standalone definitively fails. The adapter's
   ``SendResult.retryable`` verdict rides ``DeliverySendError.send_retryable`` because the
   string alone is ambiguous: Telegram's "Not connected" is retryable while the bot client
   rebuilds and permanent when the fatal is not.
2. A standalone TIMEOUT is never queued: the dispatch shield keeps a timed-out send
   un-cancelled ("the send may still be in flight"), so a post-reconnect replay would
   duplicate it. Possible loss is surfaced loudly instead of certain duplication.
"""

import asyncio
import threading
import time

import pytest

import cron.scheduler_delivery as sd
from gateway import delivery_ledger as dl
from gateway.config import GatewayConfig, Platform
from gateway.delivery import DeliveryRouter, DeliverySendError, DeliveryTarget
from gateway.platforms.base import SendResult
from persistence_assembly import profile_scope


@pytest.fixture(autouse=True)
def _fresh_ledger(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setattr(dl, "_scope", lambda: profile_scope(home=home))
    monkeypatch.setattr(dl, "ledger_enabled", lambda config=None: True)
    monkeypatch.setattr(sd, "_maybe_mirror_cron_delivery", lambda *a, **k: None)


@pytest.fixture
def gateway_loop():
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)


def _target(loop, *, token="tok"):
    class Transport:
        adapter = type("Adapter", (), {"_owner_profile": "primary"})()
        is_relay = False

        async def send(self, platform, chat_id, content, metadata=None):
            return SendResult(success=False, error="Not connected", retryable=True)

    fields = {name: None for name in sd._TargetDelivery.__dataclass_fields__}
    fields.update(job={"id": "job-1"}, platform=Platform.TELEGRAM, platform_name="telegram",
                  chat_id="-100", thread_id="42", transport=Transport(), config=GatewayConfig(),
                  loop=loop, target_adapters={}, mirror_text="", origin={},
                  pconfig=type("PConfig", (), {"token": token})())
    return sd._TargetDelivery(**fields)


def _run_lanes(t, loop, monkeypatch, *, standalone_outcome, in_flight=False):
    """Live lane (transport rejects "Not connected", retryable) then the standalone lane."""
    standalone_calls = []
    monkeypatch.setattr(
        sd, "_standalone_send",
        lambda t, content, media: (standalone_calls.append(content),
                                   setattr(t, "standalone_in_flight", in_flight))[0] or standalone_outcome)
    target_errors, delivery_errors = [], []
    delivered, fallback_media = sd._deliver_via_live_adapter(
        t, "the report", [], target_errors=target_errors, delivery_errors=delivery_errors,
        unverified_targets=[])
    # Text-only job: a rejected live send retries that text and no attachments.
    assert delivered is False
    assert fallback_media == []
    sd._deliver_standalone(t, "the report", fallback_media, target_errors, delivery_errors)
    return standalone_calls, delivery_errors


# --- gate 1: any adapter-flagged retryable rejection queues, by verdict not by string --------

def test_retryable_not_connected_rejection_is_queued_for_redelivery(monkeypatch, gateway_loop):
    t = _target(gateway_loop)
    standalone_calls, errors = _run_lanes(
        t, gateway_loop, monkeypatch, standalone_outcome=(None, "You must pass the token from BotFather"))
    assert standalone_calls == ["the report"]  # token-holding worker attempts standalone first
    assert t.live_error == "Not connected" and t.live_retryable is True
    assert any("queued text for telegram:-100:42" in e for e in errors)
    # Not reconnect-only: the row waits one backoff tier rather than hammering the adapter.
    assert dl.sweep_failed_for_runtime("telegram", profile="primary") == []
    claimed = dl.sweep_failed_for_runtime("telegram", now=time.time() + 120, profile="primary")
    assert [(row["chat_id"], row["content"]) for row in claimed] == [("-100", "the report")]


def test_non_retryable_same_wording_queues_nothing(monkeypatch, gateway_loop):
    """The SAME "Not connected" string with retryable=False (permanent fatal) must not queue —
    the verdict is the adapter's flag, never the text."""
    t = _target(gateway_loop)

    class FatalTransport:
        adapter = type("Adapter", (), {"_owner_profile": "primary"})()
        is_relay = False

        async def send(self, platform, chat_id, content, metadata=None):
            return SendResult(success=False, error="Not connected", retryable=False)

    t.transport = FatalTransport()
    standalone_calls, errors = _run_lanes(
        t, gateway_loop, monkeypatch, standalone_outcome=(None, "definitive failure"))
    assert standalone_calls == ["the report"]
    assert not any("queued" in e for e in errors)
    assert dl.sweep_failed_for_runtime("telegram", profile="primary") == []


def test_delivery_send_error_carries_the_retryable_verdict(gateway_loop):
    """The router's raise transports SendResult.retryable; a bare RuntimeError would lose it."""
    class Transport:
        adapter = None
        is_relay = False

        async def send(self, platform, chat_id, content, metadata=None):
            return SendResult(success=False, error="Not connected", retryable=True)

    router = DeliveryRouter(GatewayConfig(), {})
    target = DeliveryTarget(platform=Platform.TELEGRAM, chat_id="-100", is_explicit=True)
    coro = router._deliver_to_platform(target, "hi", {}, transport=Transport())
    with pytest.raises(DeliverySendError) as excinfo:
        asyncio.run_coroutine_threadsafe(coro, gateway_loop).result(timeout=10)
    assert excinfo.value.send_retryable is True
    assert isinstance(excinfo.value, RuntimeError)  # existing `except RuntimeError` stays valid


# --- gate 2: a standalone timeout is not queued (the send may be in flight) -------------------

def test_standalone_timeout_is_not_queued(monkeypatch, gateway_loop):
    t = _target(gateway_loop)
    standalone_calls, errors = _run_lanes(
        t, gateway_loop, monkeypatch,
        standalone_outcome=(None, "standalone send timed out after 45s (the send may still be in flight)"),
        in_flight=True)
    assert standalone_calls == ["the report"]
    assert not any("queued" in e for e in errors)
    assert dl.sweep_failed_for_runtime("telegram", profile="primary") == []


def test_standalone_send_marks_timeouts_in_flight(monkeypatch):
    """_standalone_send's own timeout arm flags the target in flight (not a definitive failure)."""
    import gateway.outbound.send as smt

    async def _hang(platform, pconfig, chat_id, message, **kwargs):
        await asyncio.Event().wait()  # never set: only the send timeout's cancel ends it

    monkeypatch.setattr(smt, "_send_to_platform", _hang)
    monkeypatch.setattr(sd, "_get_standalone_send_timeout", lambda: 0.05)
    t = _target(None)
    result, err = sd._standalone_send(t, "the report", [])
    assert result is None and "may still be in flight" in err and t.standalone_in_flight is True


@pytest.mark.parametrize("raised, queued", [("timed_out", False), ("connect", True)])
def test_telegram_sender_lost_answer_is_not_queued(monkeypatch, gateway_loop, raised, queued):
    """Telegram's own standalone sender can time out after the write and return an error dict well
    inside cron's outer timeout. That answer was lost, not refused, so the report may already be in
    the chat: it must not be queued for a replay. A connect failure (the request never left) still is."""
    pytest.importorskip("telegram")
    from telegram.error import NetworkError, TimedOut

    import sys

    from gateway.outbound.senders import _plugin_standalone_sender
    sender, _err = _plugin_standalone_sender("telegram")  # the module the registry really calls
    tg_standalone = sys.modules[sender.__module__]
    import httpx

    def _connect_error():  # PTB's shape: NetworkError chained to the httpx connect failure
        err = NetworkError("httpx.ConnectError: All connection attempts failed")
        err.__cause__ = httpx.ConnectError("All connection attempts failed")
        return err
    errors = {"timed_out": lambda: TimedOut("Timed out"), "connect": _connect_error}

    class _Bot:
        async def send_message(self, **kwargs):
            raise errors[raised]()

    monkeypatch.setattr(tg_standalone, "_telegram_bot", lambda token, extra=None: _Bot())
    monkeypatch.setattr(tg_standalone, "_telegram_retry_delay", lambda exc, attempt: None)
    t = _target(gateway_loop)
    t.pconfig.extra = {}
    target_errors, delivery_errors = [], []
    delivered, fallback_media = sd._deliver_via_live_adapter(
        t, "the report", [], target_errors=target_errors, delivery_errors=delivery_errors,
        unverified_targets=[])
    # Text-only job: a rejected live send retries that text and no attachments.
    assert delivered is False
    assert fallback_media == []
    sd._deliver_standalone(t, "the report", fallback_media, target_errors, delivery_errors)
    rows = dl.sweep_failed_for_runtime("telegram", now=time.time() + 600, profile="primary")
    assert bool(rows) is queued, (raised, delivery_errors)


def test_standalone_send_definitive_failure_is_not_in_flight(monkeypatch):
    async def _refused(platform, pconfig, chat_id, message, **kwargs):
        return {"error": "You must pass the token from BotFather"}

    import gateway.outbound.send as smt
    monkeypatch.setattr(smt, "_send_to_platform", _refused)
    t = _target(None)
    sd._standalone_send(t, "the report", [])
    # A result-dict error surfaces at the caller; the send itself completed (definitive).
    assert not t.standalone_in_flight


# --- gate 1b: queueing arms the in-process drain timer (#127188 review, Enough1122) -----------

def test_queueing_arms_the_flood_drain_timer(monkeypatch, gateway_loop):
    """Gate 1 widened the enqueue side, but cron never enters the flood worker's two arming
    sites (boot adoption, agent-reply finalizer) — a retryable-marked row on an adapter that
    never reconnects would wait for the next boot's sweep. The enqueue must marshal
    ``_schedule_flood_redelivery`` onto the gateway loop (the worker thread has none)."""
    t = _target(gateway_loop)
    armed = []

    class Runner:
        def _schedule_flood_redelivery(self, platform, *, profile=None):
            armed.append((platform, profile))

    t.transport.adapter.gateway_runner = Runner()
    standalone_calls, errors = _run_lanes(
        t, gateway_loop, monkeypatch, standalone_outcome=(None, "definitive failure"))
    assert standalone_calls == ["the report"]
    assert any("queued text" in e for e in errors)
    # Flush the gateway loop so the call_soon_threadsafe-marshaled arming callback has run.
    asyncio.run_coroutine_threadsafe(asyncio.sleep(0), gateway_loop).result(timeout=5)
    assert armed == [("telegram", "primary")]


def test_queueing_without_a_runner_handle_still_queues(monkeypatch, gateway_loop):
    """No gateway_runner backref must not break queueing: the row still lands in the ledger and
    the next boot's sweep remains the backstop."""
    t = _target(gateway_loop)  # adapter carries no gateway_runner attribute
    _standalone_calls, errors = _run_lanes(
        t, gateway_loop, monkeypatch, standalone_outcome=(None, "definitive failure"))
    assert any("queued text" in e for e in errors)
    claimed = dl.sweep_failed_for_runtime("telegram", now=time.time() + 120, profile="primary")
    assert [row["content"] for row in claimed] == ["the report"]
