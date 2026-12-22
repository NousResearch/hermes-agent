"""A parked routine result whose Bot Chat is gone is sent to its fallback again only when the last
attempt provably sent nothing. A send whose answer was lost may be on screen already: it is kept as
``ambiguous`` evidence, reported as undelivered, and never repeated.

Real: the drain, ``_deliver_result`` with both send lanes, the delivery queue and the incident store.
Seams: the platform's answers, the fallback's choice of channel and the missing Bot Chat.
"""
import asyncio
import json
import threading

import pytest

from cron import bot_chat_legacy, delivery_queue, incidents, jobs
from cron import scheduler_delivery as delivery
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from hermes_constants import get_hermes_home

REFUSED = {"error": "Unauthorized", "delivery": "none"}
LOST = {"error": "read timed out", "delivery": "uncertain"}
SENT = {"success": True, "message_id": "7"}
KEY = "a" * 64


@pytest.fixture
def loop():
    running = asyncio.new_event_loop()
    thread = threading.Thread(target=running.run_forever, daemon=True)
    thread.start()
    yield running
    running.call_soon_threadsafe(running.stop)
    thread.join(timeout=10)
    running.close()


class _Adapter:
    """A live adapter that loses the answer to every post."""

    def __init__(self):
        self.posts = []

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.posts.append(content)
        return SendResult(success=False, error="read timed out")


@pytest.mark.parametrize("for_failure", [False, True])
@pytest.mark.parametrize("case,status", [
    ("live answer lost, standalone refused", "ambiguous"),
    ("standalone answer lost", "ambiguous"),
    ("broke off after the send", "ambiguous"),
    ("refused", "queued"),
    ("no channel", "queued"),
])
def test_a_reroute_is_repeated_only_when_nothing_was_sent(monkeypatch, loop, case, status, for_failure):
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId
    from persistence_assembly import open_persistence, profile_scope

    # The profile's store, which the drain waits for.
    open_persistence(profile_scope()).sessions.create(NewSession(session_id=SessionId("cron_tea_1"), source="cron"))
    monkeypatch.delenv("_HERMES_CRON_EXTERNAL_WORKER", raising=False)
    monkeypatch.setattr("gateway.config.load_gateway_config", lambda: GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="fixture")}))
    # The stored job still carries an earlier attempt's verdict for this same execution.
    job = dict(id="tea", name="Tea", deliver="bot-chat", failure_deliver="telegram:9",
               last_delivery_reached_none=True, last_delivery_reached_none_execution_id="run-1")
    monkeypatch.setattr(jobs, "get_job", lambda key: dict(job))
    monkeypatch.setattr(jobs, "update_job", lambda key, values: None)
    monkeypatch.setattr("bots.live_delivery.find_canonical_live_owner", lambda home: {"session_id": ""})
    fallback = ["nowhere" if case == "no channel" else "telegram:-100"]
    monkeypatch.setattr("cron.bot_chat_fallback.fallback_deliver", lambda fired, resolve: fallback[0])
    answers = [LOST if case == "standalone answer lost" else SENT if case.startswith("broke") else REFUSED]
    posts = []

    async def standalone(platform, pconfig, chat_id, content, **kwargs):
        posts.append(json.loads(path.read_text(encoding="utf-8"))["status"])
        return answers[0]

    monkeypatch.setattr("gateway.outbound.send._send_pinned_to_platform", standalone)
    if case.startswith("broke"):
        def broken(*args, **kwargs):
            raise OSError("disk full")
        monkeypatch.setattr(delivery, "record_cron_delivery", broken)
    adapter = _Adapter()
    adapters = {Platform.TELEGRAM: adapter} if case.startswith("live") else None
    delivery_queue.enqueue("run-1", dict(job, execution_id="run-1"), "Tea is ready")
    monkeypatch.setattr(delivery_queue, "get_status", lambda key, real=delivery_queue.get_status: (
        dict(real(key), status="delivered") if key == "run-1" else real(key)))
    bot_chat_legacy.defer(KEY, dict(job, execution_id="run-1"), "Tea is ready",
                          get_hermes_home().resolve(), for_failure=for_failure)
    path = get_hermes_home() / "cron" / "bot_chat_pending" / f"{KEY}.json"

    def drain():
        bot_chat_legacy.drain_legacy_pending(adapters, loop)
        return json.loads(path.read_text(encoding="utf-8"))

    record = drain()
    assert len(posts) == (case != "no channel") and len(adapter.posts) == case.startswith("live")
    assert all(state == "ambiguous" for state in posts)  # restart during send must not replay it
    assert record["status"] == status, record

    # The channel works on the next tick.
    monkeypatch.setattr(delivery, "record_cron_delivery", lambda *args, **kwargs: None)
    fallback[0], answers[0], adapters = "telegram:-100", SENT, None
    before = len(posts)
    record = drain()
    if status == "queued":
        assert len(posts) == before + 1 and (record["status"], record["error"]) == ("rerouted", None)
        return
    assert len(posts) == before and len(adapter.posts) == case.startswith("live")
    assert record["status"] == "ambiguous" and record["error"].startswith("may have been delivered")
    assert bot_chat_legacy.parked_outcome("run-1") == ("failed", record["error"])
    if not for_failure:
        assert any(row["job_id"] == "tea" for row in incidents.list_incidents())
        notice = delivery_queue.get_status("run-1:delivery-failure")
        assert "may not have been delivered" in json.dumps(notice)
