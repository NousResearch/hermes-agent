"""A send the platform takes only after the peer writes again is owed until then, and is sent once, marked late."""
import asyncio
import threading
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway import delivery_ledger as dl
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from persistence_assembly import profile_scope

REFUSED = f"send refused: {dl.PEER_WAIT_ERROR} (ret=-2 prepare failed)"


class _Adapter(BasePlatformAdapter):
    """Takes a send only for a chat in ``open``, and at most ``quota`` of them."""

    connect = disconnect = get_chat_info = None

    def __init__(self):
        super().__init__(PlatformConfig(enabled=True), Platform.TELEGRAM)
        self.open, self.shown, self.tries, self.quota = set(), [], 0, 99

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.tries += 1
        if chat_id not in self.open:
            return SendResult(success=False, error=REFUSED, retryable=self.tries % 2 == 0)
        self.quota -= 1
        if self.quota <= 0:
            self.open.discard(chat_id)
        self.shown.append((chat_id, content))
        return SendResult(success=True, message_id="1")


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(dl, "_scope", lambda: profile_scope(home=tmp_path))
    monkeypatch.setattr(dl, "ledger_enabled", lambda config=None: True)
    adapter, runner = _Adapter(), object.__new__(GatewayRunner)
    runner.adapters, runner._profile_adapters, runner.session_store = {Platform.TELEGRAM: adapter}, {}, None
    runner._active_profile_name = lambda: "default"
    monkeypatch.setattr(GatewayRunner, "async_session_store", AsyncMock())
    runner._running = True
    adapter.gateway_runner = runner
    return adapter


@pytest.mark.asyncio
async def test_a_refused_reply_waits_for_its_own_peer_and_arrives_once(gateway, monkeypatch):
    """Not by timer, not at a restart, not in another chat or profile, not after /new or a delete."""
    began, deleted = datetime.fromtimestamp(time.time() - 60, UTC), set()
    entries = {f"s:{chat}": SimpleNamespace(session_id=chat, created_at=began) for chat in ("a", "b", "reset", "deleted")}
    gateway.gateway_runner.session_store = SimpleNamespace(
        lookup_by_session_key=entries.get, _owned_row=lambda sid, _key: (True, None if sid in deleted else object()))

    async def reply(chat, text, profile=None):
        gateway._owner_profile = profile
        event = MessageEvent(text="hi", source=gateway.build_source(chat_id=chat, chat_type="dm"), message_id=text)
        await gateway.send_final_ledgered(event, f"s:{chat}", text, {}, reply_to=None, is_ephemeral_response=False)
        gateway._owner_profile = None

    for chat in entries:
        await reply(chat[2:], f"answer {chat[2:]}")
    await reply("a", "the other bot's answer", profile="other")
    assert gateway.shown == [] and gateway.tries == 5
    hour = time.time() + 3600
    assert dl.pending_retries(now=hour) == [] and dl.sweep_failed_for_runtime("telegram", now=hour) == []

    pid, started = dl._owner_stamp()  # restart: the rows' owner is dead now
    monkeypatch.setattr(dl, "_owner_stamp", lambda: (pid, started + 1))
    monkeypatch.setattr(dl, "_owner_alive", lambda _pid, at: at == started + 1)
    runner, gateway.open = gateway.gateway_runner, {"a", "b", "reset", "deleted"}
    runner._early_peer_writes = []  # still starting: the rows are not this process's yet
    await gateway.redeliver_after_peer_wrote("b", "/status")
    await gateway.redeliver_after_peer_wrote("a", "hi")
    assert gateway.tries == 5
    monkeypatch.setattr(runner, "_send_restart_notification", AsyncMock(), raising=False)
    await runner._await_startup_boot_sends(planned_restart_notification_pending=False)
    assert gateway.shown == [("a", dl.PEER_WAIT_MARKER + "answer a")] and gateway.tries == 6

    await gateway.redeliver_after_peer_wrote("reset", "/new")  # arrives before the reset has happened
    entries["s:reset"].created_at = datetime.fromtimestamp(time.time() + 1, UTC)
    deleted.add("deleted")
    await asyncio.gather(*(gateway.redeliver_after_peer_wrote("a", "hi") for _ in range(4)))
    for chat in ("a", "reset", "deleted"):
        await gateway.redeliver_after_peer_wrote(chat, "hi")
    assert gateway.shown == [("a", dl.PEER_WAIT_MARKER + "answer a")]
    late = time.time() + dl.STALE_AFTER_SECONDS + 60
    assert dl.claim_after_peer_wrote("telegram", "b", still_wanted=lambda *_: True, now=late) == []
    await gateway.redeliver_after_peer_wrote("b", "hi")
    assert len(gateway.shown) == 1  # expired rows are dropped, not delivered

    for n in range(dl.PEER_WAIT_MAX_PER_CHAT + 2):
        gateway.open.discard("a")
        await reply("a", f"n{n}")
    for _ in range(dl.PEER_WAIT_MAX_PER_CHAT):  # one text per message of the contact: the rest keep their attempts
        gateway.open.add("a")
        gateway.quota, before = 1, gateway.tries
        await gateway.redeliver_after_peer_wrote("a", "hi")
        assert gateway.tries - before <= 2
    assert [text.rsplit("n", 1)[1] for _, text in gateway.shown[1:]] == [str(n) for n in range(2, dl.PEER_WAIT_MAX_PER_CHAT + 2)]


@pytest.mark.parametrize("live, answer, held", [
    (False, {"error": REFUSED}, True),  # the documented shape
    (True, {"error": "no context token"}, True),  # the live refusal is what counts
    (False, {"error": REFUSED, "delivery": "partial"}, False),
    (False, {"error": REFUSED, "delivered_message_ids": ["1"]}, False),
])
def test_a_refused_cron_text_waits_for_the_peer_and_settles_its_run(gateway, monkeypatch, live, answer, held):
    from cron import delivery_queue, executions, jobs, scheduler
    from gateway.outbound import send as outbound

    async def standalone(*_a, **_kw):
        return dict(answer)

    monkeypatch.setattr(outbound, "_send_pinned_to_platform", standalone)
    monkeypatch.setattr("gateway.config.load_gateway_config", lambda: SimpleNamespace(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="t")}, get_home_channel=lambda p: None))
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    try:
        job, runs = jobs.create_job(prompt="p", schedule="every 1h", deliver="telegram:a"), []
        for _ in range(2):  # the same text twice
            run = executions.create_execution(job["id"], source="builtin")["id"]
            delivery_queue.enqueue(run, dict(job, execution_id=run), "the report")
            jobs.mark_job_run(job["id"], True, status="delivery_queued", execution_id=run)
            executions.finish_execution(run, success=True, delivery_outcome="queued")
            scheduler.drain_delivery_queue(gateway.gateway_runner.adapters if live else {}, loop)
            assert executions.get_execution(run)["delivery_outcome"] != "delivered" and gateway.shown == []
            runs.append(run)
        gateway.open = {"a"}
        asyncio.run_coroutine_threadsafe(gateway.redeliver_after_peer_wrote("a", "hi"), loop).result(60)
        assert len(gateway.shown) == 2 * held
        assert all(chat == "a" and text.startswith(dl.PEER_WAIT_MARKER) and "the report" in text for chat, text in gateway.shown)
        assert not held or [executions.get_execution(run)["delivery_outcome"] for run in runs] == ["delivered"] * 2
    finally:
        loop.call_soon_threadsafe(loop.stop)
