"""A send the platform takes only after the peer writes again is owed until then, and is sent once, marked late."""
import asyncio
import threading
import time
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway import delivery_ledger as dl
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from persistence_assembly import profile_scope

REFUSED = f"send refused: {dl.PEER_WAIT_ERROR} (ret=-2 prepare failed)"
RAW_REFUSED = ("iLink sendmessage session not ready: ret=-2 errcode=-2 errmsg=prepare failed"
               " — the user must send the bot a message first (or re-pair)")
ANSWER_A = "answer a"


@pytest.mark.parametrize("error, held", [
    (REFUSED, True),
    (RAW_REFUSED, True),
    ("send failed: ret=-2 prepare failed", True),
    ("iLink sendmessage session not ready", False),
    ("iLink sendmessage rate limited: ret=-2 errcode=-2 errmsg=rate limited", False),
])
def test_only_the_peer_wait_refusal_is_held(error, held):
    assert dl.is_peer_wait(error) is held


class _Adapter(BasePlatformAdapter):
    """Takes a send only for a chat in ``open``, and at most ``quota`` of them."""

    connect = disconnect = get_chat_info = None

    def __init__(self):
        super().__init__(PlatformConfig(enabled=True), Platform.TELEGRAM)
        self.open, self.shown, self.tries, self.quota, self.refusal = set(), [], 0, 99, REFUSED

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.tries += 1
        if chat_id not in self.open:
            return SendResult(success=False, error=self.refusal, retryable=self.tries % 2 == 0)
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
async def test_a_refused_reply_waits_for_its_own_peer_and_arrives_once(gateway, monkeypatch, caplog):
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
    with caplog.at_level("WARNING"):
        assert dl.claim_after_peer_wrote("telegram", "b", still_wanted=lambda *_: True, now=late) == []
    assert any(r.levelname == "WARNING" and "waited longer than" in r.getMessage() for r in caplog.records)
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


def _wire_inbound_runner(gateway):
    """The minimum a bare ``GatewayRunner`` needs for ``_handle_message`` to reach its turn paths."""
    runner = gateway.gateway_runner
    entry = SimpleNamespace(session_id="a", created_at=datetime.fromtimestamp(time.time() - 60, UTC))
    store = MagicMock()
    store.lookup_by_session_key.return_value = entry
    store._owned_row.return_value = (True, object())
    runner.session_store = store
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True)})
    runner.pairing_store = MagicMock()
    runner._is_user_authorized_for_source = lambda _s: True
    runner._admit_bot_message_for_source = lambda _s: True
    runner._delivery_adapter_for = lambda _s: gateway
    runner._intake_adapter_for = lambda _s: gateway
    runner._rescue_orphaned_overflow = lambda _k, _a: None
    runner._enqueue_fifo = MagicMock()
    runner._handle_message_with_agent = AsyncMock(return_value=None)
    runner._run_post_turn_hooks = AsyncMock()
    runner._early_peer_writes = None
    runner._background_tasks = set()
    return runner


def _setup_pending_reply(_gateway, _monkeypatch, runner):
    runner._hm_pending_reply_intercepts = AsyncMock(return_value="clarified")
    return "clarified"


def _setup_mute_approval(_gateway, monkeypatch, runner):
    from gateway import slash_commands
    monkeypatch.setattr(slash_commands, "any_mutes", lambda: True)
    monkeypatch.setattr(slash_commands, "event_muted", lambda _e, _k: True)
    runner._voice_key_for_source = lambda _s: "telegram:a"
    runner._is_session_running = lambda _k: True
    runner._route_plaintext_approval_while_busy = AsyncMock(return_value=True)


def _setup_fifo_busy_approval(_gateway, monkeypatch, runner):
    monkeypatch.setattr("gateway.session_authorities.active_authority", lambda _r: SimpleNamespace())
    runner._is_session_running = lambda _k: True
    runner._route_plaintext_approval_while_busy = AsyncMock(return_value=True)


def _setup_busy_steer(_gateway, monkeypatch, runner):
    monkeypatch.setattr("gateway.session_authorities.active_authority", lambda _r: SimpleNamespace())
    runner._is_session_running = lambda _k: True
    runner._route_plaintext_approval_while_busy = AsyncMock(return_value=False)
    runner._draining = False
    runner._peek_session_state = lambda _k: SimpleNamespace(
        turn=SimpleNamespace(agent=object()), persistent=SimpleNamespace(update_prompt_pending=False))
    runner._effective_busy_input_mode = lambda _s: "steer"
    runner._effective_busy_text_mode = lambda _s: "steer"
    runner._resolve_busy_steer_or_redirect = AsyncMock(
        return_value=SimpleNamespace(steered=True, redirected=False))
    runner._busy_interrupt_and_ack = AsyncMock()


def _setup_post_admission_consume(_gateway, monkeypatch, runner):
    monkeypatch.setattr("gateway.session_authorities.active_authority", lambda _r: SimpleNamespace())
    runner._is_session_running = lambda _k: False
    runner._hm_post_admission_consume = AsyncMock(return_value=(True, "plugin handled"))
    return "plugin handled"


_HELD_BRANCH_SETUP = {
    "pending_reply": _setup_pending_reply,
    "mute_approval": _setup_mute_approval,
    "fifo_busy_approval": _setup_fifo_busy_approval,
    "busy_steer": _setup_busy_steer,
    "post_admission_consume": _setup_post_admission_consume,
}


async def _held_then_branch(gateway, monkeypatch, path):
    """Hold one reply, then run *path*'s admitted inbound message; return ``(runner, result, expected)``."""
    gateway.refusal = RAW_REFUSED
    runner = _wire_inbound_runner(gateway)
    source = gateway.build_source(chat_id="a", chat_type="dm")
    held = MessageEvent(text="hi", source=source, message_id="m0")
    await gateway.send_final_ledgered(held, "s:a", ANSWER_A, {}, reply_to=None, is_ephemeral_response=False)
    assert gateway.shown == [] and gateway.tries == 1
    setup = _HELD_BRANCH_SETUP.get(path)
    if setup is None:  # pragma: no cover - guards the parameter list
        raise AssertionError(path)
    expected = setup(gateway, monkeypatch, runner)
    gateway.open.add("a")
    result = await runner._handle_message(MessageEvent(text="yes", source=source, message_id="m1"))
    for _ in range(100):
        if not runner._background_tasks:
            break
        await asyncio.sleep(0.02)
    return runner, result, expected


@pytest.mark.asyncio
@pytest.mark.parametrize("path", [
    "pending_reply", "mute_approval", "fifo_busy_approval", "busy_steer", "post_admission_consume",
])
async def test_every_admitted_inbound_consumer_branch_releases_held_text(gateway, monkeypatch, path):
    """S2-1: a message consumed before the turn (pending reply, mute approval, busy plaintext approval,
    steer folded into the running turn, plugin consume) still opens the reply window and flushes once."""
    _runner, result, expected = await _held_then_branch(gateway, monkeypatch, path)
    assert result == expected
    assert gateway.shown == [("a", dl.PEER_WAIT_MARKER + ANSWER_A)] and gateway.tries == 2


@pytest.mark.asyncio
async def test_an_unauthorized_inbound_does_not_release_held_text(gateway):
    """Only admitted messages open the window: a stranger's message leaves the held row waiting."""
    gateway.refusal = RAW_REFUSED
    runner = _wire_inbound_runner(gateway)
    source = gateway.build_source(chat_id="a", chat_type="dm")
    await gateway.send_final_ledgered(
        MessageEvent(text="hi", source=source, message_id="m0"), "s:a", ANSWER_A, {}, reply_to=None,
        is_ephemeral_response=False)
    runner._is_user_authorized_for_source = lambda _s: False
    gateway.open.add("a")
    assert await runner._handle_message(MessageEvent(text="yes", source=source, message_id="m1")) is None
    for _ in range(100):
        if not runner._background_tasks:
            break
        await asyncio.sleep(0.02)
    assert gateway.shown == [] and gateway.tries == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("error", ["send failed: ret=-2 prepare failed", RAW_REFUSED])
async def test_a_peer_wait_refusal_is_never_retried_inline(gateway, error):
    """S2-2: the untagged ``prepare failed`` variant is a hold, not a retryable transient: one send only."""
    gateway.refusal = error
    adapter = gateway

    async def always_retryable(chat_id, content, reply_to=None, metadata=None):
        adapter.tries += 1
        return SendResult(success=False, error=error, retryable=True)

    adapter.send = always_retryable
    result = await adapter._send_with_retry("a", ANSWER_A, max_retries=2, base_delay=0)
    assert result.success is False and result.error == error
    assert adapter.tries == 1


@pytest.mark.asyncio
async def test_accepted_inbound_releases_a_raw_peer_wait_refusal_once(gateway):
    """An adapter build that reports only iLink's wording still holds, and the gateway's next admitted message frees it."""
    gateway.refusal = RAW_REFUSED
    runner = _wire_inbound_runner(gateway)
    source = gateway.build_source(chat_id="a", chat_type="dm")
    first = MessageEvent(text="hi", source=source, message_id="m1")
    await gateway.send_final_ledgered(first, "s:a", ANSWER_A, {}, reply_to=None, is_ephemeral_response=False)
    assert gateway.shown == [] and gateway.tries == 1

    gateway.open.add("a")
    await runner._handle_message(first)
    for _ in range(100):
        if gateway.shown and not runner._background_tasks:
            break
        await asyncio.sleep(0.02)
    assert gateway.shown == [("a", dl.PEER_WAIT_MARKER + ANSWER_A)] and gateway.tries == 2

    await runner._handle_message(MessageEvent(text="again", source=source, message_id="m2"))
    for _ in range(100):
        if not runner._background_tasks:
            break
        await asyncio.sleep(0.02)
    assert gateway.shown == [("a", dl.PEER_WAIT_MARKER + ANSWER_A)]  # one send for the peer's write


@pytest.mark.asyncio
async def test_a_refused_attachment_is_not_held_or_redelivered(gateway, monkeypatch, tmp_path):
    """Only text can wait for the peer; a media refusal is reported to the turn and never replayed."""
    gateway.refusal = RAW_REFUSED
    event = MessageEvent(text="hi", source=gateway.build_source(chat_id="a", chat_type="dm"), message_id="m1")
    document = tmp_path / "report.pdf"
    document.write_bytes(b"%PDF-1.4\n")
    monkeypatch.setattr(gateway, "send_document", AsyncMock(
        return_value=SendResult(success=False, error=RAW_REFUSED, retryable=False)))
    monkeypatch.setattr(gateway, "_notify_media_delivery_failure", AsyncMock())
    results = []
    await gateway._deliver_media_attachments(
        event, [], [str(document)], force_document_attachments=False, human_delay=0,
        metadata={}, record_delivery=results.append)
    assert [r.success for r in results] == [False]
    gateway.open.add("a")
    await gateway.redeliver_after_peer_wrote("a", "hi")
    assert gateway.shown == [] and dl.pending_retries(now=time.time()) == []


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