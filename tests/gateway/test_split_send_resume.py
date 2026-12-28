"""A long reply goes out as several messages. When one of them fails, the parts already in the chat are never sent
again, and the rest is either sent or reported as failed; a failed reply's later redelivery sends only the rest."""

import asyncio
import re
from types import SimpleNamespace

import aiohttp
import httpx
import pytest
import pytest_asyncio
from aiohttp import web

from gateway import delivery_ledger
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.delivery import DeliveryRouter, DeliveryTarget, DeliveryTransport, PartialDeliveryError
from gateway.platforms import helpers
from gateway.platforms.event import MessageEvent
from gateway.platforms.helpers import reply_file_off
from gateway.run import GatewayRunner
from gateway.session import SessionSource

LINES = 1300
REPLY = "".join(f"line {i:04d} " + "x" * 90 + "\n" for i in range(LINES))


class Chat:
    """The far end. The first message carrying ``line 0480`` is answered with an error, or read and not answered."""

    def __init__(self, failure):
        self.failure, self.shown = failure, []

    def take(self, text):
        """True when the message was accepted."""
        failure = self.failure if "line 0480" in text else None
        if failure:
            self.failure = None
            if failure == "refused":
                return False
        self.shown.append(text)
        if failure == "unanswered":
            raise ConnectionResetError("no answer")
        return True

    def lines(self):
        return re.findall(r"line (\d{4})", "".join(self.shown))


@pytest_asyncio.fixture
async def http_chat():
    """``start(chat, read, accepted, refused)`` serves ``chat`` over loopback HTTP and returns the port."""
    runners = []

    async def start(chat, read, accepted, refused):
        async def handle(request):
            text = read(await request.json()) if request.method == "POST" else None
            if text is None:
                return web.json_response({"result": {}})
            try:
                return web.json_response(accepted) if chat.take(text) else refused()
            except ConnectionResetError:
                request.transport.close()
                return web.Response()
        app = web.Application(client_max_size=10 ** 7)
        app.router.add_route("*", "/{path:.*}", handle)
        runner = web.AppRunner(app)
        await runner.setup()
        runners.append(runner)
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        return runner.addresses[0][1]
    yield start
    for runner in runners:
        await runner.cleanup()


async def _whatsapp(chat, start):
    from plugins.platforms.whatsapp.adapter import WhatsAppAdapter
    port = await start(chat, lambda body: body.get("message"), {"messageId": "m"},
                       lambda: web.json_response({"error": "internal-server-error"}, status=500))
    adapter = WhatsAppAdapter(PlatformConfig(enabled=True, extra={"bridge_port": port}))
    adapter._running, adapter._bridge_port = True, port
    adapter._http_session = aiohttp.ClientSession()

    async def bridge_up():
        return None
    adapter._bridge_unavailable = adapter._check_managed_bridge_exit = bridge_up
    return adapter, adapter._http_session.close


async def _signal(chat, start):
    from plugins.platforms.signal.adapter import SignalAdapter
    port = await start(chat, lambda body: body["params"].get("message") if body["method"] == "send" else None,
                       {"result": {"timestamp": 1, "results": [{"type": "SUCCESS"}]}},
                       lambda: web.json_response({"error": "unavailable"}, status=503))
    adapter = SignalAdapter(PlatformConfig(
        enabled=True, extra={"http_url": f"http://127.0.0.1:{port}", "account": "+15550001111"}))
    adapter.client = httpx.AsyncClient()
    return adapter, adapter.client.aclose


async def _mattermost(chat, start):
    from plugins.platforms.mattermost.adapter import MattermostAdapter
    port = await start(chat, lambda body: body.get("message"), {"id": "p"},
                       lambda: web.json_response({"message": "internal"}, status=500))
    adapter = MattermostAdapter(PlatformConfig(enabled=True, token="t", extra={"url": f"http://127.0.0.1:{port}"}))
    adapter._session = aiohttp.ClientSession()
    return adapter, adapter._session.close


class _Refused(Exception):
    """An SDK error carrying the platform's HTTP answer (slack_sdk ``response``, mautrix ``http_status``)."""
    http_status = 500
    response = SimpleNamespace(status_code=500, headers={})


async def _closed():
    return None


async def _matrix(chat, _start):
    from plugins.platforms.matrix.adapter import MatrixAdapter
    adapter = MatrixAdapter(PlatformConfig(enabled=True, token="t", extra={"homeserver": "http://x", "user_id": "@b:x"}))
    adapter._encryption = False

    async def send_room_message(_chat_id, content):
        if not chat.take(content["body"]):
            raise _Refused("M_UNKNOWN")
        return "$event"
    adapter._send_room_message = send_room_message
    return adapter, _closed


async def _matrix_encrypted(chat, start):
    adapter, close = await _matrix(chat, start)
    adapter._encryption, adapter._client = True, SimpleNamespace(crypto=SimpleNamespace(share_keys=_closed))
    return adapter, close


async def _slack(chat, _start):
    from plugins.platforms.slack.adapter import SlackAdapter
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="x"))

    async def post(**kwargs):
        if not chat.take(kwargs["text"]):
            raise _Refused("server error")
        return {"ok": True, "ts": "1"}
    adapter._app, adapter._get_client = object(), lambda *_a, **_k: SimpleNamespace(chat_postMessage=post)
    return adapter, _closed


async def _discord(chat, _start):
    from plugins.platforms.discord.adapter import DiscordAdapter
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="t"))

    async def send(content, **_kwargs):
        if not chat.take(content):
            raise _Refused("server error")
        return SimpleNamespace(id=1)
    channel = SimpleNamespace(id=1, send=send)
    adapter._client = SimpleNamespace(get_channel=lambda _id: channel)
    return adapter, _closed


async def _teams(chat, _start):
    from plugins.platforms.teams.adapter import TeamsAdapter
    adapter = TeamsAdapter(PlatformConfig(enabled=True, extra={}))

    async def send(*args):
        if not chat.take(args[-1]):
            raise _Refused("server error")
        return SimpleNamespace(id="1")
    adapter._app = SimpleNamespace(send=send, reply=send)
    return adapter, _closed


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["refused", "unanswered"])
@pytest.mark.parametrize("make", [_whatsapp, _signal, _mattermost, _matrix, _matrix_encrypted, _slack, _discord, _teams])
async def test_failed_part_never_repeats_the_others_nor_hides_the_rest(make, failure, http_chat, monkeypatch):
    monkeypatch.setattr(helpers, "_PART_RETRY_DELAYS", (0, 0))
    chat = Chat(failure)
    adapter, close = await make(chat, http_chat)
    try:
        with reply_file_off():
            result = await adapter._send_with_retry("15550002222", REPLY, reply_to="47", base_delay=0)
    finally:
        await close()
    shown = chat.lines()
    assert len(shown) == len(set(shown))
    if failure == "refused":  # the platform said no: that part and the rest follow
        assert result.success and len(shown) == LINES
    else:  # it may be in the chat: not repeated, and the reply is not called delivered
        assert not result.success and len(shown) < LINES
        assert not delivery_ledger.is_reconnect_only(result.error)  # nothing reconnects after one lost answer


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["refused", "unanswered"])
async def test_redelivery_sends_only_what_did_not_arrive(failure, http_chat, monkeypatch):
    """The real ledger row and redelivery: what surely landed is not repeated, and the "may be a duplicate" note
    appears only when the first part sent after it may already be there."""
    monkeypatch.setattr(helpers, "_PART_RETRY_DELAYS", ())  # the platform stays down longer than the quick retries
    chat = Chat(failure)
    adapter, close = await _signal(chat, http_chat)
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.adapters, runner._profile_adapters, runner._running = {Platform.SIGNAL: adapter}, {}, False

    async def keep_all(claimed, require_success=False):
        return list(claimed)
    runner._clear_resume_pending_for_claimed_obligations = keep_all
    event = MessageEvent(text="q", message_id="m1", source=SessionSource(
        platform=Platform.SIGNAL, chat_id="+15550002222", chat_type="dm"))
    try:
        result, _ = await adapter.send_final_ledgered(event, "session", REPLY, {}, reply_to=None)
        assert not result.success
        before = len(chat.shown)
        now = delivery_ledger.time.time() + 3600
        monkeypatch.setattr(delivery_ledger.time, "time", lambda: now)
        assert await runner._redeliver_failed_obligations_for_platform(Platform.SIGNAL) == 1
    finally:
        await close()
    sent_later = chat.shown[before:]
    assert "line 0000" not in "".join(sent_later)
    assert set(chat.lines()) == {f"{i:04d}" for i in range(LINES)}
    assert ("Recovered reply" in sent_later[0]) is (failure == "unanswered")


@pytest.mark.asyncio
async def test_mattermost_does_not_read_another_chats_answer():
    """Chat B gets an HTTP 500 while chat A still waits; A's connection then drops. A's message may have arrived."""
    from plugins.platforms.mattermost.adapter import MattermostAdapter
    waiting, answered = asyncio.Event(), asyncio.Event()

    async def handle(request):
        if (await request.json())["channel_id"] == "B":
            return web.json_response({"message": "internal"}, status=500)
        waiting.set()
        await answered.wait()
        request.transport.close()
        return web.Response()
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handle)
    server = web.AppRunner(app)
    await server.setup()
    await web.TCPSite(server, "127.0.0.1", 0).start()
    url = f"http://127.0.0.1:{server.addresses[0][1]}"
    adapter = MattermostAdapter(PlatformConfig(enabled=True, token="t", extra={"url": url}))
    adapter._session = aiohttp.ClientSession()
    try:
        first = asyncio.create_task(adapter.send("A", "hello"))
        await waiting.wait()
        refused = await adapter.send("B", "hello")
        answered.set()
        dropped = await first
    finally:
        await adapter._session.close()
        await server.cleanup()
    assert refused.raw_response["never_landed"] is True
    assert dropped.raw_response["never_landed"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["refused", "unanswered"])
async def test_scheduled_message_keeps_its_end(failure, http_chat, monkeypatch):
    """Cron's lane has no retry of its own and does not send a partly delivered message again."""
    monkeypatch.setattr(helpers, "_PART_RETRY_DELAYS", (0, 0))
    chat = Chat(failure)
    adapter, close = await _whatsapp(chat, http_chat)
    target = DeliveryTarget(platform=Platform.WHATSAPP, chat_id="15550002222", is_explicit=True)
    sending = DeliveryRouter(GatewayConfig(), {Platform.WHATSAPP: adapter})._deliver_to_platform(
        target, REPLY, {}, transport=DeliveryTransport(adapter, None, Platform.WHATSAPP))
    try:
        if failure == "refused":
            assert (await sending).success
        else:
            with pytest.raises(PartialDeliveryError):
                await sending
    finally:
        await close()
    assert chat.lines() == [f"{i:04d}" for i in range(LINES)]


@pytest.mark.asyncio
async def test_irc_does_not_call_lines_sent_after_the_connection_closed(monkeypatch):
    from plugins.platforms.irc.adapter import IRCAdapter
    monkeypatch.setattr(helpers, "_PART_RETRY_DELAYS", ())
    adapter, wire = IRCAdapter(PlatformConfig(enabled=True, extra={"server": "x", "channel": "#c"})), []

    async def drain():
        adapter._writer = None  # the connection ends after the first line
    adapter._writer = SimpleNamespace(is_closing=lambda: False, write=wire.append, drain=drain)
    result = await adapter.send("#c", "one\ntwo\nthree")
    assert not result.success and not (await result.resume()).success
    assert len(wire) == 1
