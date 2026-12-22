"""A cron send that both Slack lanes refused outright reached nobody, so it may be handed over again.

The REAL Slack adapter's live send and the REAL registered standalone sender both get
``invalid_auth`` from Slack before any text is posted. Cron must then count the target as provably
unsent (``sent_nothing``), as it already does when only the standalone lane ran; otherwise
awareness deletes a home alert nobody saw. A refusal after a chunk landed is partial, never replayed.
"""
import asyncio
import sys
import threading
from unittest.mock import MagicMock

import pytest

import cron.scheduler_delivery as sd
from gateway.config import GatewayConfig, Platform, PlatformConfig


def _ensure_slack_mock():
    if "slack_bolt" in sys.modules and hasattr(sys.modules["slack_bolt"], "__file__"):
        return
    slack_bolt, slack_sdk = MagicMock(), MagicMock()
    slack_bolt.async_app.AsyncApp = MagicMock
    slack_bolt.adapter.socket_mode.async_handler.AsyncSocketModeHandler = MagicMock
    slack_sdk.web.async_client.AsyncWebClient = MagicMock
    for name, mod in [
        ("slack_bolt", slack_bolt), ("slack_bolt.async_app", slack_bolt.async_app),
        ("slack_bolt.adapter", slack_bolt.adapter), ("slack_bolt.adapter.socket_mode", slack_bolt.adapter.socket_mode),
        ("slack_bolt.adapter.socket_mode.async_handler", slack_bolt.adapter.socket_mode.async_handler),
        ("slack_sdk", slack_sdk), ("slack_sdk.web", slack_sdk.web),
        ("slack_sdk.web.async_client", slack_sdk.web.async_client),
    ]:
        sys.modules.setdefault(name, mod)


_ensure_slack_mock()

from plugins.platforms.slack.adapter import SlackAdapter

REFUSED = {"ok": False, "error": "invalid_auth"}


class _Refused(Exception):
    """What slack_sdk raises for an ``ok: false`` answer: the answer rides ``.response``."""

    def __init__(self):
        super().__init__("The request to the Slack API failed. (error: invalid_auth)")
        self.response = REFUSED


@pytest.fixture(autouse=True)
def _no_mirror(monkeypatch):
    monkeypatch.setattr(sd, "_maybe_mirror_cron_delivery", lambda *a, **k: None)


@pytest.fixture
def loop():
    lp = asyncio.new_event_loop()
    threading.Thread(target=lp.run_forever, daemon=True).start()
    yield lp
    lp.call_soon_threadsafe(lp.stop)


def _standalone_answers(monkeypatch, answer):
    """Every standalone ``chat.postMessage`` answers ``answer``; returns the posts made."""
    from gateway.outbound.senders import _plugin_standalone_sender

    slack_mod = sys.modules[_plugin_standalone_sender("slack")[0].__module__]  # the module cron calls
    posts = []

    async def post(session, token, method, payload, req_kw):
        posts.append(payload["text"])
        return answer

    monkeypatch.setattr(slack_mod, "_slack_json_post", post)
    return posts


def _target(loop, client):
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake"))
    adapter._app, adapter._bot_user_id, adapter._running = MagicMock(), "U_BOT", True
    adapter._get_client = lambda *a, **k: client

    class Transport:
        is_relay = False

        def __init__(self):
            self.adapter = adapter

        async def send(self, platform, chat_id, content, metadata=None):
            return await adapter.send(chat_id, content, metadata=metadata)

    fields = {n: None for n in sd._TargetDelivery.__dataclass_fields__}
    fields.update(job={"id": "job-1"}, platform=Platform.SLACK, platform_name="slack", chat_id="C123",
                  thread_id=None, transport=Transport(), config=GatewayConfig(), loop=loop, target_adapters={},
                  mirror_text="", origin={}, live_adapter_ready=True,
                  pconfig=type("P", (), {"token": "xoxb-fake", "extra": {}})())
    return sd._TargetDelivery(**fields)


def _deliver(t, content, errors=None):
    te, de = [], errors if errors is not None else []
    landed = sd._deliver_via_live_adapter(t, content, [], target_errors=te, delivery_errors=de,
                                          unverified_targets=[])
    return landed or sd._deliver_standalone(t, content, [], te, de)


@pytest.mark.parametrize("error,unsent", [(_Refused, True), (ConnectionRefusedError, True), (TimeoutError, False)])
def test_both_lanes_refused_before_posting_is_provably_unsent(monkeypatch, loop, error, unsent):
    async def refuse(**kw):
        raise error()

    client = MagicMock()
    client.chat_postMessage = refuse
    standalone = _standalone_answers(monkeypatch, REFUSED)
    t = _target(loop, client)
    assert not _deliver(t, "the alert")
    assert standalone == ["the alert"]  # the standalone lane really ran and was refused too
    assert sd.sent_nothing(t) is unsent


class _RateLimited(Exception):
    """slack_sdk's error for Slack's real rate limit: HTTP 429, ``Retry-After``, ``ratelimited`` body."""

    def __init__(self):
        super().__init__("The request to the Slack API failed. (error: ratelimited)")
        self.response = type("R", (), {"status_code": 429, "headers": {"Retry-After": "30"},
                                       "data": {"ok": False, "error": "ratelimited"}})()


@pytest.mark.parametrize("live,standalone_answer,unsent", [
    (_RateLimited, {"ok": False, "error": "ratelimited"}, True),
    (lambda: _RefusedWith("is_archived"), {"ok": False, "error": "is_archived"}, True),
    (lambda: _RefusedWith("restricted_action"), {"ok": False, "error": "restricted_action"}, True),
    (lambda: _RefusedWith("internal_error"), {"ok": False, "error": "internal_error"}, False),
])
def test_definite_refusals_on_both_lanes_keep_the_alert_unsent(monkeypatch, loop, live, standalone_answer, unsent):
    """A rate limit, archived channel or posting restriction posts nothing on either lane; an
    ambiguous error may have landed and stays uncertain."""
    async def refuse(**kw):
        raise live()

    client = MagicMock()
    client.chat_postMessage = refuse
    standalone = _standalone_answers(monkeypatch, standalone_answer)
    t = _target(loop, client)
    assert not _deliver(t, "the alert")
    assert standalone == ["the alert"]
    assert sd.sent_nothing(t) is unsent


class _RefusedWith(Exception):
    def __init__(self, error):
        super().__init__(f"The request to the Slack API failed. (error: {error})")
        self.response = {"ok": False, "error": error}


@pytest.mark.asyncio
async def test_only_scheduled_posts_use_a_single_attempt_client(loop):
    seen = []

    class Client:
        retry_handlers = [object()]

        async def chat_postMessage(self, **kw):
            seen.append((self.retry_handlers, kw["text"]))
            return {"ok": True, "ts": "1.1"}

    client = Client()
    adapter = _target(loop, client).transport.adapter
    reply = ("word " * 1000).strip()
    await adapter.send("C123", reply)
    await adapter.send("C123", "scheduled", metadata={"job_id": "job-1"})
    assert seen == [(Client.retry_handlers, reply.strip()), ([], "scheduled")]
    assert client.retry_handlers is Client.retry_handlers


def test_a_refusal_after_a_landed_chunk_reports_partial_without_replay(monkeypatch, loop):
    """Chunk 1 is in the chat when chunk 2 is refused: handing the text over again repeats it."""
    landed = []

    async def post(**kw):
        if landed:
            raise _Refused()
        landed.append(kw["text"])
        return {"ok": True, "ts": "1.1"}

    client = MagicMock()
    client.chat_postMessage = post
    standalone = _standalone_answers(monkeypatch, REFUSED)
    t = _target(loop, client)
    errors = []
    handled = _deliver(t, ("word " * 9000).strip(), errors)
    assert handled and errors  # partial delivery is reported, never handed off for a full resend
    assert len(landed) == 1 and not standalone
    assert sd.sent_nothing(t) is False
