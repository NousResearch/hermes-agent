"""A message that arrives while the gateway shuts down is answered or left with its platform, never lost (#180050)."""
import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from gateway.config import PlatformConfig
from gateway.parked_route_refusal import ParkedRouteRefused
from gateway.run_runtime import drain_gateway_runtime
from tests.gateway.test_google_chat import GoogleChatAdapter, _make_chat_envelope


def _collect(adapter):
    handled = []

    async def handler(event):
        handled.append(event.text)

    adapter.set_message_handler(handler)
    return handled


def _drain(adapter):
    return drain_gateway_runtime(SimpleNamespace(
        session_runtime_descriptor={"state": "running"}, adapters={"platform": adapter}))


@pytest.mark.asyncio
async def test_google_chat_keeps_what_it_took_and_gives_back_what_comes_later(tmp_path):
    adapter = GoogleChatAdapter(PlatformConfig(enabled=True))
    adapter._thread_count_store._path = tmp_path / "counts.json"
    adapter._loop = asyncio.get_running_loop()
    handled, answers = _collect(adapter), {}
    build, downloading, downloaded = adapter._build_message_event, asyncio.Event(), asyncio.Event()

    async def slow_attachment(*args):
        downloading.set()
        await downloaded.wait()
        return await build(*args)

    adapter._build_message_event = slow_attachment

    def pubsub(text):
        envelope = _make_chat_envelope(text=text, msg_name=f"spaces/S/messages/{text}")
        return asyncio.to_thread(adapter._on_pubsub_message, SimpleNamespace(
            data=json.dumps(envelope).encode(), attributes={},
            ack=lambda: answers.update({text: "ack"}), nack=lambda: answers.update({text: "nack"})))

    await pubsub("taken")
    await downloading.wait()
    drain = asyncio.create_task(_drain(adapter))
    await asyncio.sleep(0)
    asyncio.get_running_loop().call_later(0.2, downloaded.set)
    await drain
    await pubsub("late")
    await asyncio.gather(*adapter._background_tasks)

    assert handled == ["taken"] and answers == {"taken": "ack", "late": "nack"}
    with pytest.raises(ParkedRouteRefused):  # answered 503: Google delivers the HTTP event again
        await adapter.dispatch_http_event(_make_chat_envelope(text="http", msg_name="spaces/S/messages/http"))


@pytest.mark.asyncio
async def test_email_already_marked_seen_reaches_the_handler_before_the_drain_withdraws_it(monkeypatch):
    from plugins.platforms.email.adapter import EmailAdapter

    adapter = EmailAdapter(PlatformConfig(enabled=True))
    handled, fetching, fetched = [], threading.Event(), threading.Event()

    def fetch(_gate):  # the server marks a mail seen as it hands it over
        fetching.set()
        fetched.wait(20)
        return [{"subject": "taken"}]

    async def dispatch(mail):
        if adapter._message_handler:
            handled.append(mail["subject"])

    _collect(adapter)
    monkeypatch.setattr(adapter, "_fetch_new_messages", fetch)
    monkeypatch.setattr(adapter, "_dispatch_message", dispatch)
    adapter._running = True
    poll = asyncio.create_task(adapter._poll_loop())
    try:
        assert await asyncio.to_thread(fetching.wait, 20)
        asyncio.get_running_loop().call_later(0.2, fetched.set)
        await _drain(adapter)
        await asyncio.wait([poll], timeout=0.5)  # on main the fetch returns only after the drain
        assert handled == ["taken"]
    finally:
        poll.cancel()


class _Mailbox:
    """The IMAP calls the adapter makes, over one mailbox both gateway processes see."""

    capabilities = ()

    def __init__(self):
        self.unseen = {}

    def __call__(self, *_args, **_kwargs):
        return self

    def __getattr__(self, _name):
        return lambda *_a, **_kw: ("OK", [b""])

    def uid(self, verb, target, what):
        if verb == "search":
            uids = [uid for uid, unseen in self.unseen.items() if unseen or what == "ALL"]
            return "OK", [b" ".join(b"%d" % uid for uid in uids)]
        uid = int(target)
        if what == "(RFC822)":  # fetching the mail marks it seen
            self.unseen[uid] = False
        return "OK", [(b"", b"From: friend@example.com\r\nSubject: mail %d\r\nMessage-ID: <%d@x>\r\n\r\nhi" % (uid, uid))]


@pytest.mark.asyncio
async def test_email_arriving_after_the_drain_is_answered_once_after_the_restart(tmp_path, monkeypatch):
    from plugins.platforms.email.adapter import EmailAdapter

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("EMAIL_ADDRESS", "bot@example.com")
    monkeypatch.setenv("EMAIL_PASSWORD", "pw")
    monkeypatch.setenv("EMAIL_IMAP_HOST", "imap.example.com")
    monkeypatch.setenv("EMAIL_SMTP_HOST", "smtp.example.com")
    mailbox = _Mailbox()
    mailbox.unseen = {1: True}  # unread since before Hermes was set up: never answered
    monkeypatch.setattr(EmailAdapter, "_connect_imap", mailbox)
    monkeypatch.setattr(EmailAdapter, "_probe_smtp", lambda _self: True)
    monkeypatch.setattr(EmailAdapter, "_poll_loop", lambda _self: asyncio.sleep(0))

    async def boot():
        EmailAdapter._seen_uids_snapshot.clear()  # a new process
        adapter = EmailAdapter(PlatformConfig(enabled=True))
        assert await adapter.connect()
        return adapter, [mail["subject"] for mail in adapter._fetch_new_messages(lambda _mail: True)]

    first, answered = await boot()
    assert answered == []
    await _drain(first)
    mailbox.unseen[2] = True
    second, answered = await boot()
    assert answered == ["mail 2"]
    await _drain(second)
    assert (await boot())[1] == []
