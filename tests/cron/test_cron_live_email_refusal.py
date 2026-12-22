"""A cron send that both Email lanes failed before handing the message to SMTP reached nobody.

The REAL Email adapter's live send and the REAL registered standalone sender both fail at connect
or login, before any message is given to the server. Cron must count the target as provably unsent
(``sent_nothing``) so awareness hands the alert over again instead of dropping it. A failure once
the message was handed to the server stays possibly delivered and is never replayed.
"""
import asyncio
import smtplib
import sys
import threading

import pytest

import cron.scheduler_delivery as sd
from gateway.config import GatewayConfig, Platform, PlatformConfig
from plugins.platforms.email.adapter import EmailAdapter


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(sd, "_maybe_mirror_cron_delivery", lambda *a, **k: None)
    for key, value in {"EMAIL_ADDRESS": "hermes@test.example", "EMAIL_PASSWORD": "secret",
                       "EMAIL_SMTP_HOST": "smtp.test.example", "EMAIL_SMTP_PORT": "587"}.items():
        monkeypatch.setenv(key, value)


@pytest.fixture
def loop():
    lp = asyncio.new_event_loop()
    threading.Thread(target=lp.run_forever, daemon=True).start()
    yield lp
    lp.call_soon_threadsafe(lp.stop)


class _Server:
    def __init__(self, fail_at, error, sent):
        self.fail_at, self.error, self.sent = fail_at, error, sent

    def login(self, *a):
        if self.fail_at == "login":
            raise self.error

    def send_message(self, msg):
        self.sent.append(msg.get_payload(decode=True).decode() if not msg.is_multipart() else "multipart")
        if self.fail_at == "send":
            raise self.error

    def quit(self):
        pass

    close = quit


def _smtp_fails(monkeypatch, fail_at, error):
    """Both lanes' SMTP opens fail at ``fail_at`` (connect, login or send); returns the opens made."""
    from gateway.outbound.senders import _plugin_standalone_sender

    opens, sent = [], []

    def open_smtp(*a, **k):
        opens.append(a[0])
        if fail_at == "connect":
            raise error
        return _Server(fail_at, error, sent)

    for mod in {sys.modules[EmailAdapter.__module__], sys.modules[_plugin_standalone_sender("email")[0].__module__]}:
        monkeypatch.setattr(mod, "_open_smtp", open_smtp)
    return opens


def _target(loop):
    adapter = EmailAdapter(PlatformConfig(enabled=True))

    class Transport:
        is_relay = False

        def __init__(self):
            self.adapter = adapter

        async def send(self, platform, chat_id, content, metadata=None):
            return await adapter.send(chat_id, content, metadata=metadata)

    fields = {n: None for n in sd._TargetDelivery.__dataclass_fields__}
    fields.update(job={"id": "job-1"}, platform=Platform.EMAIL, platform_name="email", chat_id="me@test.example",
                  thread_id=None, transport=Transport(), config=GatewayConfig(), loop=loop, target_adapters={},
                  mirror_text="", origin={}, live_adapter_ready=True,
                  pconfig=type("P", (), {"token": None, "extra": {"address": "hermes@test.example",
                                                                  "smtp_host": "smtp.test.example"}})())
    return sd._TargetDelivery(**fields)


def _deliver(t, content):
    te, de = [], []
    landed = sd._deliver_via_live_adapter(t, content, [], target_errors=te, delivery_errors=de,
                                          unverified_targets=[])
    return landed or sd._deliver_standalone(t, content, [], te, de)


@pytest.mark.parametrize("fail_at,error,unsent", [
    ("connect", ConnectionRefusedError(), True),
    ("connect", TimeoutError(), True),  # connect timeout: no session, so no message was handed over
    ("login", smtplib.SMTPAuthenticationError(535, b"bad credentials"), True),
    ("send", smtplib.SMTPServerDisconnected("lost during DATA"), False),
    ("send", TimeoutError(), False),
])
def test_both_lanes_failing_before_handoff_is_provably_unsent(monkeypatch, loop, fail_at, error, unsent):
    opens = _smtp_fails(monkeypatch, fail_at, error)
    t = _target(loop)
    assert not _deliver(t, "the alert")
    assert len(opens) >= 2  # the live lane and the standalone lane both really tried SMTP
    assert sd.sent_nothing(t) is unsent


def test_live_receipt_marks_only_pre_handoff_failures(monkeypatch):
    adapter = EmailAdapter(PlatformConfig(enabled=True))
    _smtp_fails(monkeypatch, "login", smtplib.SMTPAuthenticationError(535, b"no"))
    refused = asyncio.run(adapter.send("me@test.example", "x"))
    _smtp_fails(monkeypatch, "send", smtplib.SMTPServerDisconnected("gone"))
    lost = asyncio.run(adapter.send("me@test.example", "x"))
    assert (refused.success, refused.raw_response, refused.retryable) == (False, {"delivery": "none"}, False)
    assert (lost.success, lost.raw_response, lost.retryable) == (False, None, False)


def test_unconfigured_standalone_send_is_provably_unsent(monkeypatch):
    from gateway.outbound.senders import _plugin_standalone_sender
    from gateway.platforms._shared import NONE, delivery_state

    monkeypatch.delenv("EMAIL_PASSWORD")
    sender = _plugin_standalone_sender("email")[0]
    result = asyncio.run(sender(type("P", (), {"extra": {}})(), "me@test.example", "the alert"))
    assert result.get("error") and delivery_state(result) == NONE
