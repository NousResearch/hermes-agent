"""Mail that arrives while the gateway is down after a crash is answered at the next start, once."""
import asyncio
import time
from imaplib import Time2Internaldate

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.email.adapter import EmailAdapter
from tests.gateway.test_drain_stops_inbound_first import _Mailbox

HOUR = 3600


class _DatedMailbox(_Mailbox):
    def __init__(self):
        super().__init__()
        self.age, self.refused = {}, set()

    def uid(self, verb, target, what):
        if what == "(INTERNALDATE)":
            return "OK", [f"1 (UID {uid} INTERNALDATE {Time2Internaldate(time.time() - self.age.get(int(uid), 0))})".encode()
                          for uid in target.split(",")]
        if verb == "fetch" and int(target) in self.refused:
            return "NO", [None]
        return super().uid(verb, target, what)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """One gateway process: connect, one real inbox check, then killed without a drain. Returns what it answered."""
    for key, value in {"HERMES_HOME": str(tmp_path), "EMAIL_ADDRESS": "bot@example.com", "EMAIL_PASSWORD": "pw",
                       "EMAIL_IMAP_HOST": "imap.example.com", "EMAIL_SMTP_HOST": "smtp.example.com"}.items():
        monkeypatch.setenv(key, value)
    mailbox = _DatedMailbox()
    monkeypatch.setattr(EmailAdapter, "_connect_imap", mailbox)
    monkeypatch.setattr(EmailAdapter, "_probe_smtp", lambda _self: True)
    monkeypatch.setattr(EmailAdapter, "_sender_accepted", lambda *_args: True)

    async def process(checks=1):
        answered, idle, left = [], asyncio.Event(), [checks]

        async def dispatch(_self, mail):
            answered.append(mail["subject"])

        async def between_checks(_seconds, _sleep=asyncio.sleep):
            left[0] -= 1
            if left[0] <= 0:
                idle.set()
                await asyncio.Event().wait()
            await _sleep(0)

        monkeypatch.setattr(EmailAdapter, "_dispatch_message", dispatch)
        EmailAdapter._seen_uids_snapshot.clear()  # a new process
        adapter = EmailAdapter(PlatformConfig(enabled=True))
        if not checks:
            assert await adapter.connect()
            adapter._poll_task.cancel()
            return answered
        with monkeypatch.context() as patched:
            patched.setattr("plugins.platforms.email.adapter.asyncio.sleep", between_checks)
            assert await adapter.connect()
            await asyncio.wait_for(idle.wait(), 20)
            adapter._poll_task.cancel()
        return answered

    return mailbox, lambda checks=1: asyncio.run(process(checks))


def test_mail_from_a_crash_is_answered_once_and_only_from_the_last_day(run):
    mailbox, start = run
    mailbox.unseen[1] = True  # there before Hermes: never answered
    assert start() == []
    mailbox.unseen |= {2: True, 3: True}
    mailbox.age = {2: 30 * HOUR, 3: HOUR}
    assert start(checks=0) == []  # killed again before its first check: the position survives
    assert start(checks=2) == ["mail 3"]
    assert start() == []


def test_a_refused_fetch_is_retried_after_a_crash(run):
    mailbox, start = run
    assert start() == []
    mailbox.unseen |= {1: True, 2: True}
    mailbox.refused = {1}
    assert start() == ["mail 2"]
    assert start() == []  # still refused: not forgotten by this run either
    mailbox.refused = set()
    assert start() == ["mail 1"]
    assert start() == []
