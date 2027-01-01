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
        self.refuse_at = None
        self.rejected, self.bodies = set(), []

    def uid(self, verb, target, what, *args):
        if verb == "store":
            self.unseen[int(target)] = False
            return "OK", []

        if what == "(INTERNALDATE)":
            return "OK", [f"1 (UID {uid} INTERNALDATE {Time2Internaldate(time.time() - self.age.get(int(uid), 0))})".encode()
                          for uid in target.split(",")]
        if verb == "fetch" and int(target) in self.refused and (self.refuse_at is None or what == self.refuse_at):
            return "NO", [None]
        if what == "(RFC822)":
            self.bodies.append(int(target))
        status, data = super().uid(verb, target, what)
        if verb == "fetch":
            verdict = b"fail" if int(target) in self.rejected else b"pass"
            stamps = (b"Authentication-Results: mx.test; dmarc=none\r\n" if self.refuse_at else b"")
            stamps += b"Authentication-Results: mx.test; dkim=" + verdict + b" header.d=example.com\r\n"
            data = [(key, stamps + raw) for key, raw in data]
        return status, data


@pytest.fixture
def run(tmp_path, monkeypatch):
    """One gateway process: connect, one real inbox check, then killed without a drain. Returns what it answered."""
    for key, value in {"HERMES_HOME": str(tmp_path), "EMAIL_ADDRESS": "bot@example.com", "EMAIL_PASSWORD": "pw",
                       "EMAIL_IMAP_HOST": "imap.example.com", "EMAIL_SMTP_HOST": "smtp.example.com"}.items():
        monkeypatch.setenv(key, value)
    mailbox = _DatedMailbox()
    monkeypatch.setattr(EmailAdapter, "_connect_imap", mailbox)
    monkeypatch.setattr(EmailAdapter, "_probe_smtp", lambda _self: True)
    monkeypatch.setenv("EMAIL_ALLOWED_USERS", "friend@example.com")
    monkeypatch.setenv("EMAIL_AUTHSERV_ID", "mx.test")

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
        extra = {"authserv_id": "mx.test", "split_authserv_ids": ["mx.test"]} if mailbox.refuse_at else {}
        adapter = EmailAdapter(PlatformConfig(enabled=True, extra=extra))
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


@pytest.mark.parametrize("refused", ["default", "selected", "ordered", "body"])
def test_a_refused_fetch_is_retried_after_a_crash(run, refused):
    from plugins.platforms.email.adapter import _PREAUTH_FETCH, _SPLIT_PREAUTH_FETCH

    mailbox, start = run
    mailbox.refuse_at = {"default": None, "selected": _PREAUTH_FETCH, "ordered": _SPLIT_PREAUTH_FETCH, "body": "(RFC822)"}[refused]
    assert start() == []
    mailbox.unseen |= {1: True, 2: True}
    mailbox.refused = {1}
    assert start() == ["mail 2"]
    assert start() == []  # still refused: not forgotten by this run either
    mailbox.refused = set()
    assert start() == ["mail 1"]
    assert start() == []


def test_retry_rechecks_sender_before_downloading_body(run):
    from plugins.platforms.email.adapter import _SPLIT_PREAUTH_FETCH

    mailbox, start = run
    mailbox.refuse_at = _SPLIT_PREAUTH_FETCH
    assert start() == []
    mailbox.unseen |= {1: True, 2: True}
    mailbox.refused = {1}
    mailbox.rejected = {1}
    assert start() == ["mail 2"]
    mailbox.refused.clear()
    assert start() == []
    assert not mailbox.unseen[1]
    assert start() == []
    assert mailbox.bodies == [2]


def test_checkpoint_drops_completed_retries_before_seen_cache_eviction(run):
    mailbox, start = run
    assert start() == []
    mailbox.unseen.update({1: True, 2: True, 3: True})
    mailbox.refused = {1, 2, 3}
    assert start() == []

    # The first two retries finish before the batch evicts them from the seen cache.
    # The third is still waiting and must survive the same checkpoint.
    mailbox.refused = {3}
    mailbox.rejected = {2}
    mailbox.unseen.update(dict.fromkeys(range(4, 2004), True))
    answered = start()
    assert len(answered) == 2001 and answered[0] == "mail 1"
    assert not mailbox.unseen[2] and 2 not in mailbox.bodies
    assert EmailAdapter(PlatformConfig(enabled=True))._last_mark() == (2003, [3])
    mailbox.refused.clear()
    assert start() == ["mail 3"]
    assert start() == []
