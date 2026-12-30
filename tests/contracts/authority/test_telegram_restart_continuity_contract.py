"""A Telegram chat's admissions across a gateway restart, on every backend.

A store contract with Telegram-shaped identity: the cases admit under ``messaging:<route identity>`` with the update's
``message_id`` as the request id, the keys ``gateway/session_authority.py::_admit_native`` uses, but no adapter or
delivery code runs. After a restart Telegram redelivers every update whose offset the dead process never confirmed;
the restart here is what the gateway does at boot: a new authority epoch and ``admissions.recover``
(``initialize_session_authority``). The cases pin the durable identity those redeliveries meet: an answered or stopped
message replays its settled admission instead of starting a second turn, and only the chat whose turn was lost pauses.
"""

from __future__ import annotations

import json

import pytest

from persistence import AuthorityEpoch, ProfileScope, SessionId, UnknownExecution
from persistence.authority.admissions import AdmissionOutcome, AdmissionStatus
from persistence.conversation.sessions import NewSession
from tests.contracts.conftest import require_capability

ANSWERED, STOPPED, LOST, UNRELATED = (SessionId(f"tg-{name}") for name in ("answered", "stopped", "lost", "unrelated"))


def _principal(chat_id: str) -> str:
    return "messaging:" + json.dumps(["default", "telegram", chat_id, None, "4242"], separators=(",", ":"))


def _boot(backend, scope: ProfileScope) -> AuthorityEpoch:
    """A gateway boot: a new owner epoch, then recovery of whatever the previous owner left started."""
    store = backend.open(scope)
    epoch = AuthorityEpoch(store.runtime.begin_epoch(instance_id="telegram-gateway"))
    store.admissions.recover(epoch=epoch)
    return epoch


def _deliver(backend, scope, epoch, session_id: SessionId, message_id: str, text: str = "hello"):
    """One Telegram update, admitted the way the adapter's native admission keys it."""
    return backend.open(scope).admissions.admit(
        epoch=epoch, principal_id=_principal(session_id), session_id=session_id, request_id=message_id,
        payload={"input": text, "telegram_message_id": message_id})


def _first_boot(backend, scope):
    store = backend.open(scope)
    for session_id in (ANSWERED, STOPPED, LOST, UNRELATED):
        store.sessions.create(NewSession(session_id=session_id, source="telegram"))
    epoch = _boot(backend, scope)
    rows = {}
    for session_id, message_id, outcome in ((ANSWERED, "101", AdmissionOutcome.COMPLETED),
                                            (STOPPED, "201", AdmissionOutcome.INTERRUPTED), (LOST, "301", None)):
        rows[session_id], created = _deliver(backend, scope, epoch, session_id, message_id)
        assert created
        claimed = store.admissions.claim(epoch=epoch, session_id=session_id)
        assert claimed is not None and claimed is not False
        if outcome is not None:  # the reply was sent / the person's /stop settled it; LOST dies mid-turn
            store.admissions.settle(epoch=epoch, admission_id=claimed.admission_id, generation=claimed.generation,
                                    outcome=outcome)
    return rows


def _assert_redelivery_after_restart(backend, scope, rows, epoch):
    store = backend.open(scope)
    for session_id, message_id, status, outcome in ((ANSWERED, "101", AdmissionStatus.TERMINAL, "completed"),
                                                    (STOPPED, "201", AdmissionStatus.TERMINAL, "interrupted"),
                                                    (LOST, "301", AdmissionStatus.UNKNOWN, None)):
        replayed, created = _deliver(backend, scope, epoch, session_id, message_id)
        # The redelivered update is the same admission, so it starts no second turn.
        assert not created and replayed.admission_id == rows[session_id].admission_id
        assert (replayed.status, replayed.outcome) == (status, outcome)
    for session_id in (ANSWERED, STOPPED):
        assert store.admissions.claim(epoch=epoch, session_id=session_id) is None  # nothing left to run
    # Only the chat whose turn was lost pauses: its next message queues behind the unknown turn.
    queued, created = _deliver(backend, scope, epoch, LOST, "302", "are you there?")
    assert created and queued.status == AdmissionStatus.QUEUED
    with pytest.raises(UnknownExecution):
        store.admissions.claim(epoch=epoch, session_id=LOST)
    # An unrelated chat carries on.
    fresh, created = _deliver(backend, scope, epoch, UNRELATED, "401")
    claimed = store.admissions.claim(epoch=epoch, session_id=UNRELATED)
    assert created and claimed is not None and claimed is not False and claimed.admission_id == fresh.admission_id


def test_telegram_redelivery_after_a_restart_meets_the_durable_admission(backend, scope_a):
    require_capability(backend, "durable_admissions")
    rows = _first_boot(backend, scope_a)
    _assert_redelivery_after_restart(backend, scope_a, rows, _boot(backend, scope_a))


def test_telegram_redelivery_after_a_process_restart_meets_the_durable_admission(backend, scope_a):
    require_capability(backend, "durable_admissions")
    require_capability(backend, "reopen_durability")
    rows = _first_boot(backend, scope_a)
    backend.reopen()  # the process is gone: only what the store kept survives
    _assert_redelivery_after_restart(backend, scope_a, rows, _boot(backend, scope_a))
