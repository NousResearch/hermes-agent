"""A messaging follow-up past the FIFO cap gets a plain queue_full notice, not a turn error (N62)."""
import asyncio
import logging

import pytest

from gateway.platforms.event import MessageEvent
from gateway.session_contract import Submission
from gateway.session_ingress import admit_message
from persistence.authority.vocabulary import ADMISSION_QUEUE_MAX
from persistence.core.errors import AuthorityRefusal
from tests.gateway.test_session_authority_cancel_settlement import ACTOR, REF, _authority, _submit


@pytest.mark.asyncio
async def test_messaging_overflow_is_answered_with_a_queue_full_notice(tmp_path, monkeypatch):
    db, authority = _authority(tmp_path, monkeypatch)
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)  # the running turn never drains

    async def admit_native(event):
        return await authority.submit(ACTOR, Submission(event.text, REF, {'text': event.text}, 'queue'))
    monkeypatch.setattr(authority, 'admit_native', admit_native)
    with db:
        for n in range(ADMISSION_QUEUE_MAX):
            await _submit(authority, f'r{n}')
        reply = await admit_message(authority, MessageEvent(text='overflow', source=authority.sessions['s'].source))
        assert reply is not None and 'Too many messages' in reply, reply
        assert len(authority.persistence.admissions.list(session_id='s')) == ADMISSION_QUEUE_MAX


@pytest.mark.asyncio
async def test_messaging_overflow_wakes_idle_full_fifo_and_drains(tmp_path, monkeypatch, caplog):
    from gateway import session_finite

    db, authority = _authority(tmp_path, monkeypatch)
    executed = []

    async def execute(auth, ref, row):
        executed.append(row['payload']['text'])
        return f"reply:{row['payload']['text']}"
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)

    async def admit_native(event):
        return await authority.submit(ACTOR, Submission(event.text, REF, {'text': event.text}, 'queue'))
    monkeypatch.setattr(authority, 'admit_native', admit_native)

    with db:
        # Seed a saturated 32/32 FIFO with no running drain (idle / post-pause / post-restart).
        for n in range(ADMISSION_QUEUE_MAX):
            authority.persistence.admissions.admit(
                epoch=authority.epoch, principal_id=ACTOR.subject, session_id='s',
                request_id=f'r{n}', payload={'text': f'r{n}'},
            )
        assert authority.sessions['s'].task is None

        with caplog.at_level(logging.WARNING, logger='persistence.sqlite.authority._admission_store'):
            reply = await admit_message(authority, MessageEvent(text='overflow', source=authority.sessions['s'].source))
        assert reply is not None and 'Too many messages' in reply
        assert authority.sessions['s'].task is not None
        assert any('queue_full' in rec.message and 's' in rec.message for rec in caplog.records)
        await asyncio.wait_for(authority.sessions['s'].task, 5)
        assert executed == [f'r{n}' for n in range(ADMISSION_QUEUE_MAX)]
        assert authority.persistence.admissions.list(session_id='s') == []

        # Once drained, new messaging input succeeds instead of refusing queue_full forever.
        after = await admit_message(authority, MessageEvent(text='after-drain', source=authority.sessions['s'].source))
        assert after == 'reply:after-drain'


@pytest.mark.asyncio
@pytest.mark.parametrize('attr', ['retiring', 'draining'])
async def test_messaging_overflow_does_not_wake_drain_while_stopping(tmp_path, monkeypatch, attr):
    db, authority = _authority(tmp_path, monkeypatch)
    scheduled = []
    monkeypatch.setattr(authority, '_schedule', scheduled.append)

    async def refuse_full(_event):
        raise AuthorityRefusal('queue_full')
    monkeypatch.setattr(authority, 'admit_native', refuse_full)

    if attr == 'retiring':
        authority.retiring = True
    else:
        authority.runner._draining = True

    with db:
        reply = await admit_message(authority, MessageEvent(text='overflow', source=authority.sessions['s'].source))
        assert reply is not None and 'Too many messages' in reply
        assert scheduled == []


@pytest.mark.asyncio
async def test_messaging_overflow_resolves_session_store_logical_owner(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from gateway.config import Platform
    from gateway.session import SessionSource

    db, authority = _authority(tmp_path, monkeypatch)
    scheduled = []
    monkeypatch.setattr(authority, '_schedule', scheduled.append)
    monkeypatch.setattr(authority, 'logical_owner', lambda sid: 's' if sid == 's-tip' else sid)
    authority.runner.session_store = SimpleNamespace(
        _generate_session_key=lambda src: 'route:chat-1',
        lookup_by_session_key=lambda key: SimpleNamespace(session_id='s-tip') if key == 'route:chat-1' else None,
    )

    async def refuse_full(_event):
        raise AuthorityRefusal('queue_full')
    monkeypatch.setattr(authority, 'admit_native', refuse_full)

    with db:
        # Distinct source object: resolution must go through session_store + logical_owner.
        source = SessionSource(platform=Platform.DISCORD, chat_id='chat-1')
        reply = await admit_message(authority, MessageEvent(text='overflow', source=source))
        assert reply is not None and 'Too many messages' in reply
        assert scheduled == [REF]
