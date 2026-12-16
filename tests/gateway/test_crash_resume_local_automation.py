"""The incident behind boot auto-resume: a Desktop chat whose in-flight turn was an async delegation's
completion (an unattended ``local_automation_v1`` admission) when the gateway got SIGTERM.

The drain cap interrupted the agent (``interrupt_message='Gateway shutting down'``). On 1.0.4 that turn
settled terminal/interrupted and never ran again. Now ``left_for_boot_resume`` leaves it ``started``,
the next owner's boot recovery fences it ``unknown`` and ``resume_recovered_lost_turns`` requeues it with
``crash_resume_v1`` in its own FIFO place BEFORE ``settle_recovered_unattended`` (which would settle an
unattended ``unknown`` row interrupted) sees it. The dead attempt's own rows are found by the turn's
identity: an automation turn stores its user row under the producer identity (``restore_local_automation``),
not its admission id, and the interrupted agent closes its turn with a partial reply marked
``finish_reason='interrupted'``, which is not the turn's answer. Real ``SessionStore`` SQLite, two real
owner epochs.
"""
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.run import _INTERRUPT_REASON_GATEWAY_SHUTDOWN
from gateway.session import SessionSource, SessionStore
from gateway.session_authority import LiveSession, admission_row, initialize_session_authority
from gateway.session_crash_resume import (
    crash_resume_message, crash_resume_scope, left_for_boot_resume, resumed_request_stored, turn_ids,
)
from tests.fixtures.storage_seed import seed_messages, seed_session

CHAT = 'local-5f0c'  # a Desktop chat: session id == chat id
IDENTITY = '["async_delegation","deleg_31a89963",""]'
PRINCIPAL = f'automation:agent:main:local:dm:{CHAT}'
TEXT = 'The delegated task finished: 3 files changed.'
PAYLOAD = {'text': TEXT, 'local_automation_v1': {
    'identity': IDENTITY, 'owner': CHAT, 'route': f'agent:main:local:dm:{CHAT}', 'target': CHAT,
    'resumes_parent': True}}


def _runner(tmp_path, monkeypatch, config=''):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    (tmp_path / 'config.yaml').write_text(config)
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())

    async def answer(event):
        raise AssertionError('no turn runs in these boot-recovery tests')

    runner = SimpleNamespace(_session_db=store.persistence, session_store=store, _draining=False,
                             _handle_message=answer, _adapter_for_source=lambda source: None)
    return store, runner


async def _sigterm_mid_delegation_turn(tmp_path, monkeypatch, tail, config=''):
    """Owner 1 runs the delegation-completion turn (a person's message queued behind it); the gateway
    gets SIGTERM and the shutdown interrupt reaches the turn's settlement; owner 2 boots on the store."""
    store, runner = _runner(tmp_path, monkeypatch, config)
    db = store.persistence
    source = SessionSource(platform=Platform.LOCAL, chat_id=CHAT)
    seed_session(db, CHAT, 'desktop')
    first = await initialize_session_authority(runner, profile_id='p', instance_id='owner-1')
    first.sessions[CHAT] = LiveSession(source, CHAT)
    first._schedule = lambda ref: None
    head, _created = db.admissions.admit(epoch=first.epoch, principal_id=PRINCIPAL, session_id=CHAT,
                                         request_id=IDENTITY, payload=PAYLOAD)
    follower, _created = db.admissions.admit(epoch=first.epoch, principal_id='uid:human', session_id=CHAT,
                                             request_id='follower', payload={'text': 'FOLLOWER'})
    claimed = db.admissions.claim(epoch=first.epoch, session_id=CHAT)
    assert claimed.admission_id == head.admission_id
    # The dead attempt's rows: its request (stored under the producer identity) and how it ended.
    seed_messages(db, CHAT, {'role': 'user', 'content': TEXT, 'platform_message_id': IDENTITY}, *tail)
    captured = {'result': {'interrupted': True, 'interrupt_message': _INTERRUPT_REASON_GATEWAY_SHUTDOWN}}
    left = left_for_boot_resume(first, admission_row(claimed), captured)
    if not left:  # 1.0.4 / switch off: the shutdown settles it
        db.admissions.settle(epoch=first.epoch, admission_id=claimed.admission_id,
                             generation=claimed.generation, outcome='interrupted', result=None)
    second = await initialize_session_authority(runner, profile_id='p', instance_id='owner-2')
    return store, second, head.admission_id, follower.admission_id, left


def _row(db, admission_id):
    return admission_row(db.admissions.get(admission_id=admission_id))


INTERRUPTED_PARTIAL = {'role': 'assistant', 'content': 'Reviewing the changed fi', 'finish_reason': 'interrupted',
                       'display_metadata': {'interrupted': True}}
INTERRUPT_BANNER = [
    {'role': 'assistant', 'content': '', 'tool_calls': [
        {'id': 'c1', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{}'}}]},
    {'role': 'tool', 'content': 'ok', 'tool_call_id': 'c1'},
    {'role': 'assistant', 'content': 'Operation interrupted: waiting for model response (2.0s elapsed).',
     'finish_reason': 'interrupted'}]


@pytest.mark.asyncio
@pytest.mark.parametrize('tail', [[], [INTERRUPTED_PARTIAL], INTERRUPT_BANNER],
                         ids=['request_only', 'interrupted_partial_reply', 'interrupt_banner_after_tool'])
async def test_sigterm_interrupted_delegation_turn_resumes_on_the_next_boot(tmp_path, monkeypatch, tail):
    store, second, head, follower, left = await _sigterm_mid_delegation_turn(tmp_path, monkeypatch, tail)
    db = second.persistence
    try:
        assert left is True, 'the shutdown leaves the unattended turn started for the boot resume'
        row = _row(db, head)
        # Requeued by the resume pass, not settled by the unattended pass that runs after it.
        assert (row['status'], row['outcome']) == ('queued', None)
        assert row['payload']['crash_resume_v1'] == {'attempt': 1, 'stored': True}
        assert row['principal_id'] == PRINCIPAL and row['payload']['local_automation_v1'] == PAYLOAD['local_automation_v1']
        # It runs first, once; the person's message queued behind it runs after it.
        claimed = db.admissions.claim(epoch=second.epoch, session_id=CHAT)
        assert claimed.admission_id == head
        assert _row(db, follower)['status'] == 'queued'
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_stored_final_reply_is_not_regenerated_and_the_row_settles(tmp_path, monkeypatch):
    """The dead attempt finished its answer (only the commit was lost): answering again would reply
    twice, so it is not resumed; as an unattended row it then settles interrupted and the FIFO moves on."""
    tail = [{'role': 'assistant', 'content': 'All three files look right.'}]
    store, second, head, follower, _left = await _sigterm_mid_delegation_turn(tmp_path, monkeypatch, tail)
    db = second.persistence
    try:
        row = _row(db, head)
        assert (row['status'], row['outcome']) == ('terminal', 'interrupted')
        assert db.admissions.claim(epoch=second.epoch, session_id=CHAT).admission_id == follower
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_with_auto_resume_off_the_shutdown_settles_it_as_before(tmp_path, monkeypatch):
    store, second, head, _follower, left = await _sigterm_mid_delegation_turn(
        tmp_path, monkeypatch, [INTERRUPTED_PARTIAL], config='gateway:\n  auto_resume_interrupted: false\n')
    try:
        assert left is False
        row = _row(second.persistence, head)
        assert (row['status'], row['outcome']) == ('terminal', 'interrupted')
        assert 'crash_resume_v1' not in row['payload']
    finally:
        store.close_all_db_handles()


def test_the_resumed_automation_turn_gets_the_note_not_its_request_twice():
    """The recovery turn finds the dead attempt's request by the automation identity, so the model gets
    the recovery note and the stored row is a resume notice, not a second copy of the delegation result."""
    assert IDENTITY in turn_ids('adm-1', PAYLOAD)
    history = [{'role': 'user', 'content': TEXT, 'message_id': IDENTITY}, INTERRUPTED_PARTIAL]
    with crash_resume_scope(dict(PAYLOAD, crash_resume_v1={'attempt': 1, 'stored': True}), 'adm-1'):
        assert resumed_request_stored(history)
        model, stored, kind = crash_resume_message(None, TEXT, interactive=False, history=history)
    assert model.startswith('[System note: The previous turn was interrupted')
    assert (stored, kind) == (model, 'auto_continue')
