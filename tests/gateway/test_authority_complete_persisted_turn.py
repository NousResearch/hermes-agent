"""The session authority's message.complete carries the turn's committed row receipt and precedes
the idle session.info.

The TUI gateway's own turns publish ``persisted_turn`` (the stored row ids of the turn); the
Desktop binds the streamed reply to its stored row with it, so a transcript read that races the
completion never paints the reply twice. Turns the session authority runs through TurnRunner must
publish the same receipt.
"""
import asyncio
from types import SimpleNamespace

import pytest
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_contract import SessionActor, SessionRef, Submission
from persistence.conversation.messages import ConversationRequest
from run_agent import AIAgent

ACTOR = SessionActor('human', 'owned', frozenset({'session:submit', 'session:control'}), 'cli')
REF = SessionRef('owned', 's')


def _flushing_agent(db, session_id):
    """Agent shell owning the real per-turn flush that stamps ``_row_id`` on live dicts."""
    agent = SimpleNamespace(
        _session_db=db, persistence=db, _session_db_created=True, _persist_disabled=False, session_id=session_id,
        _session_persist_lock=None, _flushed_db_message_ids=set(), _flushed_db_message_session_id=None,
        _last_flushed_db_idx=0, _persist_user_message_idx=None, _persist_user_message_override=None,
        _persist_user_message_timestamp=None, _pending_cli_user_message=None,
        context_compressor=SimpleNamespace(compression_count=0))
    agent._ensure_db_session = lambda: None
    agent._flush_messages_to_session_db = AIAgent._flush_messages_to_session_db.__get__(agent, AIAgent)
    agent._flush_messages_to_session_db_unlocked = AIAgent._flush_messages_to_session_db_unlocked.__get__(agent, AIAgent)
    return agent


def _tool_turn(db, session_id):
    """One earlier turn already stored, then a tool turn the agent runs and flushes itself."""
    seed_messages(db, session_id, {'role': 'user', 'content': 'earlier'}, {'role': 'assistant', 'content': 'before'})
    history = [{'role': 'user', 'content': 'earlier'}, {'role': 'assistant', 'content': 'before'}]
    agent = _flushing_agent(db, session_id)
    call = {'id': 'c1', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{}'}}
    messages = list(history) + [
        {'role': 'user', 'content': 'b'},
        {'role': 'assistant', 'content': 'checking', 'tool_calls': [call]},
        {'role': 'tool', 'tool_call_id': 'c1', 'content': 'ok'},
        {'role': 'assistant', 'content': 'finished while away'}]
    agent._persist_user_message_idx = len(history)
    agent._flush_messages_to_session_db(messages, history)
    rows = conversation(db, session_id, ConversationRequest(include_row_ids=True))
    return agent, history, messages, [row['_row_id'] for row in rows[-4:]]


def test_turn_runner_result_carries_the_committed_turn_receipt(tmp_path):
    from gateway.run_turn_runner import _persisted_turn
    db = storage_handle(tmp_path)
    seed_session(db, 's', 'test')
    agent, history, messages, row_ids = _tool_turn(db, 's')
    result = {'final_response': 'finished while away', 'messages': messages}

    assert _persisted_turn(agent, history, result, 0) == {
        'row_ids': row_ids, 'complete': True, 'user_row_id': row_ids[0], 'final_assistant_row_id': row_ids[-1],
        'user_row_ids': [row_ids[0]]}
    # A compaction during the turn can drop streamed rows: the receipt no longer vouches for all of it.
    assert _persisted_turn(agent, history, result, 1)['complete'] is False


def test_steered_turn_receipt_names_every_user_row_in_order(tmp_path):
    """A steer/redirect adds a second user row, so the turn is never `complete`; the receipt still
    names each committed user row so the client can bind every optimistic bubble it painted."""
    from gateway.run_turn_runner import _persisted_turn
    db = storage_handle(tmp_path)
    seed_session(db, 's', 'test')
    agent = _flushing_agent(db, 's')
    messages = [{'role': 'user', 'content': 'slow one'}, {'role': 'assistant', 'content': 'partial'},
                {'role': 'user', 'content': 'change course'}, {'role': 'assistant', 'content': 'steered reply'}]
    agent._persist_user_message_idx = 0
    agent._flush_messages_to_session_db(messages, [])
    row_ids = [row['_row_id'] for row in conversation(db, 's', ConversationRequest(include_row_ids=True))]
    receipt = _persisted_turn(agent, [], {'final_response': 'steered reply', 'messages': messages}, 0)

    assert receipt['complete'] is False
    assert receipt['user_row_ids'] == [row_ids[0], row_ids[2]]
    # An uncommitted steer row would shift every later pairing: publish no list at all.
    messages.insert(3, {'role': 'user', 'content': 'not flushed'})
    assert 'user_row_ids' not in _persisted_turn(agent, [], {'final_response': 'steered reply', 'messages': messages}, 0)


def test_receipt_still_names_the_final_row_when_the_stored_body_was_scrubbed(tmp_path):
    """A masked value in the stored row must not cost the turn its final-row id.

    The storage-boundary scrub may mask a value in the stored copy of the reply while the
    delivered copy keeps the original text. A strict byte comparison then dropped the
    final-row id, and the client could not fold its streamed bubble into the stored row —
    the reply was painted twice. The receipt must still name the row.
    """
    from gateway.run_turn_runner import _persisted_turn
    db = storage_handle(tmp_path)
    seed_session(db, 's', 'test')
    agent = _flushing_agent(db, 's')
    delivered = 'the key is ' + 'sk-' + 'abcdef123456' + ', that is all'
    stored = 'the key is ***, that is all'
    messages = [{'role': 'user', 'content': 'b'},
                {'role': 'assistant', 'content': stored}]
    agent._persist_user_message_idx = 0
    agent._flush_messages_to_session_db(messages, [])
    row_ids = [row['_row_id'] for row in conversation(db, 's', ConversationRequest(include_row_ids=True))]

    receipt = _persisted_turn(agent, [], {'final_response': delivered, 'messages': messages}, 0)

    assert receipt['final_assistant_row_id'] == row_ids[-1]
    assert receipt['complete'] is True


def test_receipt_still_names_the_final_row_when_the_chat_path_dropped_reasoning_and_whitespace(
        tmp_path, monkeypatch):
    """The comparison must accept the visible-text form the chat path stores.

    The two storage boundaries normalise differently: ``build_assistant_message`` stores
    ``redact_assistant_reply(_strip_think_blocks(content).strip())`` while the codex
    boundary stores ``redact_assistant_reply(content)`` as written. Comparing raw bytes
    only matched the codex form, so a reply carrying reasoning — or merely a trailing
    newline, which is the common case — lost its final-row id and the client repainted it.
    """
    import hermes_cli.config as config_module
    from agent.redact_phone_policy import redact_assistant_reply
    from agent.persisted_turn_receipt import _visible_text
    from gateway.run_turn_runner import _persisted_turn

    monkeypatch.setattr(config_module, 'load_config_readonly',
                        lambda: {'security': {'redact_phone_numbers': True}})
    db = storage_handle(tmp_path)
    seed_session(db, 's', 'test')
    agent = _flushing_agent(db, 's')
    think = '<' + 'think' + '>inner</' + 'think' + '>'
    delivered = think + '\n  ' + 'the key is ' + 'sk-' + 'abcdef123456' + ' done  '
    stored = redact_assistant_reply(_visible_text(delivered))
    assert stored != delivered, 'the chat path must differ from the delivered copy here'
    messages = [{'role': 'user', 'content': 'b'},
                {'role': 'assistant', 'content': stored}]
    agent._persist_user_message_idx = 0
    agent._flush_messages_to_session_db(messages, [])
    row_ids = [row['_row_id'] for row in conversation(db, 's', ConversationRequest(include_row_ids=True))]

    receipt = _persisted_turn(agent, [], {'final_response': delivered, 'messages': messages}, 0)

    assert receipt['final_assistant_row_id'] == row_ids[-1]
    assert receipt['complete'] is True


def test_receipt_rejects_a_different_body_that_only_normalises_the_same(tmp_path):
    """The visible-text form must not admit a different reply.

    Only the two forms the pipeline actually produces are accepted; a body that merely
    normalises to the same shape is a different reply and must not be named as the final
    row.
    """
    from agent.persisted_turn_receipt import _same_stored_body
    from agent.redact_phone_policy import redact_assistant_reply

    raw = 'the reply as written\n'
    assert _same_stored_body(redact_assistant_reply(raw), raw) is True
    assert _same_stored_body(redact_assistant_reply(raw.strip()), raw) is True
    for other in ('a different reply', 'the reply as written 2', '', 'the reply'):
        assert _same_stored_body(redact_assistant_reply(other.strip()), raw) is False, other


def test_receipt_still_names_the_final_row_with_the_phone_number_opt_in(tmp_path, monkeypatch):
    """The comparison must scrub through the SAME helper the storage boundary uses.

    The stored copy went through ``redact_assistant_reply``, which honours the
    phone-number opt-in (``security.redact_phone_numbers: false``): with the opt-in on, the
    E.164 phone number stays in the stored copy. A comparison that scrubbed with the
    default flags masked that number too, so the two sides produced different bytes for the
    same reply, the receipt dropped its final-row id, and the client re-rendered the reply.

    The reply carries BOTH a masked secret and a phone number, so the two sides can only
    agree if they scrub with the same flags.
    """
    import hermes_cli.config as config_module
    from agent.redact_phone_policy import redact_assistant_reply
    from gateway.run_turn_runner import _persisted_turn

    monkeypatch.setattr(config_module, 'load_config_readonly',
                        lambda: {'security': {'redact_phone_numbers': False}})
    db = storage_handle(tmp_path)
    seed_session(db, 's', 'test')
    agent = _flushing_agent(db, 's')
    delivered = 'the key is ' + 'sk-' + 'abcdef123456' + ', call +14155552671 back'
    stored = redact_assistant_reply(delivered)
    assert stored != delivered, 'the secret must be masked in the stored copy'
    assert '+14155552671' in stored, 'the phone number must survive under the opt-in'
    messages = [{'role': 'user', 'content': 'b'},
                {'role': 'assistant', 'content': stored}]
    agent._persist_user_message_idx = 0
    agent._flush_messages_to_session_db(messages, [])
    row_ids = [row['_row_id'] for row in conversation(db, 's', ConversationRequest(include_row_ids=True))]

    receipt = _persisted_turn(agent, [], {'final_response': delivered, 'messages': messages}, 0)

    assert receipt['final_assistant_row_id'] == row_ids[-1]
    assert receipt['complete'] is True


def test_receipt_rejects_a_genuinely_different_final_body(tmp_path):
    """A different answer is not the stored row, masked or not: no final-row id."""
    from gateway.run_turn_runner import _persisted_turn
    db = storage_handle(tmp_path)
    seed_session(db, 's', 'test')
    agent = _flushing_agent(db, 's')
    messages = [{'role': 'user', 'content': 'b'},
                {'role': 'assistant', 'content': 'a completely different answer'}]
    agent._persist_user_message_idx = 0
    agent._flush_messages_to_session_db(messages, [])

    receipt = _persisted_turn(agent, [], {'final_response': 'another answer entirely', 'messages': messages}, 0)

    assert 'final_assistant_row_id' not in receipt
    assert receipt['complete'] is False


@pytest.mark.asyncio
async def test_authority_completion_publishes_the_turn_receipt(tmp_path, monkeypatch):
    from gateway import session_finite
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    db = storage_handle(tmp_path)
    seed_session(db, 's', 'test')
    epoch = db.runtime.begin_epoch(instance_id='current')
    runner = SimpleNamespace(_draining=False, config=SimpleNamespace(multiplex_profiles=False),
                             _adapter_for_source=lambda source: None)
    authority = SessionAuthority(runner, profile_id='owned', instance_id='current', epoch=epoch,
                                 persistence=db)
    authority.sessions['s'] = LiveSession(SimpleNamespace(platform=None, user_id='human'), 'route')
    frames = []
    authority.sessions['s'].event_stream.observers.add(frames.append)
    receipt = {'row_ids': [3, 4, 5, 6], 'complete': True, 'user_row_id': 3, 'final_assistant_row_id': 6}

    async def execute(authority, ref, row):
        authority.pending_results[row['admission_id']] = {'result': {
            'final_response': 'finished while away', 'messages': [], 'persisted_turn': receipt}, 'usage': {}}
        return 'finished while away'
    monkeypatch.setattr(session_finite, 'execute_finite_admission', execute)

    with db:
        await authority.submit(ACTOR, Submission(request_id='r', ref=REF, payload={'text': 'b'}, intent='queue'))
        await asyncio.wait_for(authority.sessions['s'].task, 5)

    [complete] = [f['params']['payload'] for f in frames if f['params']['type'] == 'message.complete']
    # The receipt names the client submission whose turn it is: the viewer that sent it binds its
    # optimistic prompt (`user-<submission_id>`) to the stored row, as main's submit ack does.
    assert complete['persisted_turn'] == {**receipt, 'submission_id': 'r'}
    # The idle snapshot follows the completion: a viewer never reads running=false for a turn whose
    # terminal frame has not been published yet.
    order = [(f['params']['type'], f['params']['payload'].get('running')) for f in frames
             if f['params']['type'] in ('message.complete', 'session.info')]
    assert order[-2:] == [('message.complete', None), ('session.info', False)]
