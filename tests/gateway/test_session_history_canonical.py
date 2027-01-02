"""``session.history`` on the canonical owner: the durable display transcript with each row's ``row_id``.

Main's TUI sidecar served it (``tui_gateway/methods_session.py``); Desktop's edit-after-interrupt resolves the edited turn's row from it, and without an answer the edit only appends (TUI-15, #134889).
"""
from types import SimpleNamespace

import pytest

from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import ConversationRequest, NewMessage, ReplaceMode, TranscriptView
from tests.fixtures.storage_read import conversation, transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.test_session_mutation_model_busy import _owner


@pytest.mark.asyncio
async def test_session_history_returns_the_display_transcript_with_row_ids(tmp_path, monkeypatch):
    async def handle(event):
        return 'ok'
    store, _db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    try:
        from gateway.session_local_recovery import transcript_target
        target = transcript_target(authority, ref)
        first, answer, interrupted = seed_messages(
            authority.persistence, target, {'role': 'user', 'content': 'first question'},
            {'role': 'assistant', 'content': 'first answer'}, {'role': 'user', 'content': 'interrupted question'})
        reply = await owner.dispatch({'id': 1, 'method': 'session.history',
                                      'params': {'session_id': ref.session_id, 'profile': None}})
        assert 'result' in reply, reply
        messages = reply['result']['messages']
        assert [(m['role'], m['text'], m['row_id']) for m in messages] == [
            ('user', 'first question', first), ('assistant', 'first answer', answer),
            ('user', 'interrupted question', interrupted)]
        assert reply['result']['count'] == len(messages)
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_session_history_of_a_compressed_messaging_session_reads_its_continuation(tmp_path, monkeypatch):
    from gateway.config import Platform
    from gateway.session_authority import LiveSession

    async def handle(event):
        return 'ok'
    store, _db, authority, owner, _ref = _owner(tmp_path, monkeypatch, handle)
    try:
        persistence = authority.persistence
        seed_session(persistence, 'root', 'telegram', session_key='agent:main:telegram:dm:1')
        before, = seed_messages(persistence, 'root', {'role': 'user', 'content': 'before compression'})
        assert persistence.coordination.try_acquire_compression_lock(session_id='root', holder='holder')
        persistence.lineage.publish_compression_child('root', CompressionChild(session_id='child', source='telegram'),
                                                      [NewMessage.from_live({'role': 'user', 'content': 'summary'})],
                                                      compression_lock_holder='holder')
        after, = seed_messages(persistence, 'child', {'role': 'user', 'content': 'after compression'})
        authority.sessions['root'] = LiveSession(
            SimpleNamespace(platform=Platform.TELEGRAM, user_id='human'), 'agent:main:telegram:dm:1')
        reply = await owner.dispatch({'id': 1, 'method': 'session.history', 'params': {'session_id': 'root'}})
        assert 'result' in reply, reply
        rows = {m['text']: m['row_id'] for m in reply['result']['messages'] if m['role'] == 'user'}
        assert rows.get('before compression') == before, rows
        assert rows.get('after compression') == after, rows
    finally:
        await owner.close()
        store.close_all_db_handles()


def _compact(persistence, target, *texts):
    """An in-place compaction of *target*: its live rows archived, the user rows *texts* its new live transcript."""
    persistence.messages.compact(target, [NewMessage.from_live({'role': 'user', 'content': text}) for text in texts])


def _rewind_from(persistence, session_id, row_id):
    """Rewind *session_id* to just before row *row_id*: that row and every later live row are deactivated."""
    for row in transcript_rows(persistence, session_id):
        if row['id'] >= row_id:
            persistence.messages.deactivate_message(session_id, row['id'])


def _rotate_root(persistence, *carried):
    """A compression of the telegram session ``root`` into ``child``, which starts with the messages *carried*."""
    assert persistence.coordination.try_acquire_compression_lock(session_id='root', holder='holder')
    persistence.lineage.publish_compression_child('root', CompressionChild(session_id='child', source='telegram'),
                                                  [NewMessage.from_live(m) for m in carried],
                                                  compression_lock_holder='holder')


def _attach_root(authority):
    """Serve ``root`` as a live telegram conversation, the one ``session.history`` is asked about."""
    from gateway.config import Platform
    from gateway.session_authority import LiveSession
    authority.sessions['root'] = LiveSession(
        SimpleNamespace(platform=Platform.TELEGRAM, user_id='human'), 'agent:main:telegram:dm:1')


async def _history(owner, session_id, request_id=1):
    reply = await owner.dispatch({'id': request_id, 'method': 'session.history', 'params': {'session_id': session_id}})
    assert 'result' in reply, reply
    return reply['result']


@pytest.mark.asyncio
async def test_session_history_keeps_visible_replies_and_audio_after_in_place_compaction(tmp_path, monkeypatch):
    async def handle(event):
        return 'ok'
    store, _db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    try:
        from gateway.session_local_recovery import transcript_target
        persistence, target = authority.persistence, transcript_target(authority, ref)
        audio_text = f'[[audio_as_voice]]\nMEDIA:{tmp_path / "reply.ogg"}'
        _question, prose, audio = seed_messages(
            persistence, target, {'role': 'user', 'content': 'report the result'},
            {'role': 'assistant', 'content': 'The first visible reply.', 'finish_reason': 'stop'},
            {'role': 'assistant', 'content': audio_text, 'finish_reason': 'verification_required'})
        _compact(persistence, target, 'compressed model context')
        assert audio_text not in str(conversation(persistence, target))
        result = await _history(owner, ref.session_id)
        rows = {m['row_id']: m['text'] for m in result['messages'] if 'row_id' in m}
        assert rows.get(prose) == 'The first visible reply.'
        assert rows.get(audio) == audio_text
        assert next(m for m in result['messages'] if m.get('row_id') == audio)['archived'] is True
        assert result['count'] == len(result['messages'])
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_session_history_does_not_resurrect_user_rewound_replies(tmp_path, monkeypatch):
    async def handle(event):
        return 'ok'
    store, _db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    try:
        from gateway.session_local_recovery import transcript_target
        persistence, target = authority.persistence, transcript_target(authority, ref)
        question = {'role': 'user', 'content': 'kept question'}
        seed_messages(persistence, target, question, {'role': 'assistant', 'content': 'reply withdrawn by the user'})
        persistence.messages.replace_transcript(target, [NewMessage.from_live(question)], ReplaceMode.ARCHIVE_DROPPED)
        result = await _history(owner, ref.session_id)
        assert [m['text'] for m in result['messages']] == ['kept question']
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('visible', [True, False])
async def test_session_history_count_matches_projection_after_internal_rows_are_hidden(tmp_path, monkeypatch, visible):
    async def handle(event):
        return 'ok'
    store, _db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    try:
        from gateway.session_local_recovery import transcript_target
        persistence, target = authority.persistence, transcript_target(authority, ref)
        if visible:
            seed_messages(persistence, target, {'role': 'user', 'content': 'visible question'})
        seed_messages(persistence, target, {'role': 'user', 'content': '[System: verification required]'})
        result = await _history(owner, ref.session_id)
        assert [m['text'] for m in result['messages']] == (['visible question'] if visible else [])
        assert result['count'] == (1 if visible else 0)
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_session_history_marks_archived_rows_and_bounds_only_those_main_never_returned(tmp_path, monkeypatch):
    import gateway.session_local_recovery as recovery

    async def handle(event):
        return 'ok'
    store, _db, authority, owner, _ref = _owner(tmp_path, monkeypatch, handle)
    try:
        persistence = authority.persistence
        seed_session(persistence, 'root', 'telegram', session_key='agent:main:telegram:dm:1')
        before, = seed_messages(persistence, 'root', {'role': 'user', 'content': 'before compression'})
        _rotate_root(persistence, {'role': 'user', 'content': 'summary'})
        _call, _listing, reply_row = seed_messages(
            persistence, 'child',
            {'role': 'assistant', 'content': '', 'tool_calls': [
                {'id': 'c1', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{"command": "ls"}'}}]},
            {'role': 'tool', 'content': 'listing', 'tool_call_id': 'c1', 'tool_name': 'terminal'},
            {'role': 'assistant', 'content': 'reply a compaction archived'})
        _compact(persistence, 'child', 'compressed model context')
        after, = seed_messages(persistence, 'child', {'role': 'user', 'content': 'after compaction'})
        _attach_root(authority)
        result = await _history(owner, 'root')
        messages = result['messages']
        flags = {m['row_id']: m.get('archived') for m in messages if 'row_id' in m}
        assert flags.get(before) is True and flags.get(reply_row) is True, flags
        assert after in flags and flags[after] is None, flags
        assert next(m for m in messages if m['role'] == 'tool').get('archived') is True
        assert result['count'] == len(messages) and 'archived_truncated' not in messages[0]
        # Past the resume byte budget only the rows a compaction archived go; the ancestor main returned stays.
        monkeypatch.setattr(recovery, 'RESUME_HISTORY_BYTES', 1)
        result = await _history(owner, 'root', 2)
        messages = result['messages']
        flags = {m['row_id']: m.get('archived') for m in messages if 'row_id' in m}
        assert flags.get(before) is True and flags[after] is None and reply_row not in flags, flags
        assert all(m['role'] != 'tool' for m in messages) and messages[0]['archived_truncated'] is True
        assert result['count'] == len(messages)
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('rewound', [False, True])
async def test_session_history_follows_the_display_lineage_of_a_rotated_compression(tmp_path, monkeypatch, rewound):
    """The child carries the tail: the reply shows the carried reply once, and a turn rewound in the child stays
    gone, as ``session.attach`` shows them (main also returned the ancestor's copies, and kept them after the
    rewind)."""
    async def handle(event):
        return 'ok'
    store, _db, authority, owner, _ref = _owner(tmp_path, monkeypatch, handle)
    try:
        persistence = authority.persistence
        seed_session(persistence, 'root', 'telegram', session_key='agent:main:telegram:dm:1')
        seed_messages(persistence, 'root', *({'role': role, 'content': text} for role, text in
                                             zip(('user', 'assistant') * 2, ('OLD_Q', 'OLD_A', 'TAIL_Q', 'TAIL_A'))))
        _rotate_root(persistence, {'role': 'user', 'content': 'SUMMARY'}, {'role': 'user', 'content': 'TAIL_Q'},
                     {'role': 'assistant', 'content': 'TAIL_A'})
        seed_messages(persistence, 'child', {'role': 'user', 'content': 'NEW_Q'})
        if rewound:
            _rewind_from(persistence, 'child', next(
                m['id'] for m in transcript_rows(persistence, 'child') if m['content'] == 'TAIL_Q'))
        _attach_root(authority)
        result = await _history(owner, 'root')
        assert [(m['text'], bool(m.get('archived'))) for m in result['messages']] == [
            ('OLD_Q', True), ('OLD_A', True), ('SUMMARY', False),
            *([] if rewound else [('TAIL_Q', False), ('TAIL_A', False), ('NEW_Q', False)])]
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_session_history_stays_under_the_frame_cap_after_many_compactions(tmp_path, monkeypatch):
    """Each in-place compaction archives a generation the reply shows. Past the resume byte budget only the
    newest archived rows stay, so the reply stays under the gateway clients' 8 MiB frame cap whenever main's
    does; every live row stays."""
    import json

    async def handle(event):
        return 'ok'
    store, _db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    try:
        from gateway.session_local_recovery import transcript_target
        persistence, target = authority.persistence, transcript_target(authority, ref)
        for generation in range(3):  # ~9 MiB archived in all: past the frame cap if every row were sent
            persistence.messages.append_batch(target, [NewMessage.from_live(
                {'role': 'user' if n % 2 == 0 else 'assistant', 'content': f'G{generation} {n} ' + 'z' * 100_000})
                for n in range(30)])
            _compact(persistence, target, f'summary {generation}')
        seed_messages(persistence, target, *({'role': 'user' if n % 2 == 0 else 'assistant',
                                              'content': f'LIVE{n} ' + 'l' * 100_000} for n in range(10)))
        reply = await owner.dispatch({'id': 1, 'method': 'session.history',
                                      'params': {'session_id': ref.session_id}})
        assert 'result' in reply, reply
        assert len(json.dumps(reply)) < 8 * 1024 * 1024
        messages = reply['result']['messages']
        assert messages[0]['archived_truncated'] is True and reply['result']['count'] == len(messages)
        assert [m['row_id'] for m in messages if not m.get('archived')] == list(
            persistence.messages.active_message_ids(target))
        archived = [m['text'][:3] for m in messages if m.get('archived')]
        assert archived and set(archived) == {'G2 '}  # the newest generation, cut to what fits
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('write', ['rewind', 'compact', 'born-then-rewound', 'born-then-rewound-with-no-live-row'])
async def test_session_history_reads_again_when_a_live_row_retires_between_its_reads(tmp_path, monkeypatch, write):
    """A rewind or compaction landing after the lineage read and before the live one would bring a withdrawn
    reply back (archived), put the archived rows after the new summary, or show a turn born and rewound
    meanwhile; the reply is the one a read after the write gives."""
    async def handle(event):
        return 'ok'
    store, _db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    try:
        from gateway.session_local_recovery import transcript_target
        persistence, target = authority.persistence, transcript_target(authority, ref)
        first, _reply = seed_messages(persistence, target, {'role': 'user', 'content': 'question'},
                                      {'role': 'assistant', 'content': 'reply'})
        if write.endswith('no-live-row'):
            _rewind_from(persistence, target, first)
        messages, born, fired = persistence.messages, [], []
        ids, read = messages.active_message_ids, messages.read_conversation

        def active_ids(session_id):
            out = ids(session_id)
            if write.startswith('born') and not born:  # a turn starts right after the live ids are read
                born.extend(seed_messages(persistence, target, {'role': 'user', 'content': 'born then rewound'}))
            return out

        def racing(session_id, request=ConversationRequest()):
            rows = read(session_id, request)
            if request.view is TranscriptView.DISPLAY and not fired:  # lands after the display lineage read
                fired.append(write)
                if write == 'rewind':
                    messages.replace_transcript(target, [NewMessage.from_live({'role': 'user', 'content': 'question'})],
                                                ReplaceMode.ARCHIVE_DROPPED)
                elif write == 'compact':
                    _compact(persistence, target, 'compressed model context')
                else:
                    _rewind_from(persistence, target, born[0])
            return rows
        monkeypatch.setattr(messages, 'active_message_ids', active_ids)
        monkeypatch.setattr(messages, 'read_conversation', racing)
        raced = await _history(owner, ref.session_id)
        fresh = await _history(owner, ref.session_id, 2)
        assert fired and raced == fresh
    finally:
        await owner.close()
        store.close_all_db_handles()
