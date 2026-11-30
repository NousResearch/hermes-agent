"""A background card belongs to a live standalone serve session (#161682)."""
import asyncio
from types import SimpleNamespace

import pytest

from agent.message_metadata import without_persistence_fields
from gateway.plugin_cards import model_line
from hermes_cli.plugin_capabilities import record_consent
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import close_stores_under, open_persistence, profile_scope
from tests.tui_gateway.test_plugin_inject_host import _context, _session
from tui_gateway import server


def test_background_card_survives_backend_restart_without_a_prompt(tmp_path, monkeypatch):
    home = tmp_path / 'profile'
    home.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    key = 'meeting-session'
    ctx, _ = _context()
    record_consent(ctx.plugin_id, ['conversation.cards'], ['conversation.cards'])
    scope = profile_scope(home=home)
    with open_persistence(scope) as store:
        store.sessions.create(NewSession(key, 'desktop'))
        store.messages.append(key, NewMessage(role='user', content='First turn'))
        store.messages.append(key, NewMessage(role='assistant', content='Done'))
    events = []
    transport = SimpleNamespace(write=lambda frame: events.append(frame) or True)
    card = {'text': 'Private meeting brief', 'id': 'meeting-1',
            'directive': {'name': 'meeting', 'attrs': {'title': 'Private title'}}}
    for attempt, status in enumerate(('queued', 'duplicate')):
        sid = f'ui-{attempt}'
        live = _session(key, profile_home=str(home), transport=transport)
        monkeypatch.setattr(server, '_sessions', {sid: live})
        server.install_tui_message_injector()
        try:
            result = (asyncio.run(asyncio.to_thread(ctx.post_card, card, session_key=key)) if not attempt
                      else asyncio.run(ctx.apost_card(card, session_key=key)))
            assert result == {'ok': True, 'status': status, 'card_id': 'meeting-1'}
            assert not live['running'] and not live.get('queued_prompt')
            if attempt:
                assert ctx.post_card({**card, 'text': 'changed'}, session_key=key)['error'] == 'card_conflict'
        finally:
            server.clear_tui_message_injector()
            server._release_active_session_slot(live)
            close_stores_under(home)
    assert [(e['params']['session_id'], e['params']['type']) for e in events] == [('ui-0', 'plugin.card')]
    with open_persistence(scope) as store:
        restored = store.messages.read_resume_conversations(key)
        rows = [m.as_openai_message() for m in restored.display if m.display_kind == 'plugin_card']
        assert len(rows) == 1
        assert rows[0]['content'] == model_line(ctx.plugin_id, card['id'])
        assert rows[0]['display_metadata']['display_text'] == card['text']
        model = [without_persistence_fields(m.as_openai_message()) for m in restored.model]
        assert model_line(ctx.plugin_id, card['id']) in str(model)
        assert 'Private' not in str(model)


def test_local_host_checks_consent_and_plugin_profile(tmp_path, monkeypatch):
    home, other = tmp_path / 'profile', tmp_path / 'other'
    home.mkdir()
    other.mkdir()
    monkeypatch.setenv('HERMES_HOME', str(home))
    key = 'shared-session-key'
    ctx, _ = _context()
    live = _session(key, profile_home=str(other))
    monkeypatch.setattr(server, '_sessions', {'foreign-ui': live})
    server.install_tui_message_injector()
    try:
        card = {'id': 'one', 'text': 'profile-private'}
        assert ctx.post_card(card, session_key=key)['error'] == 'consent_required'
        record_consent(ctx.plugin_id, ['conversation.cards'], ['conversation.cards'])
        assert ctx.post_card(card, session_key=key)['error'] == 'no_conversation'
        assert not (other / 'state.db').exists()
    finally:
        server.clear_tui_message_injector()


def test_card_posted_during_turn_is_recovered_by_session_resume(tmp_path, monkeypatch):
    from tests.tui_gateway.test_queued_prompt_restart_retire import _accept_busy_prompt_a_concludes, _desktop_session

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(server, '_sessions', {})
    ctx, _ = _context()
    record_consent(ctx.plugin_id, ['conversation.cards'], ['conversation.cards'])
    with open_persistence(profile_scope(home=tmp_path)) as store:
        sid, key = _desktop_session(monkeypatch, store)
        _accept_busy_prompt_a_concludes(store, sid, key)
        server.install_tui_message_injector()
        card = {'text': 'Brief posted while busy', 'id': 'late'}
        try:
            assert ctx.post_card(card, session_key=key)['status'] == 'queued'
            assert ctx.post_card(card, session_key=key)['status'] == 'duplicate'
            assert not any(m.display_kind == 'plugin_card' for m in store.messages.read_transcript(key))
            # A new backend has lost the active turn and its unconsumed prompt queue.
            server._release_active_session_slot(server._sessions[sid])
            server._sessions.clear()
            monkeypatch.setattr(server, '_maybe_schedule_auto_continue', lambda *args: None)
            monkeypatch.setattr(server, '_start_agent_build', lambda *args: None)
            resumed = server.handle_request({'id': 'resume', 'method': 'session.resume', 'params': {
                'session_id': key, 'source': 'desktop'}})
            assert 'result' in resumed, resumed
            messages = resumed['result']['messages']
            assert len([m for m in messages if m.get('display_kind') == 'plugin_card']) == 1
            assert ctx.post_card(card, session_key=key)['status'] == 'duplicate'
        finally:
            server.clear_tui_message_injector()
            server._sessions.clear()


def test_card_waits_for_earlier_prompt_and_precedes_later_prompt(tmp_path, monkeypatch):
    from tests.tui_gateway.test_queued_prompt_persistence import _run_turn
    from tests.tui_gateway.test_queued_prompt_restart_retire import _accept_busy_prompt_a_concludes, _desktop_session

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(server, '_sessions', {})
    ctx, _ = _context()
    record_consent(ctx.plugin_id, ['conversation.cards'], ['conversation.cards'])
    with open_persistence(profile_scope(home=tmp_path)) as store:
        sid, key = _desktop_session(monkeypatch, store)
        live = server._sessions[sid]
        _accept_busy_prompt_a_concludes(store, sid, key, queued_text='earlier')
        live['queued_prompt']['transport'] = SimpleNamespace(write=lambda _frame: True)
        server.install_tui_message_injector()
        turns = []

        def run_user_turn(_rid, _sid, sess, text, **_kw):
            turns.append(text)
            _run_turn(sess, store, key, text, 'reply ' + text)

        monkeypatch.setattr(server, '_run_prompt_submit', run_user_turn)
        try:
            card = {'text': 'display only', 'id': 'one'}
            assert ctx.post_card(card, session_key=key)['status'] == 'queued'
            assert server._handle_busy_submit('r2', sid, live, 'later', None, queued=True, display_kind=None)['result']['status'] == 'queued'
            for _ in range(2):
                with live['history_lock']:
                    live['running'] = False
                    server._clear_inflight_turn(live)
                assert server._drain_queued_prompt('drain', sid, live)
            assert turns == ['earlier', 'later']
            rows = [row.content for row in store.messages.read_transcript(key)]
            assert rows.index('reply earlier') < rows.index(model_line(ctx.plugin_id, 'one')) < rows.index('later')
            assert ctx.post_card(card, session_key=key)['status'] == 'duplicate'
        finally:
            server.clear_tui_message_injector()
            server._sessions.clear()


def _busy_host(tmp_path, monkeypatch, store):
    """A live conversation with prompt 'earlier' queued behind a turn; returns (ctx, sid, key, live, turns)."""
    from tests.tui_gateway.test_queued_prompt_persistence import _run_turn
    from tests.tui_gateway.test_queued_prompt_restart_retire import _accept_busy_prompt_a_concludes, _desktop_session

    ctx, _ = _context()
    record_consent(ctx.plugin_id, ['conversation.cards'], ['conversation.cards'])
    sid, key = _desktop_session(monkeypatch, store)
    live, turns = server._sessions[sid], []
    _accept_busy_prompt_a_concludes(store, sid, key, queued_text='earlier')
    live['queued_prompt']['transport'] = SimpleNamespace(write=lambda _frame: True)

    def run_user_turn(_rid, _sid, sess, text, **_kw):
        turns.append(text)
        _run_turn(sess, store, key, text, 'reply')

    monkeypatch.setattr(server, '_run_prompt_submit', run_user_turn)
    server.install_tui_message_injector()
    return ctx, sid, key, live, turns


def _queue(sid, live, text):
    # An image keeps the prompt in its own envelope; the drained turn still answers the whole batch.
    server._enqueue_prompt(live, text, None, image_paths=[f'{text}.png'])


def _finish_turn_and_drain(sid, live):
    with live['history_lock']:
        live['running'] = False
        server._clear_inflight_turn(live)
    return server._drain_queued_prompt('drain', sid, live)


def test_cards_split_a_queued_batch_only_where_they_were_posted(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(server, '_sessions', {})
    with open_persistence(profile_scope(home=tmp_path)) as store:
        ctx, sid, key, live, turns = _busy_host(tmp_path, monkeypatch, store)
        try:
            _queue(sid, live, 'second')
            for card_id in ('one', 'two'):
                assert ctx.post_card({'text': card_id, 'id': card_id}, session_key=key)['status'] == 'queued'
            _queue(sid, live, 'third')
            assert ctx.post_card({'text': 'three', 'id': 'three'}, session_key=key)['status'] == 'queued'
            _queue(sid, live, 'fourth')
            _queue(sid, live, 'fifth')
            while _finish_turn_and_drain(sid, live):
                pass
            assert turns == ['earlier\n\nsecond', 'third', 'fourth\n\nfifth']
            rows = [row.content for row in store.messages.read_transcript(key)]
            order = [turns[0], *(model_line(ctx.plugin_id, i) for i in ('one', 'two')), turns[1],
                     model_line(ctx.plugin_id, 'three'), turns[2]]
            assert [row for row in rows if row in order] == order
        finally:
            server.clear_tui_message_injector()


def test_card_posted_while_a_claim_is_cancelled_stays_behind_the_restored_prompt(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(server, '_sessions', {})
    with open_persistence(profile_scope(home=tmp_path)) as store:
        ctx, sid, key, live, turns = _busy_host(tmp_path, monkeypatch, store)
        real = server._session_uses_compute_host

        def stop_between_claim_and_dispatch(session):
            monkeypatch.setattr(server, '_session_uses_compute_host', real)
            assert ctx.post_card({'text': 'brief', 'id': 'one'}, session_key=key)['status'] == 'queued'
            session['_queued_prompt_generation'] = int(session.get('_queued_prompt_generation', 0)) + 1
            return False

        monkeypatch.setattr(server, '_session_uses_compute_host', stop_between_claim_and_dispatch)
        try:
            assert _finish_turn_and_drain(sid, live)
            assert not turns and live['queued_prompt']['text'] == 'earlier' and '_claimed_prompts' not in live
            assert _finish_turn_and_drain(sid, live)
            assert not _finish_turn_and_drain(sid, live)
            rows = [row.content for row in store.messages.read_transcript(key)]
            assert turns == ['earlier']
            assert rows.index('earlier') < rows.index(model_line(ctx.plugin_id, 'one'))
        finally:
            server.clear_tui_message_injector()


def test_a_claim_that_fails_before_dispatch_keeps_its_prompt(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(server, '_sessions', {})
    with open_persistence(profile_scope(home=tmp_path)) as store:
        ctx, sid, key, live, turns = _busy_host(tmp_path, monkeypatch, store)
        assert ctx.post_card({'text': 'brief', 'id': 'one'}, session_key=key)['status'] == 'queued'
        try:
            for name, error in (('_session_uses_compute_host', SystemExit), ('_attach_session_transport', OSError)):
                with monkeypatch.context() as broken:
                    def fail(*_a, error=error):
                        raise error('unavailable')
                    broken.setattr(server, name, fail)
                    with pytest.raises(error):
                        _finish_turn_and_drain(sid, live)
                assert live['running'] is False and '_claimed_prompts' not in live
                assert live['queued_prompt']['text'] == 'earlier'
            assert _finish_turn_and_drain(sid, live) and turns == ['earlier']
        finally:
            server.clear_tui_message_injector()


def test_card_admission_never_waits_for_a_resume(tmp_path, monkeypatch):
    """A resume holds the resume lock while it waits for this session's history lock, so a card that finds the
    conversation leased by a detached runtime is refused; taking the lease over would also stop that turn."""
    import threading

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(server, '_sessions', {})
    with open_persistence(profile_scope(home=tmp_path)) as store:
        ctx, sid, key, live, _turns = _busy_host(tmp_path, monkeypatch, store)
        assert server._ensure_active_session_slot(sid, live) is None
        reconnected = _session(key, profile_home=str(tmp_path))
        monkeypatch.setattr(server, '_transport_is_dead', lambda _transport: True)
        monkeypatch.setattr(server, '_sessions', {'new': reconnected, sid: live})
        results = []
        poster = threading.Thread(daemon=True, target=lambda: results.append(
            ctx.post_card({'text': 'brief', 'id': 'one'}, session_key=key)))
        try:
            with server._session_resume_lock:
                poster.start()
                poster.join(10)
                assert not poster.is_alive()
            assert results[0]['error'] == 'refused' and live.get('active_session_lease') is not None
        finally:
            poster.join(10)
            server.clear_tui_message_injector()


def test_cards_follow_a_compressed_conversation(tmp_path, monkeypatch):
    """A plugin's old key reaches the live continuation; opening the closed segment leaves its card to that tip."""
    from tui_gateway.plugin_cards import recover_stored_cards

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(server, '_sessions', {})
    with open_persistence(profile_scope(home=tmp_path)) as store:
        ctx, _sid, key, live, _turns = _busy_host(tmp_path, monkeypatch, store)
        try:
            assert ctx.post_card({'text': 'first', 'id': 'one'}, session_key=key)['status'] == 'queued'
            server._release_active_session_slot(live)
            store.sessions.end(key, 'compression')
            store.sessions.create(NewSession('tip', 'desktop', parent_session_id=key))
            store.messages.append('tip', NewMessage(role='user', content='continued'))
            assert recover_stored_cards(store, key) is False and store.messages.has_pending_plugin_cards('tip')
            server._adopt_continuation_key(live, 'tip')
            assert ctx.post_card({'text': 'first', 'id': 'one'}, session_key=key)['status'] == 'duplicate'
            assert ctx.post_card({'text': 'second', 'id': 'two'}, session_key=key)['status'] == 'queued'
        finally:
            server.clear_tui_message_injector()
