"""A background card belongs to a live standalone serve session (#161682)."""
import asyncio
from types import SimpleNamespace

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
