"""Discord outbound parent/thread targets reach the inbound thread session."""
import json
from unittest.mock import patch

from gateway import mirror


def test_index_only_thread_session_is_not_trusted(tmp_path):
    index = tmp_path / 'sessions.json'
    index.write_text(json.dumps({'thread': {'session_id': 'thread-session', 'origin': {
        'platform': 'discord', 'chat_id': '222', 'thread_id': '222'
    }}}))
    with patch.object(mirror, '_SESSIONS_INDEX', index), patch.object(mirror, '_append_to_sqlite') as append:
        assert not mirror.mirror_to_session('discord', '111', 'brief', thread_id='222', role='user')
    append.assert_not_called()


def test_cron_webhook_and_direct_mirror_into_real_thread_session(tmp_path, monkeypatch):
    import sqlite3
    from cron.scheduler_delivery import _maybe_mirror_cron_delivery
    from gateway.config import GatewayConfig, Platform
    from gateway.outbound.send import _mirror_sent_message
    from gateway.platforms.webhook import WebhookAdapter
    from gateway.session import SessionSource, SessionStore

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(mirror, '_SESSIONS_INDEX', tmp_path / 'sessions' / 'sessions.json')
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    entry = store.get_or_create_session(SessionSource(
        platform=Platform.DISCORD, chat_id='222', thread_id='222', chat_type='thread'))
    _maybe_mirror_cron_delivery({'name': 'test'}, 'discord', '111', 'cron brief',
                                thread_id='222', enabled=True)
    WebhookAdapter._mirror_delivery(None, 'discord', '111', 'webhook brief',
                                    {'mirror': True, 'route': 'test'}, '222')
    assert _mirror_sent_message('discord', '111', 'direct brief', '222')
    with sqlite3.connect(tmp_path / 'state.db') as db:
        rows = db.execute('SELECT role, content FROM messages WHERE session_id=? ORDER BY id',
                          (entry.session_id,)).fetchall()
    assert [row[1].splitlines()[-1] for row in rows] == ['cron brief', 'webhook brief', 'direct brief']
    assert [row[0] for row in rows] == ['user', 'user', 'assistant']


def test_legacy_index_only_parent_thread_is_not_trusted(tmp_path):
    index = tmp_path / 'sessions.json'
    index.write_text(json.dumps({'legacy': {'session_id': 'legacy-session', 'origin': {
        'platform': 'discord', 'chat_id': '111', 'thread_id': '222'
    }}}))
    with patch.object(mirror, '_SESSIONS_INDEX', index), patch.object(mirror, '_append_to_sqlite') as append:
        assert not mirror.mirror_to_session('discord', '111', 'brief', thread_id='222')
    append.assert_not_called()


def test_real_ambiguous_sessions_do_not_use_stale_index(tmp_path, monkeypatch):
    import sqlite3
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionSource, SessionStore
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(mirror, '_SESSIONS_INDEX', tmp_path / 'sessions' / 'sessions.json')
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    store.get_or_create_session(SessionSource(
        platform=Platform.DISCORD, chat_id='222', thread_id='222', chat_type='thread', user_id='alice'))
    with sqlite3.connect(tmp_path / 'state.db') as db:
        db.execute("UPDATE sessions SET user_id='alice' WHERE chat_id='222'")
        db.execute("INSERT INTO sessions(id,source,user_id,session_key,chat_id,thread_id,started_at) "
                   "VALUES('other','discord','bob','other-key','222','222',123)")
        db.execute("INSERT INTO gateway_routing(scope,session_key,entry_json,updated_at) "
                   "VALUES(?,'other-key',?,123)", (str((tmp_path/'sessions').resolve()), '{"session_id":"other"}'))
        db.commit()
    stale = {'stale': {'session_id': 'stale-session', 'origin': {
        'platform': 'discord', 'chat_id': '222', 'thread_id': '222', 'user_id': 'alice'}}}
    mirror._SESSIONS_INDEX.write_text(json.dumps(stale))
    with patch.object(mirror, '_append_to_sqlite') as append:
        assert not mirror.mirror_to_session('discord', '111', 'brief', thread_id='222')
    append.assert_not_called()


def test_conflicting_legacy_discord_origins_fail_closed(tmp_path):
    index = tmp_path / 'sessions.json'
    index.write_text(json.dumps({
        'old': {'session_id': 'old', 'origin': {'platform': 'discord', 'chat_id': '111', 'thread_id': '222'}},
        'new': {'session_id': 'new', 'origin': {'platform': 'discord', 'chat_id': '222', 'thread_id': '222'}},
    }))
    with patch.object(mirror, '_SESSIONS_INDEX', index), patch.object(mirror, '_append_to_sqlite') as append:
        assert not mirror.mirror_to_session('discord', '111', 'brief', thread_id='222')
    append.assert_not_called()


def test_ambiguous_legacy_representation_cannot_fall_through(tmp_path):
    index = tmp_path / 'sessions.json'
    index.write_text(json.dumps({
        'a': {'session_id': 'a', 'origin': {'platform': 'discord', 'chat_id': '111', 'thread_id': '222', 'user_id': 'alice'}},
        'b': {'session_id': 'b', 'origin': {'platform': 'discord', 'chat_id': '111', 'thread_id': '222', 'user_id': 'bob'}},
        'c': {'session_id': 'c', 'origin': {'platform': 'discord', 'chat_id': '222', 'thread_id': '222', 'user_id': 'carol'}},
    }))
    with patch.object(mirror, '_SESSIONS_INDEX', index), patch.object(mirror, '_append_to_sqlite') as append:
        assert not mirror.mirror_to_session('discord', '111', 'brief', thread_id='222')
        assert not mirror.mirror_to_session('discord', '111', 'brief', thread_id='222', user_id='dave')
    append.assert_not_called()


def test_non_discord_thread_keeps_parent_chat_lookup(tmp_path):
    index = tmp_path / 'sessions.json'
    index.write_text(json.dumps({'thread': {'session_id': 'slack-session', 'origin': {
        'platform': 'slack', 'chat_id': '111', 'thread_id': '222'
    }}}))
    with patch.object(mirror, '_SESSIONS_INDEX', index), patch.object(mirror, '_append_to_sqlite') as append:
        assert mirror.mirror_to_session('slack', '111', 'brief', thread_id='222')
    assert append.call_args.args[0] == 'slack-session'


def test_discord_target_does_not_match_different_thread(tmp_path):
    index = tmp_path / 'sessions.json'
    index.write_text(json.dumps({'other': {'session_id': 'other-session', 'origin': {
        'platform': 'discord', 'chat_id': '333', 'thread_id': '333'
    }}}))
    with patch.object(mirror, '_SESSIONS_INDEX', index), patch.object(mirror, '_append_to_sqlite') as append:
        assert not mirror.mirror_to_session('discord', '111', 'brief', thread_id='222')
    append.assert_not_called()
