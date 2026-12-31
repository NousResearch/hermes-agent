"""Discord mirror delivery targets only one live thread session."""
import sqlite3

from gateway import mirror
from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore


def _session(home, user='alice'):
    store = SessionStore(home / 'sessions', GatewayConfig())
    entry = store.get_or_create_session(SessionSource(platform=Platform.DISCORD,
        chat_id='222', thread_id='222', chat_type='thread', user_id=user))
    return entry.session_id


def _contents(home, sid):
    with sqlite3.connect(home / 'state.db') as db:
        return [r[0] for r in db.execute('SELECT content FROM messages WHERE session_id=?', (sid,))]


def test_multiplex_secondary_mirror_uses_gateway_route_and_profile_transcript(tmp_path, monkeypatch):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    root = tmp_path / 'hermes'
    profile = root / 'profiles' / 'fitness'
    sibling = root / 'profiles' / 'music'
    profile.mkdir(parents=True)
    sibling.mkdir(parents=True)
    (profile / 'config.yaml').write_text('{}\n')
    (sibling / 'config.yaml').write_text('{}\n')
    monkeypatch.setenv('HERMES_HOME', str(root))
    store = SessionStore(root / 'sessions', GatewayConfig(multiplex_profiles=True))
    token = set_hermes_home_override(str(sibling))
    try:
        sibling_entry = store.get_or_create_session(SessionSource(platform=Platform.DISCORD,
            chat_id='222', thread_id='222', chat_type='thread', user_id='alice', profile='music'))
    finally:
        reset_hermes_home_override(token)
    token = set_hermes_home_override(str(profile))
    try:
        entry = store.get_or_create_session(SessionSource(platform=Platform.DISCORD,
            chat_id='222', thread_id='222', chat_type='thread', user_id='alice', profile='fitness'))
        assert mirror.mirror_to_session('discord', '111', 'secondary brief', thread_id='222')
    finally:
        reset_hermes_home_override(token)
    assert _contents(profile, entry.session_id) == ['secondary brief']
    assert _contents(sibling, sibling_entry.session_id) == []
    with sqlite3.connect(root / 'state.db') as db:
        assert db.execute('SELECT count(*) FROM messages WHERE session_id=?', (entry.session_id,)).fetchone()[0] == 0


def test_discord_failed_mirror_warns_without_logging_content(tmp_path, monkeypatch, caplog):
    import logging
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    with caplog.at_level(logging.WARNING, logger='gateway.mirror'):
        assert not mirror.mirror_to_session('discord', '111', 'private message body', thread_id='222')
    assert any('Mirror' in record.message for record in caplog.records)
    assert 'private message body' not in caplog.text


def test_writes_existing_live_thread_session(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    sid = _session(tmp_path)
    assert mirror.mirror_to_session('discord','111','brief',thread_id='222',role='user')
    assert _contents(tmp_path,sid) == ['brief']
    assert mirror.mirror_to_session('discord','222','bare',role='user')
    assert _contents(tmp_path,sid) == ['brief', 'bare']


def test_stale_legacy_index_cannot_send_to_other_or_closed_session(tmp_path, monkeypatch):
    import json
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    sid = _session(tmp_path)
    index=tmp_path/'sessions/sessions.json'
    index.write_text(json.dumps({'stale':{'session_id':sid,'origin':{
        'platform':'discord','chat_id':'222','thread_id':'222'}}}))
    monkeypatch.setattr(mirror,'_SESSIONS_INDEX',index)
    with sqlite3.connect(tmp_path/'state.db') as db:
        db.execute("UPDATE sessions SET chat_id='999',thread_id='999' WHERE id=?",(sid,))
    assert not mirror.mirror_to_session('discord','111','wrong',thread_id='222')
    assert _contents(tmp_path,sid) == []
    with sqlite3.connect(tmp_path/'state.db') as db:
        db.execute("UPDATE sessions SET chat_id='222',thread_id='222',ended_at=42 WHERE id=?",(sid,))
    assert not mirror.mirror_to_session('discord','111','closed',thread_id='222')
    assert _contents(tmp_path,sid) == []


def test_shared_thread_accepts_another_participant(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    sid = _session(tmp_path, 'alice')
    assert mirror.mirror_to_session('discord', '111', 'from Bob', thread_id='222', user_id='bob')
    assert _contents(tmp_path, sid) == ['from Bob']


def test_webhook_without_user_reaches_unique_isolated_session(tmp_path, monkeypatch):
    from gateway.platforms.webhook import WebhookAdapter
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    config = GatewayConfig()
    config.thread_sessions_per_user = True
    store = SessionStore(tmp_path / 'sessions', config)
    sid = store.get_or_create_session(SessionSource(platform=Platform.DISCORD,
        chat_id='222', thread_id='222', chat_type='thread', user_id='alice')).session_id
    WebhookAdapter._mirror_delivery(None, 'discord', '111', 'brief',
                                    {'mirror': True, 'route': 'test'}, '222')
    assert _contents(tmp_path, sid) == ['[Webhook delivery: test]\nbrief']


def test_user_isolated_thread_requires_matching_user(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    config = GatewayConfig()
    config.thread_sessions_per_user = True
    store = SessionStore(tmp_path / 'sessions', config)
    sid = store.get_or_create_session(SessionSource(platform=Platform.DISCORD,
        chat_id='222', thread_id='222', chat_type='thread', user_id='alice')).session_id
    assert not mirror.mirror_to_session('discord', '111', 'wrong user', thread_id='222', user_id='bob')
    assert mirror.mirror_to_session('discord', '111', 'right user', thread_id='222', user_id='alice')
    assert _contents(tmp_path, sid) == ['right user']


def test_multiple_isolated_sessions_require_correct_user(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    config = GatewayConfig()
    config.thread_sessions_per_user = True
    store = SessionStore(tmp_path / 'sessions', config)
    def session(user):
        return store.get_or_create_session(SessionSource(platform=Platform.DISCORD,
            chat_id='222', thread_id='222', chat_type='thread', user_id=user)).session_id
    alice, bob = session('alice'), session('bob')
    assert alice != bob
    assert not mirror.mirror_to_session('discord', '111', 'ambiguous', thread_id='222')
    assert mirror.mirror_to_session('discord', '111', 'alice only', thread_id='222', user_id='alice')
    assert _contents(tmp_path, alice) == ['alice only']
    assert _contents(tmp_path, bob) == []


def test_route_must_belong_to_active_store(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    sid = _session(tmp_path)
    with sqlite3.connect(tmp_path/'state.db') as db:
        db.execute("UPDATE gateway_routing SET scope='unrelated'")
    assert not mirror.mirror_to_session('discord', '111', 'wrong scope', thread_id='222')
    assert _contents(tmp_path, sid) == []


def test_prospective_thread_is_discovered(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    sid = store.get_or_create_session(SessionSource(platform=Platform.DISCORD,
        chat_id='111', chat_type='group', prospective_thread_id='222', user_id='alice')).session_id
    assert mirror.mirror_to_session('discord', '111', 'brief', thread_id='222')
    assert _contents(tmp_path, sid) == ['brief']
    assert mirror.mirror_to_session('discord', '222', 'bare thread')
    assert _contents(tmp_path, sid) == ['brief', 'bare thread']
    assert not mirror.mirror_to_session('discord', '111', 'parent', user_id='alice')
    assert _contents(tmp_path, sid) == ['brief', 'bare thread']
    with sqlite3.connect(tmp_path/'state.db') as db:
        db.execute('UPDATE sessions SET ended_at=42 WHERE id=?', (sid,))
    assert not mirror.mirror_to_session('discord', '222', 'closed thread')
    assert _contents(tmp_path, sid) == ['brief', 'bare thread']


def test_explicit_session_id_disambiguates_matching_live_destinations(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    thread = store.get_or_create_session(SessionSource(platform=Platform.DISCORD,
        chat_id='333', thread_id='333', chat_type='thread', user_id='alice'))
    channel = store.get_or_create_session(SessionSource(platform=Platform.DISCORD,
        chat_id='333', chat_type='group', user_id='alice'))
    assert mirror.mirror_to_session('discord', '333', 'brief', user_id='alice', session_id=channel.session_id)
    assert _contents(tmp_path, channel.session_id) == ['brief']
    assert _contents(tmp_path, thread.session_id) == []


def test_replaced_route_cannot_receive_mirror(tmp_path, monkeypatch):
    import json
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    sid = _session(tmp_path)
    with sqlite3.connect(tmp_path/'state.db') as db:
        row = db.execute('SELECT session_key, entry_json FROM gateway_routing').fetchone()
        replacement = json.loads(row[1])
        replacement['session_id'] = 'new-session-not-yet-inserted'
        db.execute('UPDATE gateway_routing SET entry_json=? WHERE session_key=?', (json.dumps(replacement), row[0]))
    assert not mirror.mirror_to_session('discord', '111', 'transition', thread_id='222')
    assert _contents(tmp_path, sid) == []


def test_selection_and_write_hold_one_sqlite_lock(tmp_path, monkeypatch):
    from persistence.sqlite.conversation import messages as sqlite_messages
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    sid = _session(tmp_path)
    original = sqlite_messages._append_messages_in_transaction
    observed = []
    def race(holder, conn, session_id, messages):
        with sqlite3.connect(tmp_path/'state.db', timeout=0) as rival:
            try:
                rival.execute("INSERT INTO sessions(id,source,user_id,session_key,chat_id,thread_id,started_at) "
                              "VALUES('rival','discord','bob','rival-key','111','222',123)")
            except sqlite3.OperationalError as exc:
                observed.append('locked' in str(exc).lower())
            else:
                observed.append(False)
        return original(holder, conn, session_id, messages)
    monkeypatch.setattr(sqlite_messages, '_append_messages_in_transaction', race)
    assert mirror.mirror_to_session('discord','111','atomic',thread_id='222')
    assert observed == [True]
    assert _contents(tmp_path,sid) == ['atomic']


def test_conflicting_live_representations_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    sid = _session(tmp_path)
    with sqlite3.connect(tmp_path/'state.db') as db:
        db.execute("INSERT INTO sessions(id,source,user_id,session_key,chat_id,thread_id,started_at) "
                   "VALUES('other','discord','bob','other-key','111','222',123)")
        db.execute("INSERT INTO gateway_routing(scope,session_key,entry_json,updated_at) "
                   "VALUES(?,'other-key',?,123)", (str((tmp_path/'sessions').resolve()), '{"session_id":"other"}'))
    assert not mirror.mirror_to_session('discord','111','ambiguous',thread_id='222')
    assert _contents(tmp_path,sid) == []
    assert _contents(tmp_path,'other') == []
