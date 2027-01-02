"""A minted-shaped row resumes on the route its own evidence proves, never on its transcript id (#149905).

Two pre-authority shapes meet this store after an upgrade:

* A local surface's row (``desktop``, ``tui``) whose ``origin_json`` is the agent's provenance
  record: no chat identity, a platform no messaging lane answers to. ``session.resume`` adopts it
  as the owner's local history (``gateway/session_local_migration.py``) and binds the local surface
  route that pipeline always wrote -- never a messaging route, never the row's own id. A local row
  whose origin_json instead names a real chat keeps its own authority: refused as before.
* A messaging row (``telegram``, ...) that lost its ``session_key``: the boot backfill
  (``gateway/session_backfills/legacy_rows.py::backfill_route_evidence_keys``) re-derives the route
  from the row's own ``origin_json`` when it names a chat, and leaves every other row keyless, so a
  phone app's keyless adoption (``client_history_row``) stays intact.
"""
import json
from types import SimpleNamespace

import pytest

from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

_CAPS = ['session:create', 'session:read', 'session:submit', 'session:control', 'session:approve',
         'session:respond']


def _origin(platform, chat_id=None, **extra):
    """The provenance ``origin_json`` the agent writes for a session row (``run_agent._gateway_origin_json``)."""
    origin = {'platform': platform, 'chat_id': chat_id, 'chat_name': None, 'chat_type': 'dm',
              'user_id': None, 'user_name': None, 'thread_id': None}
    origin.update(extra)
    return json.dumps(origin)


def _seeded(db, session_id, source, home, origin_json=None):
    """The ended legacy row a pre-authority build left behind, with one transcript message. A cell no
    interface verb writes (an ``origin_json`` that does not decode) goes in through the raw test holder."""
    corrupt = origin_json is not None and not isinstance(_decoded(origin_json), dict)
    seed_session(db, session_id, source, model='m', cwd=home,
                 origin_json=None if corrupt else origin_json)
    if corrupt:
        from tests.fixtures.storage_holder import raw_holder
        raw_holder(db)._execute_write(lambda conn: conn.execute(
            'UPDATE sessions SET origin_json = ? WHERE id = ?', (origin_json, session_id)))
    seed_messages(db, session_id, {'role': 'user', 'content': 'hi from ' + session_id})
    db.sessions.end(session_id, 'ws_orphan_reap')
    return session_id


def _decoded(origin_json):
    try:
        return json.loads(origin_json)
    except ValueError:
        return None


async def _authority(tmp_path, monkeypatch, toolsets, seed):
    """The store, the seeded rows, an initialized authority and a native Desktop connection over them.

    The rows exist before ``initialize_session_authority`` so its boot repairs run over them, like an
    upgraded install's do."""
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.owner_identity import host_owner_subject
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': toolsets})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    seed(store.persistence, str(tmp_path))
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None, _restored_source=lambda entry: entry.origin,
                             _delivery_adapter_for=lambda source: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='first')
    desktop = AuthorityConnection(authority, object(), {'provider': 'local', 'user_id': host_owner_subject(),
        'profile_id': str(tmp_path), 'instance_id': 'first', 'capabilities': _CAPS})
    return store, store.persistence, desktop


@pytest.mark.asyncio
async def test_resume_adopts_desktop_row_with_provenance_origin_json(tmp_path, monkeypatch):
    """The reported shape: a minted desktop row whose origin_json is provenance only resumes as the
    owner's local history on the local surface route -- never a messaging key, never the row id."""
    sid = '20261023_085227_4d08f5'

    def seed(db, home):
        _seeded(db, sid, 'desktop', home, origin_json=_origin('desktop', None, user_id='uid:501'))

    _store, db, desktop = await _authority(tmp_path, monkeypatch, {'gui': []}, seed)
    resumed = await desktop.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': sid}})
    assert resumed.get('result', {}).get('session_id') == sid, resumed
    assert [m['content'] for m in resumed['result']['messages']] == ['hi from ' + sid], resumed
    sent = await desktop.dispatch({'id': 2, 'method': 'prompt.submit',
                                   'params': {'session_id': sid, 'text': 'go on', 'submission_id': 's-' + sid}})
    assert 'error' not in sent, sent
    row = session_row(db, sid)
    assert row['source'] == 'desktop'  # the row keeps its provenance label
    assert row['session_key'] and ':local:' in row['session_key']  # the local surface route adoption binds
    assert row['session_key'] != sid  # never the blind transcript-id stamp
    assert row['session_key'].split(':')[2] == 'local'  # the key's platform slot is no messaging lane
    assert row['chat_id'] == sid  # the local catch-up owner id the adoption pipeline writes
    again = await desktop.dispatch({'id': 3, 'method': 'session.resume', 'params': {'session_id': sid}})
    assert again.get('result', {}).get('session_id') == sid, again


@pytest.mark.asyncio
@pytest.mark.parametrize('source', ['desktop', 'tui'])
async def test_resume_refuses_local_row_with_route_evidence_origin(tmp_path, monkeypatch, source):
    """A local row whose origin_json names a real chat is nobody's unrouted local history: the resume
    still refuses it and nothing keys the row."""
    sid = '20261023_085228_e01a2b'

    def seed(db, home):
        _seeded(db, sid, source, home, origin_json=_origin('telegram', '424242'))

    _store, db, desktop = await _authority(tmp_path, monkeypatch, {}, seed)
    resumed = await desktop.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': sid}})
    assert (resumed.get('error', {}).get('data') or {}).get('reason') == 'not_found', resumed
    row = session_row(db, sid)
    assert row['session_key'] is None and row['chat_id'] is None


@pytest.mark.asyncio
async def test_route_recovery_restores_route_from_origin_json_evidence(tmp_path, monkeypatch):
    """A keyless minted messaging row whose own origin_json names a chat regains that real route."""
    sid = '20261023_085229_f47ac1'
    origin = _origin('telegram', '424242', user_id='u-1')

    def seed(db, home):
        _seeded(db, sid, 'telegram', home, origin_json=origin)

    _store, db, desktop = await _authority(tmp_path, monkeypatch, {}, seed)
    # The expected value from the store's own key builder (the twins the publish path uses), the
    # same source the recovery stamps with -- the route its evidence proves, not the transcript id.
    from session_rules.route_entries import Platform, SessionSource, build_session_key
    origin_dict = json.loads(origin)
    expected = build_session_key(SessionSource(platform=Platform(origin_dict['platform']),
                                               chat_id=origin_dict['chat_id'],
                                               chat_type=origin_dict['chat_type'],
                                               user_id=origin_dict['user_id']), profile=None)
    assert expected == 'agent:main:telegram:dm:424242' and expected != sid
    row = session_row(db, sid)
    assert row['session_key'] == expected, row  # the route its evidence proves, not the transcript id
    resumed = await desktop.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': sid}})
    assert resumed.get('result', {}).get('session_id') == sid, resumed
    assert [m['content'] for m in resumed['result']['messages']] == ['hi from ' + sid], resumed


@pytest.mark.asyncio
@pytest.mark.parametrize('origin_json', [None, _origin('telegram', None, user_id='u-2'), 'not-json{{{'])
async def test_route_recovery_never_fabricates_without_evidence(tmp_path, monkeypatch, origin_json):
    """A messaging row with no origin or no chat identity in it gains no key: not its id, not a
    route reconstructed from a null chat_id."""
    sid = '20261023_085230_9b1d0c'

    def seed(db, home):
        _seeded(db, sid, 'telegram', home, origin_json=origin_json)

    _store, db, desktop = await _authority(tmp_path, monkeypatch, {}, seed)
    row = session_row(db, sid)
    assert row['session_key'] is None and row['chat_id'] is None
    await desktop.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': sid}})
    sent = await desktop.dispatch({'id': 2, 'method': 'prompt.submit',
                                   'params': {'session_id': sid, 'text': 'go on', 'submission_id': 's-' + sid}})
    assert (sent.get('error', {}).get('data') or {}).get('reason') == 'session_read_only', sent
    assert session_row(db, sid)['session_key'] is None


@pytest.mark.asyncio
async def test_route_recovery_skips_when_route_held_by_another_row(tmp_path, monkeypatch):
    """The chat moved on to a newer conversation: recovering the old transcript's route would hijack
    the lane, so the keyless row stays keyless."""
    sid = '20261023_085231_5c3e9a'
    held = 'agent:main:telegram:dm:777001'

    def seed(db, home):
        _seeded(db, sid, 'telegram', home, origin_json=_origin('telegram', '777001'))
        seed_session(db, 'newer-telegram', 'telegram', model='m', cwd=home, session_key=held, chat_id='777001')

    _store, db, _desktop = await _authority(tmp_path, monkeypatch, {}, seed)
    assert session_row(db, sid)['session_key'] is None  # the lane belongs to the newer conversation
    assert session_row(db, 'newer-telegram')['session_key'] == held


@pytest.mark.asyncio
async def test_client_label_row_with_chat_evidence_origin_keeps_its_keyless_adoption(tmp_path, monkeypatch):
    """A phone app's own label is never a stamp candidate, even when its stored origin_json names a
    chat: the explicit client-label exclusion keeps the keyless-adoption contract intact (the
    maintainer review's mobile/ios regression). The labels cache is primed before the plugin's
    platform registration, exactly the shipped order the ``_messaging_labels`` cache documents."""
    from gateway.config import Platform
    from gateway.session_persistence import owner_rule

    owner_rule()  # prime the messaging-labels cache: the shipped platforms, pre-registration
    Platform._add_pseudo_member('mobile')  # what the hermes-mobile plugin's platform registration yields
    sid = '20261023_085233_c41d66'

    def seed(db, home):
        _seeded(db, sid, 'mobile', home, origin_json=_origin('telegram', '424242'))

    _store, db, _desktop = await _authority(tmp_path, monkeypatch, {}, seed)
    row = session_row(db, sid)
    assert row['session_key'] is None and row['chat_id'] is None  # never stamped from stored evidence


@pytest.mark.asyncio
@pytest.mark.parametrize('source', ['webhook', 'relay'])
async def test_automation_and_relay_labels_gain_no_route_from_their_origin(tmp_path, monkeypatch, source):
    """Automation transports and the relay fronting label pass the messaging-platform lookup but are
    never chats: none of them is stamped from its stored origin_json, whatever chat it names."""
    sid = {'webhook': '20261023_085234_d92b07', 'relay': '20261023_085234_e03c18'}[source]

    def seed(db, home):
        _seeded(db, sid, source, home, origin_json=_origin('telegram', '424242'))

    _store, db, _desktop = await _authority(tmp_path, monkeypatch, {}, seed)
    row = session_row(db, sid)
    assert row['session_key'] is None and row['chat_id'] is None


@pytest.mark.asyncio
async def test_route_recovery_skips_when_the_key_builder_has_no_member_for_the_origin(tmp_path, monkeypatch):
    """A plugin platform the rules-side key builder has no member for cannot be keyed from stored
    evidence: the row is skipped, never guessed, and the next live message on that chat re-stamps it."""
    sid = '20261023_085235_fa4d21'

    def seed(db, home):
        _seeded(db, sid, 'telegram', home, origin_json=_origin('steambridge', '424242'))

    _store, db, _desktop = await _authority(tmp_path, monkeypatch, {}, seed)
    row = session_row(db, sid)
    assert row['session_key'] is None and row['chat_id'] is None


def test_route_recovery_skips_stores_without_profile(tmp_path, _isolate_hermes_home):
    """A store outside the profile tree has no derivable owner: the recovery writes nothing."""
    store = storage_handle(tmp_path / 'elsewhere')
    _seeded(store, '20261023_085232_7a8b9c', 'telegram', str(tmp_path / 'elsewhere'),
            origin_json=_origin('telegram', '424242'))
    from gateway.session_backfills.legacy_rows import backfill_route_evidence_keys

    assert backfill_route_evidence_keys(store) == 0
    assert session_row(store, '20261023_085232_7a8b9c')['session_key'] is None
