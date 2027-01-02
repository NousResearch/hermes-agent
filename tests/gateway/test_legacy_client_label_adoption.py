"""A phone app's self-labelled chat continues in Desktop; a plugin platform sharing the label is untouched.

The pre-authority ``hermes serve`` stored whatever ``source`` a client sent, so phone apps signed in
through the dashboard login left routeless rows labelled ``mobile``, ``ios`` and the like (#146814).
They are the owner's chats: Desktop's resume adopts them as writable conversations, while a third-party
WebUI's rows (its own agent writes them) still open read-only. The catalog plugin hermes-mobile
registers ``Platform('mobile')``; its routed chats keep their messaging route.
"""
from types import SimpleNamespace

import pytest

from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session

_CAPS = ['session:create', 'session:read', 'session:submit', 'session:control', 'session:approve',
         'session:respond']


async def _owner(tmp_path, monkeypatch, toolsets, seed=None):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.owner_identity import host_owner_subject
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': toolsets})
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _cached_agent_for=lambda route: None, _restored_source=lambda entry: entry.origin,
                             _delivery_adapter_for=lambda source: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    if seed is not None:
        # Rows that predate the authority: its boot repairs run over them, as on an upgraded install.
        seed(store.persistence, str(tmp_path))
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='first')
    desktop = AuthorityConnection(authority, object(), {'provider': 'local', 'user_id': host_owner_subject(),
        'profile_id': str(tmp_path), 'instance_id': 'first', 'capabilities': _CAPS})
    return store, desktop


@pytest.mark.asyncio
async def test_a_phone_apps_own_label_resumes_writable_and_a_webui_row_stays_read_only(tmp_path, monkeypatch):
    store, desktop = await _owner(tmp_path, monkeypatch, {'gui': []})
    db = store.persistence
    for sid, source, user_id in (('phone-mobile', 'mobile', None), ('phone-ios', 'ios', 'basic:admin'),
                                 ('webui-row', 'webui', None), ('teams-row', 'teams', None),
                                 ('curator-row', 'curator', None)):
        seed_session(db, sid, source, model='m', cwd=str(tmp_path), user_id=user_id)
        seed_messages(db, sid, {'role': 'user', 'content': 'hi from ' + sid})
        db.sessions.end(sid, 'ws_orphan_reap')
    # hermes-mobile installed registers Platform('mobile'): a routeless row with that label still adopts.
    from gateway.config import Platform
    Platform._add_pseudo_member('mobile')
    from hermes_cli.sessions_adopt import adoptable_sessions
    from persistence_assembly import store_location
    offered = {row.session_id for row in adoptable_sessions(store_location(db.scope))}
    assert {'phone-mobile', 'phone-ios'} <= offered and not offered & {'webui-row', 'teams-row', 'curator-row'}
    for i, sid in enumerate(('phone-mobile', 'phone-ios')):
        if sid == 'phone-mobile':
            # A metadata read first opens a read-only view; the resume then adopts it in place.
            await desktop.dispatch({'id': 50, 'method': 'session.info', 'params': {'session_id': sid}})
        resumed = await desktop.dispatch({'id': i, 'method': 'session.resume', 'params': {'session_id': sid}})
        assert resumed.get('result', {}).get('session_id') == sid, resumed
        assert [m['content'] for m in resumed['result']['messages']] == ['hi from ' + sid]
        sent = await desktop.dispatch({'id': 10 + i, 'method': 'prompt.submit',
                                       'params': {'session_id': sid, 'text': 'go on', 'submission_id': 's-' + sid}})
        assert 'error' not in sent, sent
        # Bound, it is the Desktop chat it resumes as; a second open still finds it.
        assert session_row(db, sid)['source'] == 'desktop'
        again = await desktop.dispatch({'id': 20 + i, 'method': 'session.resume', 'params': {'session_id': sid}})
        assert again.get('result', {}).get('session_id') == sid, again
    # A foreign writer's rows, a bundled plugin platform's label and automation stay read-only.
    for i, sid in enumerate(('webui-row', 'teams-row', 'curator-row')):
        await desktop.dispatch({'id': 30 + i, 'method': 'session.resume', 'params': {'session_id': sid}})
        sent = await desktop.dispatch({'id': 40 + i, 'method': 'prompt.submit',
                                       'params': {'session_id': sid, 'text': 'go on', 'submission_id': 's-' + sid}})
        assert (sent.get('error', {}).get('data') or {}).get('reason') == 'session_read_only', (sid, sent)
        assert session_row(db, sid)['source'] == sid.split('-')[0]


@pytest.mark.asyncio
async def test_a_plugin_platform_sharing_the_label_keeps_its_messaging_route(tmp_path, monkeypatch):
    from gateway.config import Platform
    from gateway.session import SessionSource

    store, desktop = await _owner(tmp_path, monkeypatch, {})
    Platform._add_pseudo_member('mobile')  # what the hermes-mobile plugin's platform registration yields
    entry = store.get_or_create_session(SessionSource(platform=Platform('mobile'), chat_id='device-1',
                                                      chat_type='dm', user_id='device-1'))
    seed_messages(store.persistence, entry.session_id, {'role': 'user', 'content': 'from the plugin app'})
    resumed = await desktop.dispatch({'id': 1, 'method': 'session.resume',
                                      'params': {'session_id': entry.session_id}})
    assert [m['content'] for m in resumed.get('result', {}).get('messages', [])] == ['from the plugin app'], resumed
    assert session_row(store.persistence, entry.session_id)['source'] == 'mobile'


@pytest.mark.asyncio
async def test_client_app_nous_stamped_history_accepts_sidebar_patch_and_rejects_routed(tmp_path, monkeypatch):
    """Regression for #159269: unrouted ios/mobile rows stamped with ``nous:...`` accept
    sidebar PATCH (archive/pin/rename) without 403 permission_denied, while routed rows stay rejected."""
    import httpx
    from fastapi import FastAPI
    from gateway.owner_identity import host_owner_subject
    from hermes_cli.web_routers.sessions import manage_router

    store, desktop = await _owner(tmp_path, monkeypatch, {'gui': []})
    db = store.persistence
    nous_stamp = 'nous:nas_user:12345678-1234-5678-1234-567812345678'
    seed_session(db, 'ios-nous', 'ios', model='m', cwd=str(tmp_path), user_id=nous_stamp)
    seed_session(db, 'mobile-nous', 'mobile', model='m', cwd=str(tmp_path), user_id=nous_stamp)
    seed_session(db, 'ios-foreign', 'ios', model='m', cwd=str(tmp_path), user_id='telegram:42')
    seed_session(db, 'ios-routed-key', 'ios', model='m', cwd=str(tmp_path), user_id=nous_stamp,
                 session_key='agent:main:ios:dm:1')
    seed_session(db, 'mobile-routed-chat', 'mobile', model='m', cwd=str(tmp_path), user_id=nous_stamp,
                 chat_id='device-1')

    app = FastAPI()
    app.state.auth_required = False
    app.state.session_authority = desktop.authority

    @app.middleware('http')
    async def _attach_native(request, call_next):
        request.state.native_http_principal = {
            'subject': host_owner_subject(),
            'profile_id': desktop.authority.profile_id,
            'instance_id': 'first',
        }
        return await call_next(request)

    app.include_router(manage_router)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
        archived = await client.patch('/api/sessions/ios-nous', json={
            'request_id': 'req-ios-archive', 'expected_revision': 0, 'archived': True})
        assert archived.status_code == 200, archived.text
        assert session_row(db, 'ios-nous')['archived'] == 1
        assert db.bindings.history_binding('ios-nous') is not None

        pinned_renamed = await client.patch('/api/sessions/mobile-nous', json={
            'request_id': 'req-mobile-pin', 'expected_revision': 0, 'pinned': True, 'title': 'Renamed Mobile'})
        assert pinned_renamed.status_code == 200, pinned_renamed.text
        assert session_row(db, 'mobile-nous')['pinned'] == 1
        assert session_row(db, 'mobile-nous')['title'] == 'Renamed Mobile'
        assert db.bindings.history_binding('mobile-nous') is not None

        foreign = await client.patch('/api/sessions/ios-foreign', json={
            'request_id': 'req-ios-foreign', 'expected_revision': 0, 'archived': True})
        assert foreign.status_code == 403 and foreign.json()['detail'] == 'permission_denied', foreign.text
        assert not session_row(db, 'ios-foreign')['archived']

    from gateway.session_persistence import owner_rule
    owner_subject = host_owner_subject()
    for i, (routed_sid, expected_source) in enumerate((('ios-routed-key', 'ios'), ('mobile-routed-chat', 'mobile'))):
        assert db.bindings.authorize_history(
            session_id=routed_sid, profile_id=desktop.authority.profile_id, subject=owner_subject,
            may_create=True, native_transport=True, owner=owner_rule(),
        ) is False
        assert db.bindings.history_binding(routed_sid) is None
        await desktop.dispatch({'id': 70 + i, 'method': 'session.resume', 'params': {'session_id': routed_sid}})
        sent = await desktop.dispatch({'id': 80 + i, 'method': 'prompt.submit',
                                       'params': {'session_id': routed_sid, 'text': 'go on', 'submission_id': 's-' + routed_sid}})
        assert (sent.get('error', {}).get('data') or {}).get('reason') == 'session_read_only', (routed_sid, sent)
        assert session_row(db, routed_sid)['source'] == expected_source


@pytest.mark.asyncio
async def test_minted_shaped_client_label_rows_stay_keyless_and_adoptable(tmp_path, monkeypatch):
    """Minted-shaped mobile/ios rows keep keyless adoption: boot recovery may not key a client-app
    row, or ``client_history_row`` would stop adopting it (#149905)."""
    def seed(db, home):
        from gateway.config import Platform
        Platform._add_pseudo_member('mobile')  # what the hermes-mobile plugin's platform registration yields
        for sid, source in (('20250101_090000_aa11bb', 'mobile'), ('20250101_090001_cc22dd', 'ios')):
            seed_session(db, sid, source, model='m', cwd=home)
            seed_messages(db, sid, {'role': 'user', 'content': 'hi from ' + sid})
            db.sessions.end(sid, 'ws_orphan_reap')

    store, desktop = await _owner(tmp_path, monkeypatch, {'gui': []}, seed=seed)
    db = store.persistence
    minted = (('20250101_090000_aa11bb', 'mobile'), ('20250101_090001_cc22dd', 'ios'))
    for sid, _source in minted:
        assert session_row(db, sid)['session_key'] is None  # boot recovery left the client row keyless
    sid, _source = minted[0]
    resumed = await desktop.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': sid}})
    assert resumed.get('result', {}).get('session_id') == sid, resumed
    assert [m['content'] for m in resumed['result']['messages']] == ['hi from ' + sid], resumed
    sent = await desktop.dispatch({'id': 2, 'method': 'prompt.submit',
                                   'params': {'session_id': sid, 'text': 'go on', 'submission_id': 's-' + sid}})
    assert 'error' not in sent, sent
    row = session_row(db, sid)
    assert row['source'] == 'desktop'  # adopted, it is the Desktop chat it resumes as
    assert ':local:' in row['session_key'] and row['session_key'] != sid  # the adoption pipeline's own route
    again = await desktop.dispatch({'id': 3, 'method': 'session.resume', 'params': {'session_id': sid}})
    assert again.get('result', {}).get('session_id') == sid, again
