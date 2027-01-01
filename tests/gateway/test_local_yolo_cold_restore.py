"""An explicit /yolo OFF on a local session survives a cold owner restore of its creation receipt."""
from types import SimpleNamespace

import pytest


@pytest.mark.asyncio
async def test_cold_restore_keeps_the_persisted_yolo_toggle_and_untoggled_follows_launch(tmp_path, monkeypatch):
    from gateway import run
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session, local_session_info
    from gateway.session_managed_worker import _session_yolo
    from approval.gate import clear_session

    monkeypatch.setattr(run, '_load_gateway_config', lambda: {'platform_toolsets': {'cli': []}})
    def runner():
        store = SessionStore(tmp_path / 'sessions', GatewayConfig())
        return SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False)
    first = runner()
    authority = await initialize_session_authority(first, profile_id='fixture', instance_id='first')
    actor = SessionActor('owner', 'fixture', frozenset({'session:create', 'session:read'}), 'socket')
    params = {'source': 'cli', 'cwd': str(tmp_path), 'model': 'frozen', 'toolsets': []}
    revoked = create_local_session(authority, actor, {**params, 'request_id': 'revoked'})
    untouched = create_local_session(authority, actor, {**params, 'request_id': 'untouched'})
    revoked_route = authority.sessions[revoked.session_id].route
    untouched_route = authority.sessions[untouched.session_id].route
    enabled = create_local_session(authority, actor, {**params, 'request_id': 'enabled'})
    enabled_route = authority.sessions[enabled.session_id].route
    assert first.session_store.set_session_yolo(enabled_route, True)
    launched = create_local_session(authority, actor, {**params, 'request_id': 'launched', 'yolo': True})
    launched_route = authority.sessions[launched.session_id].route
    assert first.session_store.set_session_yolo(launched_route, False)
    assert first.session_store.set_session_yolo(revoked_route, False)  # owner `/yolo off` on a --yolo launch

    second = runner()  # idle exit, then `hermes -c`: a fresh owner over the same state.db
    cold = await initialize_session_authority(second, profile_id='fixture', instance_id='second')
    assert {revoked.session_id, untouched.session_id} <= set(cold.sessions)
    launch = SimpleNamespace(yolo=True)
    second._cached_agent_for = lambda _route: None
    second._adapter_for_source = lambda source: second.adapters.get(source.platform)
    try:
        # What a reopened chat shows before its first turn is what that turn will run under.
        for ref, route in ((enabled, enabled_route), (launched, launched_route), (untouched, untouched_route)):
            shown = local_session_info(cold, ref)['yolo']
            assert shown is (ref is enabled)
            assert shown is _session_yolo(cold, route, SimpleNamespace(yolo=ref is launched))
            clear_session(route)
        assert second.session_store.lookup_by_session_key(revoked_route).yolo is False
        assert _session_yolo(cold, revoked_route, launch) is False, 'cold restore revived a revoked --yolo'
        assert second.session_store.lookup_by_session_key(untouched_route).yolo is None
        assert _session_yolo(cold, untouched_route, launch) is True, 'an untoggled entry lost the launch --yolo'
    finally:
        clear_session(revoked_route)
        clear_session(untouched_route)
        clear_session(enabled_route)
        clear_session(launched_route)
