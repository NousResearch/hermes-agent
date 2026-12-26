"""A held route is promoted once its plugin platform is registered, even if nothing has constructed
``Platform(name)`` yet (until then wakes for that route were refused ``not_found``)."""
import json
import pytest
from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore

KEY = ('agent:worker:example_rooms:dm:example_rooms:room:7:'
       'example_rooms:room:7')
CHAT = 'example_rooms:room:7'


def _live_row(base):
    row = dict(base)
    row.update(session_key=KEY, session_id='sid-7', platform='example_rooms', chat_type='dm')
    for k in ('chat_id', 'thread_id'):
        row.pop(k, None)
    row['origin'] = {'platform': 'example_rooms', 'chat_id': CHAT, 'chat_name': 'x', 'chat_type': 'dm',
                     'user_id': '43', 'user_name': 'worker', 'thread_id': CHAT, 'chat_topic': None, 'profile': 'worker'}
    return row


def _unregister(value):
    member = Platform._value2member_map_.pop(value, None)
    if member is not None:
        Platform._member_map_.pop(member._name_, None)


@pytest.mark.parametrize('materialised', [True, False])
def test_route_resolves_for_registered_plugin_platform(tmp_path, materialised):
    from gateway.platform_registry import PlatformEntry, platform_registry
    from gateway.session_detached import route_entry
    from persistence_assembly import open_persistence, profile_scope
    with open_persistence(profile_scope()) as db:
        store = SessionStore(tmp_path / 'sessions', GatewayConfig())
        live = store.get_or_create_session(SessionSource(platform=Platform.TELEGRAM, chat_id='t1'))
        db.routing.upsert_routing_entry(KEY, json.dumps(_live_row(live.to_dict())), routing_scope=store._routing_scope())
        _unregister('example_rooms')
        restarted = SessionStore(store.sessions_dir, GatewayConfig())
        restarted._ensure_loaded()
        assert KEY in (getattr(restarted, '_unparsed_routes', None) or {}), 'row not held while unregistered'
        platform_registry.register(PlatformEntry(name='example_rooms', label='Rooms', adapter_factory=lambda c: None,
                                                 check_fn=lambda: True, source='plugin'))
        try:
            if materialised:
                Platform('example_rooms')
            from types import SimpleNamespace
            auth = SimpleNamespace(runner=SimpleNamespace(session_store=restarted))
            e = route_entry(auth, KEY)
            assert e is not None and e.session_id == 'sid-7'
            assert KEY not in restarted._unparsed_routes
        finally:
            platform_registry.unregister('example_rooms') if hasattr(platform_registry, 'unregister') else None
            _unregister('example_rooms')
