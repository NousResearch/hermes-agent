"""A running multiplexer routes by an edited ``gateway.profile_routes`` without a restart."""
import types

from gateway.config import GatewayConfig
from gateway.profile_routing import match_profile_route


def _config(routes):
    return GatewayConfig.from_dict({"multiplex_profiles": True, "profile_routes": routes})


def _routed_profile(runner):
    """The profile ``GatewayRunner._profile_name_for_source`` would pick from the runner's live table."""
    matched = match_profile_route(runner.config.profile_routes, platform="webhook", guild_id=None,
                                  chat_id="webhook:ping:1", thread_id=None, parent_chat_id=None,
                                  adapter_profile=None, user_id="webhook:ping")
    return matched.profile if matched else None


def test_reconcile_publishes_the_edited_route_table_to_the_next_inbound_message(monkeypatch):
    from gateway import status
    from gateway.run_platform_reconcile import publish_profile_routes

    recorded = []
    monkeypatch.setattr(status, "publish_runtime_status", lambda **fields: recorded.append(fields))
    runner = types.SimpleNamespace(config=_config([]))
    assert _routed_profile(runner) is None

    fresh = _config([{"name": "ping", "platform": "webhook", "user_id": "webhook:ping", "profile": "acme"}])
    assert publish_profile_routes(runner, fresh) is True
    assert _routed_profile(runner) == "acme"
    assert recorded == [{"profile_routes": [
        {"name": "ping", "platform": "webhook", "profile": "acme", "enabled": True, "user_id": "webhook:ping"}]}]

    # An unchanged table is not re-published (every watcher tick with any config edit reaches here).
    assert publish_profile_routes(runner, fresh) is False
    assert len(recorded) == 1
