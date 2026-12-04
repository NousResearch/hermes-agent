"""A /restart a served profile received over the process Relay is answered through that Relay.

On a standalone named gateway the profile's own process held the Relay socket, so its "back online"
notice always found a transport. On a shared host only the primary holds the Relay
(``Platform.RELAY``) and a connector-routed profile (``source.profile`` stamped by the connector, no
local ``profile_routes`` entry) has an empty adapter map of its own. The marker written by the real
``_restart_notify_payload`` records that the command arrived over the Relay; the notice leaves
through the same socket, as the live reply did, only while the profile's OWN config (real
``load_gateway_config`` under its home) keeps the Relay enabled and it owns no bot on the platform.
"""
import json
from types import SimpleNamespace

import hermes_yaml as yaml
import pytest

from gateway.config import Platform, load_gateway_config
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.slash_commands import _restart_notify_payload
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

DM, OWNER, TEAM = "D0SAT0001", "U0SAT0001", "T0SAT0001"


class _Relay:
    def __init__(self):
        self.sent = []

    def fronts_platform(self, platform):
        return getattr(platform, "value", platform) == "slack"

    async def send_for_platform(self, platform, chat_id, content, metadata=None):
        self.sent.append((platform, chat_id, (metadata or {}).get("user_id")))
        return SimpleNamespace(success=True, message_id="relayed", error=None)


@pytest.fixture
def shared_host(tmp_path, monkeypatch):
    import gateway.run as gateway_run

    root = tmp_path / "root"
    home = root / "profiles" / "alice"
    home.mkdir(parents=True)
    monkeypatch.setattr(gateway_run, "_hermes_home", root)
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    monkeypatch.setenv("GATEWAY_RELAY_URL", "wss://connector.example/relay")
    monkeypatch.setenv("GATEWAY_RELAY_PLATFORMS", "slack")
    for var in ("SLACK_BOT_TOKEN", "SLACK_APP_TOKEN", "GATEWAY_RELAY_ALLOW_DIRECT_PLATFORMS"):
        monkeypatch.delenv(var, raising=False)

    def load(at):
        token = set_hermes_home_override(str(at))
        try:
            return load_gateway_config()
        finally:
            reset_hermes_home_override(token)

    def build(*, profile_cfg=None, owned=None):
        (root / "config.yaml").write_text(yaml.safe_dump({"gateway": {"multiplex_profiles": True}}),
                                          encoding="utf-8")
        (home / "config.yaml").write_text(yaml.safe_dump(profile_cfg or {}), encoding="utf-8")
        runner = object.__new__(GatewayRunner)
        runner.config = load(root)
        runner._profile_configs = {"alice": load(home)}
        runner.adapters = {Platform.RELAY: _Relay()}
        runner._profile_adapters = {"alice": {}}
        runner._profile_bot_platforms = dict(owned or {})
        runner._primary_profile_name = "default"
        runner.session_store = None
        runner._session_sources = None
        runner._running_agents = {}
        runner._restart_requested = False
        runner._restart_command_source = None
        runner._restart_notice_lock = None
        assert runner.config.platforms[Platform.RELAY].enabled, "the root keeps the Relay enabled"
        return runner, root

    return build


def _write_marker(root, *, relayed, profile="alice"):
    source = SessionSource(platform=Platform.SLACK, chat_id=DM, chat_type="dm", user_id=OWNER,
                           scope_id=TEAM, profile=profile, delivered_via_upstream_relay=relayed)
    event = MessageEvent(text="/restart", message_type=MessageType.TEXT, source=source, message_id="7")
    (root / ".restart_notify.json").write_text(json.dumps(_restart_notify_payload(event)))


@pytest.mark.asyncio
async def test_relayed_restart_of_a_connector_routed_profile_is_answered_through_the_relay(shared_host):
    runner, root = shared_host()
    _write_marker(root, relayed=True)

    assert await runner._send_restart_notification() == ("slack", DM, None)
    assert runner.adapters[Platform.RELAY].sent == [(Platform.SLACK, DM, OWNER)]
    assert not (root / ".restart_notify.json").exists()


@pytest.mark.asyncio
async def test_root_enabled_caller_disabled_relay_stays_off(shared_host):
    """The root's enabled Relay is not the caller's opt-in: ``platforms.relay.enabled: false`` in the
    requesting profile's own config keeps its notice off the Relay (kept for the TTL, never sent)."""
    runner, root = shared_host(profile_cfg={"platforms": {"relay": {"enabled": False}}})
    assert runner._profile_configs["alice"].platforms[Platform.RELAY].enabled is False
    _write_marker(root, relayed=True)

    assert await runner._send_restart_notification() is None
    assert runner.adapters[Platform.RELAY].sent == []
    assert (root / ".restart_notify.json").exists()


@pytest.mark.asyncio
async def test_native_origin_restart_never_borrows_the_relay(shared_host):
    """A marker that did not arrive over the Relay never borrows it (fail closed, kept for a reconnect)."""
    runner, root = shared_host()
    _write_marker(root, relayed=False)

    assert await runner._send_restart_notification() is None
    assert runner.adapters[Platform.RELAY].sent == []
    assert (root / ".restart_notify.json").exists()


@pytest.mark.asyncio
async def test_a_slack_bot_the_profile_owns_is_never_replaced_by_the_relay(shared_host):
    """Its own Slack bot is down: the notice waits for it instead of leaving through the Relay."""
    runner, root = shared_host(owned={"alice": {Platform.SLACK}})
    _write_marker(root, relayed=True)

    assert await runner._send_restart_notification() is None
    assert runner.adapters[Platform.RELAY].sent == []
