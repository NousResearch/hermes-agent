"""A /restart a served profile received over the process Relay is answered through that Relay.

On a standalone named gateway the profile's own process held the Relay socket, so its "back online"
notice always found a transport. On a shared host only the primary holds the Relay
(``Platform.RELAY``) and a connector-stamped profile (``source.profile`` set by the connector, no
local ``profile_routes`` entry) has an empty adapter map of its own. The marker written by the real
``_restart_notify_payload`` already records that the command arrived over the Relay; the notice must
leave through the same socket, the way the live reply to that command did.
"""
import json
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.slash_commands import _restart_notify_payload

DM, OWNER, TEAM = "D0SAT0001", "U0SAT0001", "T0SAT0001"


class _Relay:
    def __init__(self):
        self.sent = []

    def fronts_platform(self, platform):
        return getattr(platform, "value", platform) == "slack"

    async def send_for_platform(self, platform, chat_id, content, metadata=None):
        self.sent.append((platform, chat_id, (metadata or {}).get("user_id")))
        return SimpleNamespace(success=True, message_id="relayed", error=None)


class _Native:
    def __init__(self):
        self.sent = []

    async def send(self, chat_id, content=None, metadata=None, **kw):
        self.sent.append(chat_id)
        return SimpleNamespace(success=True, message_id="native", error=None)


def _runner(*, own=None):
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.RELAY: PlatformConfig(enabled=True)},
                                  multiplex_profiles=True)
    runner.adapters = {Platform.RELAY: _Relay()}
    runner._profile_adapters = {"alice": dict(own or {})}
    runner._profile_bot_platforms = {}
    runner._primary_profile_name = "default"
    runner.session_store = None
    runner._session_sources = None
    runner._running_agents = {}
    runner._restart_requested = False
    runner._restart_command_source = None
    runner._restart_notice_lock = None
    return runner


def _write_marker(home, *, relayed, profile="alice"):
    source = SessionSource(platform=Platform.SLACK, chat_id=DM, chat_type="dm", user_id=OWNER,
                           scope_id=TEAM, profile=profile, delivered_via_upstream_relay=relayed)
    event = MessageEvent(text="/restart", message_type=MessageType.TEXT, source=source, message_id="7")
    (home / ".restart_notify.json").write_text(json.dumps(_restart_notify_payload(event)))


@pytest.fixture
def home(tmp_path, monkeypatch):
    import gateway.run as gateway_run
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    return tmp_path


@pytest.mark.asyncio
async def test_relayed_restart_of_a_connector_routed_profile_is_answered_through_the_relay(home):
    runner = _runner()
    _write_marker(home, relayed=True)

    assert await runner._send_restart_notification() == ("slack", DM, None)
    assert runner.adapters[Platform.RELAY].sent == [(Platform.SLACK, DM, OWNER)]
    assert not (home / ".restart_notify.json").exists()


@pytest.mark.asyncio
async def test_relayed_restart_keeps_a_native_bot_the_profile_owns(home):
    """Native wins: a profile that owns a Slack bot answers through it, never the primary's Relay."""
    native = _Native()
    runner = _runner(own={Platform.SLACK: native})
    _write_marker(home, relayed=True)

    assert await runner._send_restart_notification() == ("slack", DM, None)
    assert native.sent == [DM]
    assert runner.adapters[Platform.RELAY].sent == []


@pytest.mark.asyncio
async def test_unrelayed_restart_of_a_profile_with_no_bot_stays_pending(home):
    """A marker that did not arrive over the Relay never borrows it (fail closed, kept for a reconnect)."""
    runner = _runner()
    _write_marker(home, relayed=False)

    assert await runner._send_restart_notification() is None
    assert runner.adapters[Platform.RELAY].sent == []
    assert (home / ".restart_notify.json").exists()
