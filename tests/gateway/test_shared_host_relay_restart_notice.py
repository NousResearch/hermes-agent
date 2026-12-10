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


@pytest.mark.asyncio
async def test_a_caller_that_muted_restart_notices_gets_none_over_the_relay(shared_host):
    """``gateway_restart_notification: false`` in the requester's own config holds on the Relay too."""
    runner, root = shared_host(profile_cfg={"platforms": {"slack": {"gateway_restart_notification": False}}})
    _write_marker(root, relayed=True)

    assert await runner._send_restart_notification() is None
    assert runner.adapters[Platform.RELAY].sent == []
    assert not (root / ".restart_notify.json").exists()  # suppressed: consumed, never retried


def _locally_routed(runner, root):
    """The operator also mapped the DM to alice at the root: her adapter map is the layered shared-bot
    map, which already holds the primary's Relay."""
    (root / "config.yaml").write_text(yaml.safe_dump({"gateway": {"multiplex_profiles": True, "profile_routes": [
        {"name": "owned-dm", "platform": "slack", "chat_id": DM, "profile": "alice"}]}}), encoding="utf-8")
    token = set_hermes_home_override(str(root))
    try:
        runner.config = load_gateway_config()
    finally:
        reset_hermes_home_override(token)
    runner.config._runtime_profile_homes = [("default", root), ("alice", root / "profiles" / "alice")]
    assert Platform.RELAY in runner._adapters_for_profile("alice")


@pytest.mark.asyncio
@pytest.mark.parametrize(("relayed", "caller_relay", "sent"), [
    pytest.param(True, True, True, id="relayed-caller-on"),
    pytest.param(True, False, False, id="relayed-caller-off"),
    pytest.param(False, True, False, id="native-origin"),
])
async def test_a_layered_map_holding_the_relay_still_obeys_the_caller(shared_host, relayed, caller_relay, sent):
    """Eligibility is the requester's, not the map's: a Relay the layered map already lent goes only
    to a Relay-origin marker of a caller whose own config keeps the Relay on."""
    runner, root = shared_host(profile_cfg={"platforms": {"relay": {"enabled": caller_relay}}})
    _locally_routed(runner, root)
    _write_marker(root, relayed=relayed)

    result = await runner._send_restart_notification()

    assert (result == ("slack", DM, None)) is sent and bool(runner.adapters[Platform.RELAY].sent) is sent


@pytest.mark.asyncio
async def test_a_caller_with_no_relay_block_inherits_the_hosts_relay(shared_host, monkeypatch):
    """Only an explicit ``enabled: false`` opts out: a requester whose config has no Relay block at
    all (the host's Relay is configured in the root YAML, not the env) is answered over it."""
    runner, root = shared_host()
    monkeypatch.delenv("GATEWAY_RELAY_URL")
    (root / "config.yaml").write_text(yaml.safe_dump({"gateway": {"multiplex_profiles": True}, "platforms": {
        "relay": {"enabled": True, "extra": {"relay_url": "wss://connector.example/relay"}}}}), encoding="utf-8")
    for name, at in (("default", root), ("alice", root / "profiles" / "alice")):
        token = set_hermes_home_override(str(at))
        try:
            loaded = load_gateway_config()
        finally:
            reset_hermes_home_override(token)
        if name == "default":
            runner.config = loaded
        else:
            runner._profile_configs = {"alice": loaded}
    assert runner.config.platforms[Platform.RELAY].enabled
    assert Platform.RELAY not in runner._profile_configs["alice"].platforms
    _write_marker(root, relayed=True)

    assert await runner._send_restart_notification() == ("slack", DM, None)
    assert runner.adapters[Platform.RELAY].sent == [(Platform.SLACK, DM, OWNER)]


class _NativeSlack:
    def __init__(self):
        self.sent = []

    async def send(self, chat_id, content=None, metadata=None, **kw):
        self.sent.append(chat_id)
        return SimpleNamespace(success=True, message_id="native", error=None)


def _root_slack(runner, root, *, enabled, routes=()):
    (root / "config.yaml").write_text(yaml.safe_dump({
        "gateway": {"multiplex_profiles": True, "profile_routes": list(routes)},
        "platforms": {"slack": {"enabled": enabled}}}), encoding="utf-8")
    for at in (root, root / "profiles" / "alice"):  # re-read both: no Relay env from here on
        token = set_hermes_home_override(str(at))
        try:
            loaded = load_gateway_config()
        finally:
            reset_hermes_home_override(token)
        if at == root:
            runner.config = loaded
        else:
            runner._profile_configs = {"alice": loaded}
    runner.config._runtime_profile_homes = [("default", root), ("alice", root / "profiles" / "alice")]


_OWN_SLACK = {"platforms": {"slack": {"enabled": True, "token": "xoxb-fake", "extra": {"app_token": "xapp-fake"}}}}


@pytest.mark.asyncio
@pytest.mark.parametrize("root_enabled", [True, False], ids=["root-slack-on", "root-slack-off"])
async def test_a_requesters_own_native_bot_answers_to_its_own_config(shared_host, monkeypatch, root_enabled):
    """The served requester's OWN live Slack bot is governed by its own config: the root disabling
    Slack for the root's bot does not veto it (as a standalone launch of the profile would send)."""
    runner, root = shared_host(profile_cfg=_OWN_SLACK, owned={"alice": {Platform.SLACK}})
    monkeypatch.delenv("GATEWAY_RELAY_URL")
    _root_slack(runner, root, enabled=root_enabled)
    assert runner._profile_configs["alice"].platforms[Platform.SLACK].enabled
    bot = runner._profile_adapters["alice"][Platform.SLACK] = _NativeSlack()
    _write_marker(root, relayed=False)

    assert await runner._send_restart_notification() == ("slack", DM, None)
    assert bot.sent == [DM] and not (root / ".restart_notify.json").exists()


@pytest.mark.asyncio
async def test_the_requesters_own_bot_still_obeys_its_mute(shared_host, monkeypatch):
    muted = {"platforms": {"slack": {**_OWN_SLACK["platforms"]["slack"], "gateway_restart_notification": False}}}
    runner, root = shared_host(profile_cfg=muted, owned={"alice": {Platform.SLACK}})
    monkeypatch.delenv("GATEWAY_RELAY_URL")
    _root_slack(runner, root, enabled=False)
    bot = runner._profile_adapters["alice"][Platform.SLACK] = _NativeSlack()
    _write_marker(root, relayed=False)

    assert await runner._send_restart_notification() is None
    assert bot.sent == [] and not (root / ".restart_notify.json").exists()  # suppressed: consumed


@pytest.mark.asyncio
async def test_a_borrowed_primary_bot_keeps_the_primarys_config(shared_host, monkeypatch):
    """Only the requester's own bot changes authority: the primary's Slack bot lent through a route
    stays governed by the root's config, so a root that disabled Slack does not send through it."""
    runner, root = shared_host()
    monkeypatch.delenv("GATEWAY_RELAY_URL")
    _root_slack(runner, root, enabled=False, routes=[
        {"name": "owned-dm", "platform": "slack", "chat_id": DM, "profile": "alice"}])
    primary = runner.adapters[Platform.SLACK] = _NativeSlack()
    assert runner._adapters_for_profile("alice").get(Platform.SLACK) is primary
    _write_marker(root, relayed=False)

    assert await runner._send_restart_notification() is None
    assert primary.sent == [] and (root / ".restart_notify.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("standalone", [False, True])
async def test_requester_notice_is_rendered_and_sent_in_its_owners_scope(shared_host, monkeypatch, standalone):
    from agent.i18n import reset_language_cache, t
    from cron.scheduler_provider import _profile_cron_scope
    from hermes_constants import get_hermes_home

    runner, root = shared_host(profile_cfg={**_OWN_SLACK, "display": {"language": "es"}},
                               owned={"alice": {Platform.SLACK}})
    monkeypatch.delenv("GATEWAY_RELAY_URL")
    _root_slack(runner, root, enabled=False)
    owner = root / "profiles" / "alice"
    sent = []

    class Recorder(_NativeSlack):
        async def send(self, chat_id, content=None, metadata=None, **kw):
            sent.append((get_hermes_home(), chat_id, content))
            return await super().send(chat_id, content, metadata=metadata, **kw)

    bot = runner._profile_adapters["alice"][Platform.SLACK] = Recorder()
    if standalone:
        runner.config = runner._profile_configs.pop("alice")
        runner._primary_profile_name, runner.adapters = "alice", {Platform.SLACK: bot}
        runner._profile_adapters = {}
        monkeypatch.setattr("gateway.run._hermes_home", owner)
    proc = owner if standalone else root
    monkeypatch.setenv("HERMES_HOME", str(proc))
    reset_language_cache()
    with _profile_cron_scope(owner):
        expected = t("gateway.startup.restarted")
    with _profile_cron_scope(root):
        assert expected != t("gateway.startup.restarted")
    _write_marker(proc, relayed=False)
    with _profile_cron_scope(proc):
        await runner._send_restart_notification()
    assert sent == [(owner, DM, expected)] and not (proc / ".restart_notify.json").exists()
