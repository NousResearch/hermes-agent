"""Host-wide home-channel notices reach a served profile's home through the process Relay.

``_served_home_channel_transports`` fans host notices (gateway online / planned restart, shutdown,
cron store, disk, grant) out to EVERY served profile's home channel through that profile's own
adapter map. On a standalone named gateway the profile's process held its own Relay socket. On a
shared host only the primary holds the Relay (``Platform.RELAY``), so a relay-fronted served profile
with no bot of its own was silently skipped (and a planned-restart marker that owes its home stays
pending forever).

The profile's own config (real ``load_gateway_config`` under its home, Relay URL in the env) decides
whether it rides the Relay, as cron's satellite rule does; only the Relay socket is a fake.
"""
from types import SimpleNamespace

import hermes_yaml as yaml
import pytest

from gateway.config import Platform, load_gateway_config
from gateway.run import GatewayRunner
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

ROOT_DM, DM, OWNER, TEAM = "D0ROOT0001", "D0SAT0001", "U0SAT0001", "T0SAT0001"


class _Relay:
    def __init__(self):
        self.sent = []

    def fronts_platform(self, platform):
        return getattr(platform, "value", platform) == "slack"

    async def send_for_platform(self, platform, chat_id, content, metadata=None):
        meta = metadata or {}
        self.sent.append((platform, chat_id, meta.get("user_id"), meta.get("scope_id")))
        return SimpleNamespace(success=True, message_id="relayed", error=None)


class _Native:
    def __init__(self):
        self.sent = []

    async def send(self, chat_id, content=None, metadata=None, **kw):
        self.sent.append(chat_id)
        return SimpleNamespace(success=True, message_id="native", error=None)


def _home_block(chat_id, user_id=None, scope_id=None):
    home = {"platform": "slack", "chat_id": chat_id, "name": "home"}
    home.update({k: v for k, v in (("user_id", user_id), ("scope_id", scope_id)) if v})
    return {"slack": {"home_channel": home}}


@pytest.fixture
def shared_host(tmp_path, monkeypatch):
    root = tmp_path / "root"
    home = root / "profiles" / "alice"
    home.mkdir(parents=True)
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    monkeypatch.setenv("GATEWAY_RELAY_URL", "wss://connector.example/relay")
    monkeypatch.setenv("GATEWAY_RELAY_PLATFORMS", "slack")
    for var in ("SLACK_BOT_TOKEN", "SLACK_APP_TOKEN", "GATEWAY_RELAY_ALLOW_DIRECT_PLATFORMS"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("gateway.drain_control.drain_notification_suppressed", lambda: False, raising=False)

    def build(*, profile_extra=None, own=None, owned=None):
        (root / "config.yaml").write_text(yaml.safe_dump(
            {"gateway": {"multiplex_profiles": True}, "platforms": _home_block(ROOT_DM)}), encoding="utf-8")
        profile_cfg = {"platforms": {**_home_block(DM, OWNER, TEAM), **(profile_extra or {})}}
        (home / "config.yaml").write_text(yaml.safe_dump(profile_cfg), encoding="utf-8")

        def load(at):
            token = set_hermes_home_override(str(at))
            try:
                return load_gateway_config()
            finally:
                reset_hermes_home_override(token)

        runner = object.__new__(GatewayRunner)
        runner.config = load(root)
        runner._profile_configs = {"alice": load(home)}
        runner.adapters = {Platform.RELAY: _Relay()}
        runner._profile_adapters = {"alice": dict(own or {})}
        runner._profile_bot_platforms = dict(owned or {})
        runner._primary_profile_name = "default"
        return runner

    return build


@pytest.mark.asyncio
async def test_online_notice_reaches_a_relay_fronted_profiles_own_home(shared_host):
    runner = shared_host()
    relay = runner.adapters[Platform.RELAY]

    await runner._send_home_channel_startup_notifications()

    assert sorted(relay.sent) == sorted([
        (Platform.SLACK, ROOT_DM, None, None),  # the launch profile, as before
        (Platform.SLACK, DM, OWNER, TEAM),      # the served profile's own home and owner
    ])


@pytest.mark.asyncio
async def test_a_profile_that_opted_out_of_the_relay_stays_out(shared_host):
    runner = shared_host(profile_extra={"relay": {"enabled": False}})
    relay = runner.adapters[Platform.RELAY]

    await runner._send_home_channel_startup_notifications()

    assert relay.sent == [(Platform.SLACK, ROOT_DM, None, None)]


@pytest.mark.asyncio
async def test_ownership_is_per_platform(shared_host):
    """A live bot on another platform does not hide the Relay for Slack; a Slack bot the profile owns
    that is down keeps its Slack home dark instead of borrowing the primary's Relay."""
    runner = shared_host(own={Platform.TELEGRAM: _Native()})
    await runner._send_home_channel_startup_notifications()
    assert sorted(runner.adapters[Platform.RELAY].sent) == sorted([
        (Platform.SLACK, ROOT_DM, None, None), (Platform.SLACK, DM, OWNER, TEAM)])

    runner = shared_host(own={Platform.TELEGRAM: _Native()}, owned={"alice": {Platform.TELEGRAM, Platform.SLACK}})
    await runner._send_home_channel_startup_notifications()
    assert runner.adapters[Platform.RELAY].sent == [(Platform.SLACK, ROOT_DM, None, None)]


@pytest.mark.asyncio
async def test_unfronted_platform_home_stays_dark(shared_host):
    runner = shared_host(profile_extra={"discord": {"home_channel": {
        "platform": "discord", "chat_id": "123", "name": "home"}}})
    relay = runner.adapters[Platform.RELAY]

    await runner._send_home_channel_startup_notifications()

    assert all(platform is Platform.SLACK for platform, *_ in relay.sent)


def test_standalone_launch_profile_transports_are_unchanged(shared_host):
    """Preservation: the launch profile's own home keeps resolving through the primary map."""
    runner = shared_host()
    runner._profile_configs = {}
    assert [(p, home.chat_id, t.is_relay) for p, _platform, _cfg, home, t in runner._served_home_channel_transports()] \
        == [(None, ROOT_DM, True)]


TG_DM = "5550001111"


def _telegram_host(tmp_path, monkeypatch, *, root_cfg, worker_cfg):
    from cron.scheduler_provider import _profile_cron_scope

    root = tmp_path / "custom"
    worker = root / "profiles" / "worker"
    worker.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(root))
    (root / "config.yaml").write_text(yaml.safe_dump(root_cfg), encoding="utf-8")
    (worker / "config.yaml").write_text(yaml.safe_dump(worker_cfg), encoding="utf-8")
    runner = object.__new__(GatewayRunner)
    runner._primary_profile_name = "default"
    runner._profile_bot_platforms = {}
    with _profile_cron_scope(root):
        runner.config = load_gateway_config()
    with _profile_cron_scope(worker):
        runner._profile_configs = {"worker": load_gateway_config()}
    return runner


class _TelegramRelay(_Relay):
    def fronts_platform(self, platform):
        return getattr(platform, "value", platform) == "telegram"


def _tg_home(chat_id=TG_DM, **extra):
    return {"platforms": {"telegram": {**extra, "home_channel": {
        "platform": "telegram", "chat_id": chat_id, "name": "home", "user_id": chat_id}}}}


@pytest.mark.asyncio
async def test_one_shared_relay_dm_gets_one_notice_and_settles_both_profiles(tmp_path, monkeypatch):
    """Root and served profile name the same Telegram DM, and both reach it through the one process
    Relay: one delivery identity, so one send, and both owed profile keys are discharged."""
    monkeypatch.setenv("GATEWAY_RELAY_URL", "wss://connector.example/relay")
    monkeypatch.setenv("GATEWAY_RELAY_PLATFORMS", "telegram")
    runner = _telegram_host(tmp_path, monkeypatch, root_cfg=_tg_home(), worker_cfg=_tg_home())
    relay = _TelegramRelay()
    runner.adapters, runner._profile_adapters = {Platform.RELAY: relay}, {"worker": {}}

    delivered = await runner._send_home_channel_startup_notifications()

    assert [chat for _p, chat, *_ in relay.sent] == [TG_DM]
    assert len(delivered) == 2
    # A replay that already delivered the root's key owes the profile nothing more.
    relay.sent.clear()
    root_key = next(key for key in delivered if not str(key[0]).startswith("worker:"))
    assert await runner._send_home_channel_startup_notifications(skip_targets={root_key}) == {
        key for key in delivered if key != root_key}
    assert relay.sent == []


@pytest.mark.asyncio
async def test_distinct_native_bots_still_each_notify_the_same_dm_id(tmp_path, monkeypatch):
    """Preservation (#118233): the same positive chat id under two bot tokens is two conversations."""
    monkeypatch.delenv("GATEWAY_RELAY_URL", raising=False)
    runner = _telegram_host(tmp_path, monkeypatch, root_cfg=_tg_home(enabled=True), worker_cfg=_tg_home(enabled=True))
    root_bot, worker_bot = _Native(), _Native()
    runner.adapters, runner._profile_adapters = {Platform.TELEGRAM: root_bot}, {"worker": {Platform.TELEGRAM: worker_bot}}

    await runner._send_home_channel_startup_notifications()

    assert (root_bot.sent, worker_bot.sent) == ([TG_DM], [TG_DM])


def _routed(chat_id=TG_DM, **route):
    return {"gateway": {"multiplex_profiles": True, "profile_routes": [
        {"platform": "telegram", "profile": "worker", "chat_id": chat_id, **route}]}}


@pytest.mark.asyncio
async def test_an_exactly_routed_home_rides_the_primarys_native_bot(tmp_path, monkeypatch):
    """The primary routes the served profile's home DM to it: the home notice leaves through the
    primary's native bot, the same target-scoped grant cron uses (no Relay on this host)."""
    monkeypatch.delenv("GATEWAY_RELAY_URL", raising=False)
    runner = _telegram_host(tmp_path, monkeypatch, root_cfg=_routed(), worker_cfg=_tg_home(enabled=True))
    native = _Native()
    runner.adapters, runner._profile_adapters = {Platform.TELEGRAM: native}, {"worker": {}}

    await runner._send_home_channel_startup_notifications()

    assert native.sent == [TG_DM]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["sibling-chat", "dropped-own-bot"])
async def test_the_native_grant_stays_target_scoped(tmp_path, monkeypatch, case):
    """A route for another chat lends nothing, and a Telegram bot the profile owns (down) is never
    replaced by the primary's."""
    monkeypatch.delenv("GATEWAY_RELAY_URL", raising=False)
    root_cfg = _routed(chat_id="5550002222") if case == "sibling-chat" else _routed()
    runner = _telegram_host(tmp_path, monkeypatch, root_cfg=root_cfg, worker_cfg=_tg_home(enabled=True))
    native = _Native()
    runner.adapters, runner._profile_adapters = {Platform.TELEGRAM: native}, {"worker": {}}
    if case == "dropped-own-bot":
        runner._profile_bot_platforms = {"worker": {Platform.TELEGRAM}}

    await runner._send_home_channel_startup_notifications()

    assert native.sent == []
