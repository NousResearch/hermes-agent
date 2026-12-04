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
from tests.waiting import async_wait_until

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


def _telegram_host(tmp_path, monkeypatch, *, root_cfg, worker_cfg, name="worker"):
    from cron.scheduler_provider import _profile_cron_scope
    from hermes_cli.profiles import validate_profile_name

    validate_profile_name(name)
    root = tmp_path / "custom"
    worker = root / "profiles" / name
    worker.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr("gateway.run._hermes_home", root)  # the planned marker's reader
    (root / "config.yaml").write_text(yaml.safe_dump(root_cfg), encoding="utf-8")
    (worker / "config.yaml").write_text(yaml.safe_dump(worker_cfg), encoding="utf-8")
    runner = object.__new__(GatewayRunner)
    runner._primary_profile_name = "default"
    runner._profile_bot_platforms = {}
    with _profile_cron_scope(root):
        runner.config = load_gateway_config()
    with _profile_cron_scope(worker):
        runner._profile_configs = {name: load_gateway_config()}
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
    # A receipt proves only its own target: it never recorded WHICH bot reached this DM, so a pass
    # that finds only the root's key still owes (and sends) the profile's notice.
    relay.sent.clear()
    root_key = next(key for key in delivered if not str(key[0]).startswith("worker:"))
    assert await runner._send_home_channel_startup_notifications(skip_targets={root_key}) == {
        key for key in delivered if key != root_key}
    assert [chat for _p, chat, *_ in relay.sent] == [TG_DM]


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


# --- Planned-restart marker accounting: who sent, not who was owed --------------------------------
# Real ``write_planned_restart_marker`` + ``_replay_pending_planned_restart_notification`` (marker
# write, partial save, read back, unlink); only the bots are fakes.

def _with_relay(cfg):
    cfg.setdefault("platforms", {})["relay"] = {"enabled": True, "extra": {"relay_url": "wss://connector.invalid/relay"}}
    return cfg


def _planned_marker(tmp_path, delivered=None):
    import json

    from gateway.restart_notice import write_planned_restart_marker

    write_planned_restart_marker()
    marker = tmp_path / "custom" / ".restart_pending.json"
    assert marker.is_file()
    if delivered is not None:  # a receipt from an earlier pass: the shape every marker has carried
        marker.write_text(json.dumps({**json.loads(marker.read_text()), "delivered_targets": delivered}))
    return marker


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["relay", "worker"])
async def test_a_profiles_own_bot_is_never_the_shared_relay(tmp_path, monkeypatch, name):
    """``relay`` is a legal profile name. Its own Telegram bot and the root's process Relay reaching
    the same DM id are two conversations whatever the profile is called: each sends once."""
    monkeypatch.delenv("GATEWAY_RELAY_URL", raising=False)
    runner = _telegram_host(tmp_path, monkeypatch, name=name, root_cfg=_with_relay(_tg_home(enabled=True)),
                            worker_cfg=_tg_home(enabled=True, token="12345:synthetic"))
    assert Platform.TELEGRAM in runner._profile_configs[name].get_connected_platforms()
    relay, own = _TelegramRelay(), _Native()
    runner.adapters, runner._profile_adapters = {Platform.RELAY: relay}, {name: {Platform.TELEGRAM: own}}
    marker = _planned_marker(tmp_path)

    await runner._replay_pending_planned_restart_notification()

    assert ([chat for _p, chat, *_ in relay.sent], own.sent, marker.exists()) == ([TG_DM], [TG_DM], False)


@pytest.mark.asyncio
async def test_a_borrowed_primary_bot_sends_once_and_settles_both_profiles(tmp_path, monkeypatch):
    """Root's home and the exactly routed served home are the same DM on the primary's one native bot:
    one conversation, so one send, and the real marker is discharged for both owed keys."""
    monkeypatch.delenv("GATEWAY_RELAY_URL", raising=False)
    root_cfg = {**_tg_home(enabled=True, token="54321:synthetic"), **_routed()}
    runner = _telegram_host(tmp_path, monkeypatch, root_cfg=root_cfg, worker_cfg=_tg_home(enabled=True))
    native = _Native()
    runner.adapters, runner._profile_adapters = {Platform.TELEGRAM: native}, {"worker": {}}
    marker = _planned_marker(tmp_path)

    await runner._replay_pending_planned_restart_notification()

    assert (native.sent, marker.exists()) == ([TG_DM], False)


class _FlakyRelay(_TelegramRelay):
    ready = False

    async def send_for_platform(self, *args, **kw):
        if not self.ready:
            return SimpleNamespace(success=False, error="not ready", message_id=None)
        return await super().send_for_platform(*args, **kw)


@pytest.mark.asyncio
async def test_a_receipt_never_credits_the_sender_that_is_up_now(tmp_path, monkeypatch):
    """First pass: root's native DM notice lands, the served profile's Relay notice is refused. The
    receipt says root's target was reached, not by which bot; with the native bot gone and the Relay
    ready, the replay still owes the profile its notice and sends it."""
    import json

    monkeypatch.delenv("GATEWAY_RELAY_URL", raising=False)
    runner = _telegram_host(tmp_path, monkeypatch, root_cfg=_with_relay(_tg_home(enabled=True, token="54321:synthetic")),
                            worker_cfg=_tg_home(enabled=True))
    native, relay = _Native(), _FlakyRelay()
    runner.adapters, runner._profile_adapters = {Platform.RELAY: relay, Platform.TELEGRAM: native}, {"worker": {}}
    marker = _planned_marker(tmp_path)

    await runner._replay_pending_planned_restart_notification()
    assert json.loads(marker.read_text())["delivered_targets"] == [["telegram", TG_DM, None]]
    assert (native.sent, relay.sent) == ([TG_DM], [])

    del runner.adapters[Platform.TELEGRAM]
    relay.ready = True
    await runner._replay_pending_planned_restart_notification()

    assert ([chat for _p, chat, *_ in relay.sent], native.sent, marker.exists()) == ([TG_DM], [TG_DM], False)


@pytest.mark.asyncio
@pytest.mark.parametrize("receipt, sends", [
    ([["telegram", TG_DM, None]], 1),                               # covers the root's own target only
    ([["telegram", TG_DM, None], ["worker:telegram", TG_DM, None]], 0),
], ids=["root-only", "both"])
async def test_a_legacy_receipt_covers_exactly_its_own_target(tmp_path, monkeypatch, receipt, sends):
    monkeypatch.delenv("GATEWAY_RELAY_URL", raising=False)
    runner = _telegram_host(tmp_path, monkeypatch, root_cfg=_with_relay(_tg_home(enabled=True)),
                            worker_cfg=_tg_home(enabled=True))
    relay = _TelegramRelay()
    runner.adapters, runner._profile_adapters = {Platform.RELAY: relay}, {"worker": {}}
    marker = _planned_marker(tmp_path, delivered=receipt)

    await runner._replay_pending_planned_restart_notification()

    assert (len(relay.sent), marker.exists()) == (sends, False)


@pytest.mark.asyncio
async def test_a_shared_group_receipt_still_covers_every_profile(tmp_path, monkeypatch):
    """Preservation: a group chat is one destination whatever bot reaches it, so a receipt for the
    root's group home settles the served profile's identical group home without a second post."""
    group = "-1005550001111"
    monkeypatch.delenv("GATEWAY_RELAY_URL", raising=False)
    runner = _telegram_host(tmp_path, monkeypatch, root_cfg=_with_relay(_tg_home(group, enabled=True)),
                            worker_cfg=_tg_home(group, enabled=True))
    relay = _TelegramRelay()
    runner.adapters, runner._profile_adapters = {Platform.RELAY: relay}, {"worker": {}}
    marker = _planned_marker(tmp_path, delivered=[["telegram", group, None]])

    await runner._replay_pending_planned_restart_notification()

    assert (relay.sent, marker.exists()) == ([], False)


# --- Retiring a served profile's bot at runtime -----------------------------------------------------

class _Teardown(_Native):
    disconnected = False
    token = ""

    async def disconnect(self):
        self.disconnected = True

    async def cancel_background_tasks(self):
        pass


def _retire_host(tmp_path, monkeypatch):
    from cron.scheduler_provider import _profile_cron_scope

    monkeypatch.delenv("GATEWAY_RELAY_URL", raising=False)
    root_cfg = {**_routed(), "platforms": {"telegram": {"enabled": True, "token": "12345:primary"}}}
    runner = _telegram_host(tmp_path, monkeypatch, root_cfg=root_cfg,
                            worker_cfg=_tg_home(enabled=True, token="54321:satellite"))
    home = tmp_path / "custom" / "profiles" / "worker"
    primary, bot = _Teardown(), _Teardown()
    runner.adapters, runner._running_agents = {Platform.TELEGRAM: primary}, {}
    runner._profile_adapters = {"worker": {Platform.TELEGRAM: bot}}
    claimed = {}
    assert runner._claim_secondary_platform("worker", home, Platform.TELEGRAM, bot, claimed) is not None
    with _profile_cron_scope(home):
        build = runner._secondary_build_print(home, Platform.TELEGRAM, runner._profile_configs["worker"].platforms[Platform.TELEGRAM])
    runner._profile_build_prints = {"worker": {Platform.TELEGRAM: build}}

    async def retire(worker_cfg):
        (home / "config.yaml").write_text(yaml.safe_dump(worker_cfg), encoding="utf-8")
        with _profile_cron_scope(home):
            runner._profile_configs["worker"] = load_gateway_config()
        await runner._retire_stale_profile_platforms("worker", home, runner._profile_configs["worker"], claimed)

    return runner, primary, bot, retire


@pytest.mark.asyncio
async def test_a_retired_bot_stops_fencing_its_routed_home(tmp_path, monkeypatch):
    """Removing the served profile's own Telegram credential retires its bot through the real rescan;
    from then on its exactly routed home behaves as on a fresh boot over the same files: the primary's
    bot carries the online notice and the real marker settles."""
    runner, primary, bot, retire = _retire_host(tmp_path, monkeypatch)

    await retire(_tg_home(enabled=True))

    assert bot.disconnected and Platform.TELEGRAM not in runner._profile_adapters["worker"]
    assert Platform.TELEGRAM in runner._profile_platform_plans["worker"].stop
    assert Platform.TELEGRAM not in runner._profile_bot_platforms.get("worker", set())
    marker = _planned_marker(tmp_path)
    await runner._replay_pending_planned_restart_notification()
    assert (primary.sent, marker.exists()) == ([TG_DM], False)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["unchanged", "replacement"])
async def test_a_wanted_bot_keeps_its_fence(tmp_path, monkeypatch, change):
    """No config change (a disconnect/reconnect is not a retirement) and a replaced credential (the bot
    is restarted, still wanted) both keep the profile's ownership: its home never borrows meanwhile."""
    runner, primary, bot, retire = _retire_host(tmp_path, monkeypatch)
    token = "54321:satellite" if change == "unchanged" else "99999:replacement"

    await retire(_tg_home(enabled=True, token=token))

    assert Platform.TELEGRAM in runner._profile_bot_platforms["worker"]
    marker = _planned_marker(tmp_path)
    await runner._replay_pending_planned_restart_notification()
    # Unchanged: its own live bot answers. Replaced: the old bot is gone and the new one is not up yet.
    expected = ([TG_DM], False) if change == "unchanged" else ([], True)
    assert primary.sent == [] and (bot.sent, marker.exists()) == expected


@pytest.mark.asyncio
async def test_an_unsettled_retirement_keeps_the_fence_until_it_settles(tmp_path, monkeypatch):
    """A queued reconnect still releasing its hold when the credential goes keeps ownership; the
    profile is disowned once that task has finished."""
    import asyncio

    runner, _primary, _bot, retire = _retire_host(tmp_path, monkeypatch)
    runner._profile_adapters["worker"].pop(Platform.TELEGRAM)  # down and queued to reconnect
    release = asyncio.Event()

    async def reconnect():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()  # still tearing down when the rescan stops waiting

    task = asyncio.get_running_loop().create_task(reconnect())
    await asyncio.sleep(0)
    runner._profile_failed_platforms = {"worker": {Platform.TELEGRAM: task}}
    rescans = []
    monkeypatch.setattr(runner, "_adapter_disconnect_timeout_secs", lambda: 0.01, raising=False)
    monkeypatch.setattr(runner, "_schedule_platform_reconcile", lambda *a: rescans.append(a), raising=False)

    await retire(_tg_home(enabled=True))
    assert Platform.TELEGRAM in runner._profile_bot_platforms["worker"]

    release.set()
    await asyncio.wait([task])
    await async_wait_until(lambda: rescans)
    assert rescans and Platform.TELEGRAM not in runner._profile_bot_platforms["worker"]


@pytest.mark.asyncio
@pytest.mark.parametrize("first_refused", [False, True])
async def test_one_success_settles_earlier_debts_on_the_same_sender(tmp_path, monkeypatch, first_refused):
    monkeypatch.delenv("GATEWAY_RELAY_URL", raising=False)
    runner = _telegram_host(tmp_path, monkeypatch, root_cfg=_with_relay(_tg_home(enabled=True)),
                            worker_cfg=_tg_home(enabled=True))
    attempts = []

    class Recorder(_TelegramRelay):
        async def send_for_platform(self, *args, **kwargs):
            attempts.append(args[1])
            if first_refused and len(attempts) == 1:
                return SimpleNamespace(success=False, error="not ready", message_id=None)
            return await super().send_for_platform(*args, **kwargs)

    relay = Recorder()
    runner.adapters, runner._profile_adapters = {Platform.RELAY: relay}, {"worker": {}}
    marker = _planned_marker(tmp_path)
    await runner._replay_pending_planned_restart_notification()
    assert len(relay.sent) == 1 and not marker.exists()
    await runner._replay_pending_planned_restart_notification()
    assert len(relay.sent) == 1  # neither a second profile nor replay owes a second physical send


async def _queued_reconnect(runner, bot):
    import asyncio

    started, release = asyncio.Event(), asyncio.Event()

    async def reconnect():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()

    task = asyncio.create_task(reconnect())
    await started.wait()
    runner._profile_failed_platforms = {"worker": {Platform.TELEGRAM: task}}
    claims = runner._adapter_claims(Platform.TELEGRAM, bot)
    assert claims[0] is not None
    runner._hold_secondary_claims("worker", Platform.TELEGRAM, task, claims)
    return task, release


@pytest.mark.asyncio
@pytest.mark.parametrize("restore", ["same", "replacement", "absent"])
async def test_reconnect_settlement_uses_current_intent(tmp_path, monkeypatch, restore):
    import asyncio

    runner, primary, bot, retire = _retire_host(tmp_path, monkeypatch)
    bot.token = "54321:satellite"
    runner._profile_adapters["worker"].pop(Platform.TELEGRAM)
    task, release = await _queued_reconnect(runner, bot)
    settled = []
    monkeypatch.setattr(runner, "_schedule_platform_reconcile", lambda *a: settled.append(a))
    monkeypatch.setattr(runner, "_adapter_disconnect_timeout_secs", lambda: 0.01)
    await retire(_tg_home(enabled=True))
    marker = _planned_marker(tmp_path)
    await runner._replay_pending_planned_restart_notification()
    assert not primary.sent and marker.exists() and runner._held_claim_owners()
    if restore != "absent":
        token = "54321:satellite" if restore == "same" else "99999:replacement"
        await retire(_tg_home(enabled=True, token=token))
    release.set()
    await task
    await async_wait_until(lambda: settled)
    assert not runner._held_claim_owners()
    await runner._replay_pending_planned_restart_notification()
    assert (Platform.TELEGRAM in runner._profile_bot_platforms["worker"], primary.sent, marker.exists()) == (
        (False, [TG_DM], False) if restore == "absent" else (True, [], True))


@pytest.mark.asyncio
@pytest.mark.parametrize("order", ["detached-disconnect", "reconnect-first", "restored-during-disconnect"])
async def test_retirement_keeps_ownership_until_both_lifetimes_end(tmp_path, monkeypatch, order):
    import asyncio

    runner, primary, bot, retire = _retire_host(tmp_path, monkeypatch)
    bot.token = "54321:satellite"
    started, finish, ended, cancelled = (asyncio.Event() for _ in range(4))

    async def disconnect():
        started.set()
        try:
            await finish.wait()
        except asyncio.CancelledError:
            cancelled.set()
            await finish.wait()
        ended.set()

    monkeypatch.setattr(bot, "disconnect", disconnect)
    task = release = None
    settled = []
    monkeypatch.setattr(runner, "_schedule_platform_reconcile", lambda *a: settled.append(a))
    if order == "reconnect-first":
        task, release = await _queued_reconnect(runner, bot)
    monkeypatch.setattr(runner, "_adapter_disconnect_timeout_secs", lambda: 0.01)
    operation = asyncio.create_task(retire(_tg_home(enabled=True)))
    await asyncio.wait_for(started.wait(), 5)
    marker = _planned_marker(tmp_path)
    try:
        if task and release:
            release.set()
            await task
            await asyncio.sleep(0)
        elif order == "detached-disconnect":
            await operation
            await cancelled.wait()
        else:
            home = tmp_path / "custom" / "profiles" / "worker"
            (home / "config.yaml").write_text(yaml.safe_dump(_tg_home(enabled=True, token="99999:replacement")))
            finish.set()
            await operation
        await runner._replay_pending_planned_restart_notification()
        assert Platform.TELEGRAM in runner._profile_bot_platforms["worker"]
        assert not primary.sent and marker.exists()
        if not ended.is_set():
            assert runner._held_claim_owners()
    finally:
        finish.set()
        await asyncio.wait_for(ended.wait(), 5)
        await operation
    if order != "restored-during-disconnect":
        await async_wait_until(lambda: settled)
    assert not runner._held_claim_owners()
    await runner._replay_pending_planned_restart_notification()
    restored = order == "restored-during-disconnect"
    assert (Platform.TELEGRAM in runner._profile_bot_platforms["worker"], primary.sent, marker.exists()) == (
        (True, [], True) if restored else (False, [TG_DM], False))


@pytest.mark.asyncio
async def test_old_retirement_cannot_release_a_new_owners_claim(tmp_path, monkeypatch):
    import asyncio

    runner, _primary, old, retire = _retire_host(tmp_path, monkeypatch)
    old.token = "54321:satellite"
    started, finish, ended = (asyncio.Event() for _ in range(3))

    async def disconnect():
        started.set()
        try:
            await finish.wait()
        except asyncio.CancelledError:
            await finish.wait()
        ended.set()

    monkeypatch.setattr(old, "disconnect", disconnect)
    settled = []
    monkeypatch.setattr(runner, "_schedule_platform_reconcile", lambda *a: settled.append(a))
    monkeypatch.setattr(runner, "_adapter_disconnect_timeout_secs", lambda: 0.01)
    operation = asyncio.create_task(retire(_tg_home(enabled=True)))
    await started.wait()
    await operation
    newer = _Teardown()
    newer.token = "99999:replacement"
    runner._profile_adapters["worker"][Platform.TELEGRAM] = newer
    runner._hold_secondary_claims("worker", Platform.TELEGRAM, newer, runner._adapter_claims(Platform.TELEGRAM, newer))
    finish.set()
    await ended.wait()
    await async_wait_until(lambda: settled)
    assert Platform.TELEGRAM in runner._profile_bot_platforms["worker"]
    assert runner._secondary_held_claims[("worker", Platform.TELEGRAM)][0] is newer
