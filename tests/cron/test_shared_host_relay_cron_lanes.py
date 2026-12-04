"""Every cron lane of a multiplexed shared host hands a served profile's output to the process Relay.

On a standalone named gateway a profile ran its own Relay socket, so its cron output always found a
transport. Behind one shared host only the primary holds the Relay (``Platform.RELAY``), and each
scheduled lane must reach it through its own adapter selection:

* the ticker and the restart-safe drain (``profile_delivery_adapters``),
* an external provider fire (``gateway.cron_fire``),
* a manual ``cronjob run`` executed inside the gateway (``tools.cronjob_tools``).

Real ``load_gateway_config`` under each home, a real ``GatewayRunner`` resolver for the manual lane,
real ``_deliver_result``; only the Relay socket is a fake that records the logical send.
"""
import asyncio
from concurrent.futures import Future
from unittest.mock import patch

import hermes_yaml as yaml
import pytest

from cron.scheduler import _deliver_result
from gateway.config import Platform, load_gateway_config
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

DM, CHANNEL, THREAD = "D0SAT0001", "C0SAT0001", "1796340000.000100"
PROFILE = "alice"


class _Relay:
    """The process Relay fronting Slack; records (logical platform, chat, thread) per send."""

    def __init__(self, fronts=("slack",)):
        self.fronts = set(fronts)
        self.sent = []
        self.metadata = []

    def fronts_platform(self, platform):
        return getattr(platform, "value", platform) in self.fronts

    async def send_for_platform(self, platform, chat_id, content, metadata=None):
        self.sent.append((platform, chat_id, (metadata or {}).get("thread_id")))
        self.metadata.append(dict(metadata or {}))
        return {"success": True, "message_id": "relayed"}


class _Loop:
    def is_running(self):
        return True


def _run_coro(coro, _loop):
    future = Future()
    future.set_result(asyncio.run(coro))
    return future


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A multiplexed root serving ``default`` and ``alice``; Slack is fronted by the Relay."""
    root = tmp_path / "root"
    home = root / "profiles" / PROFILE
    home.mkdir(parents=True)
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    monkeypatch.setenv("GATEWAY_RELAY_URL", "wss://connector.example/relay")
    monkeypatch.setenv("GATEWAY_RELAY_PLATFORMS", "slack")
    for var in ("SLACK_BOT_TOKEN", "SLACK_APP_TOKEN", "GATEWAY_RELAY_ALLOW_DIRECT_PLATFORMS"):
        monkeypatch.delenv(var, raising=False)

    def write(*, routed=False, profile_cfg=None, root_platforms=None):
        gateway = {"multiplex_profiles": True}
        if routed:  # the operator also mapped the DM to alice locally (routes at the root)
            gateway["profile_routes"] = [
                {"name": "alice-dm", "platform": "slack", "chat_id": DM, "profile": PROFILE}]
        root_cfg = {"gateway": gateway, **({"platforms": root_platforms} if root_platforms else {})}
        (root / "config.yaml").write_text(yaml.safe_dump(root_cfg), encoding="utf-8")
        if profile_cfg is not None:
            (home / "config.yaml").write_text(yaml.safe_dump(profile_cfg), encoding="utf-8")
        return root, home

    return write


def _deliver(home, adapters, deliver):
    job = {"id": "a1b2c3d4e5f6", "name": "brief", "deliver": deliver}
    standalone = []

    async def _standalone(platform, pconfig, chat_id, text, **kwargs):
        standalone.append(chat_id)
        return {"success": False, "error": "STANDALONE"}

    with patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}), \
         patch("gateway.outbound.send._send_to_platform", _standalone), \
         patch("asyncio.run_coroutine_threadsafe", side_effect=_run_coro):
        error = _deliver_result(job, "hello", adapters=adapters, loop=_Loop())
    return error, standalone


def _in_scope(home, fn):
    token = set_hermes_home_override(str(home))
    try:
        return fn()
    finally:
        reset_hermes_home_override(token)


_TARGETS = [
    pytest.param(f"slack:{DM}", (DM, None), id="flat-dm"),
    pytest.param(f"slack:{CHANNEL}:{THREAD}", (CHANNEL, THREAD), id="threaded-channel"),
]


@pytest.mark.parametrize("routed", [False, True], ids=["connector-routed", "locally-routed"])
@pytest.mark.parametrize(("deliver", "expected"), _TARGETS)
def test_ticker_lane_delivers_a_served_profile_through_the_relay(host, routed, deliver, expected):
    """The multiplex ticker's own selector, then delivery: flat DM and threaded channel targets."""
    from cron.scheduler_provider import profile_delivery_adapters

    _root, home = host(routed=routed)
    relay = _Relay()

    def run():
        adapters = profile_delivery_adapters(
            PROFILE, adapters={Platform.RELAY: relay}, default_profile="default",
            profile_adapters={PROFILE: {}}, profile_bot_platforms={})
        return _deliver(home, adapters, deliver)

    error, standalone = _in_scope(home, run)

    assert error is None, error
    assert relay.sent == [(Platform.SLACK, *expected)]
    assert standalone == []


def test_external_fire_lane_delivers_a_served_profile_through_the_relay(host):
    """An external provider fire resolves the profile's adapters with the ticker's rule."""
    from types import SimpleNamespace

    from gateway.cron_fire import _delivery_adapters

    _root, home = host()
    relay = _Relay()
    runner = SimpleNamespace(adapters={Platform.RELAY: relay}, _primary_profile_name="default",
                             _profile_adapters={PROFILE: {}}, _profile_bot_platforms={})

    error, _standalone = _in_scope(home, lambda: _deliver(home, _delivery_adapters(runner, PROFILE),
                                                          f"slack:{DM}"))

    assert error is None, error
    assert relay.sent == [(Platform.SLACK, DM, None)]


def _gateway_runner(root, home, relay, *, own=None, owned=None):
    """A real ``GatewayRunner`` resolver over the shared host: the primary holds only the Relay."""
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = _in_scope(root, load_gateway_config)
    runner.config._runtime_profile_homes = [("default", root), (PROFILE, home)]
    runner.adapters = {Platform.RELAY: relay}
    runner._primary_profile_name = "default"
    runner._profile_adapters = {PROFILE: dict(own or {})}
    runner._profile_bot_platforms = dict(owned or {})
    runner._gateway_loop = _Loop()
    return runner


def _manual_run(home, runner, deliver):
    """``cronjob run`` inside the gateway: the tool picks the adapters, delivery is the real one."""
    from tools.cronjob_tools import _execute_job_now

    job = {"id": "a1b2c3d4e5f6", "name": "brief", "deliver": deliver, "schedule": {"kind": "interval"}}
    outcome = {}

    def run_one_job(claimed, adapters=None, loop=None, extra_prompt=None):
        outcome["error"], outcome["standalone"] = _deliver(home, adapters, claimed["deliver"])
        return True

    def run():
        with patch("tools.cronjob_tools.claim_job_for_fire", return_value={**job, "fire_claim": {"by": "m"}}), \
             patch("gateway.run._gateway_runner_ref", return_value=runner), \
             patch("cron.scheduler.run_one_job", side_effect=run_one_job), \
             patch("tools.cronjob_tools.get_job", return_value={**job, "last_status": "ok"}):
            return _execute_job_now(dict(job))

    result = _in_scope(home, run)
    assert result["success"] is True, result
    return outcome["error"], outcome["standalone"]


@pytest.mark.parametrize("routed", [False, True], ids=["connector-routed", "locally-routed"])
@pytest.mark.parametrize(("deliver", "expected"), _TARGETS)
def test_manual_run_lane_delivers_a_served_profile_through_the_relay(host, routed, deliver, expected):
    root, home = host(routed=routed)
    relay = _Relay()

    error, standalone = _manual_run(home, _gateway_runner(root, home, relay), deliver)

    assert error is None, error
    assert relay.sent == [(Platform.SLACK, *expected)]
    assert standalone == []


def test_manual_run_lane_keeps_a_relay_opt_out(host):
    """The profile's OWN ``platforms.relay.enabled: false`` keeps manual output off the Relay."""
    root, home = host(profile_cfg={"platforms": {"relay": {"enabled": False}}})
    relay = _Relay()

    error, _standalone = _manual_run(home, _gateway_runner(root, home, relay), f"slack:{DM}")

    assert error is not None
    assert relay.sent == []


def test_manual_run_lane_never_relays_a_platform_the_relay_does_not_front(host):
    root, home = host()
    relay = _Relay()

    error, _standalone = _manual_run(home, _gateway_runner(root, home, relay), "discord:123")

    assert error is not None
    assert relay.sent == []


def test_manual_run_lane_of_a_profile_whose_own_bot_is_down_fails_closed(host):
    """A profile that owns a Slack bot (now disconnected) is a credential boundary: its output never
    leaves through the primary's Relay, on any lane."""
    root, home = host()
    relay = _Relay()
    runner = _gateway_runner(root, home, relay, own={}, owned={PROFILE: {Platform.SLACK}})

    error, _standalone = _manual_run(home, runner, f"slack:{DM}")

    assert error is not None
    assert relay.sent == []


def test_default_profile_manual_run_still_uses_the_primary_relay(host):
    """Preservation: the launch profile keeps the primary map (and its Relay) unchanged."""
    root, home = host()
    relay = _Relay()

    error, _standalone = _manual_run(root, _gateway_runner(root, home, relay), f"slack:{DM}")

    assert error is None, error
    assert relay.sent == [(Platform.SLACK, DM, None)]


def test_home_channel_delivery_uses_the_profiles_own_home_and_owner(host):
    """Per-profile config isolation: a bare ``deliver: slack`` goes to the profile's OWN home channel
    and carries its own owner discriminators to the connector, never the root profile's."""
    from cron.scheduler_provider import profile_delivery_adapters

    def home_block(chat_id, user_id, scope_id):
        return {"slack": {"home_channel": {"platform": "slack", "chat_id": chat_id, "name": "home",
                                           "user_id": user_id, "scope_id": scope_id}}}

    _root, home = host(root_platforms=home_block("D0ROOT0001", "U0ROOT0001", "T0ROOT0001"),
                       profile_cfg={"platforms": home_block(DM, "U0SAT0001", "T0SAT0001")})
    relay = _Relay()

    def run():
        adapters = profile_delivery_adapters(
            PROFILE, adapters={Platform.RELAY: relay}, default_profile="default",
            profile_adapters={PROFILE: {}}, profile_bot_platforms={})
        return _deliver(home, adapters, "slack")

    error, _standalone = _in_scope(home, run)

    assert error is None, error
    assert relay.sent == [(Platform.SLACK, DM, None)]
    assert {k: relay.metadata[0].get(k) for k in ("user_id", "scope_id")} == {
        "user_id": "U0SAT0001", "scope_id": "T0SAT0001"}


class _OwnBot:
    """A bot the profile owns on some platform (never expected to send in these cases)."""

    def __init__(self):
        self.sent = []

    async def send(self, chat_id, content, metadata=None):
        self.sent.append(chat_id)
        return {"success": True, "message_id": "own"}


@pytest.mark.parametrize("lane", ["ticker", "manual"])
def test_a_bot_on_another_platform_does_not_hide_the_relay(host, lane):
    """Per-platform ownership: a profile with its own Telegram bot still reaches relay-fronted Slack."""
    from cron.scheduler_provider import profile_delivery_adapters

    root, home = host()
    relay, own = _Relay(), _OwnBot()
    if lane == "ticker":
        error, _standalone = _in_scope(home, lambda: _deliver(home, profile_delivery_adapters(
            PROFILE, adapters={Platform.RELAY: relay}, default_profile="default",
            profile_adapters={PROFILE: {Platform.TELEGRAM: own}},
            profile_bot_platforms={PROFILE: {Platform.TELEGRAM}}), f"slack:{DM}"))
    else:
        runner = _gateway_runner(root, home, relay, own={Platform.TELEGRAM: own},
                                 owned={PROFILE: {Platform.TELEGRAM}})
        error, _standalone = _manual_run(home, runner, f"slack:{DM}")

    assert error is None, error
    assert relay.sent == [(Platform.SLACK, DM, None)]
    assert own.sent == []


@pytest.mark.parametrize("lane", ["ticker", "manual"])
def test_an_owned_bot_that_is_down_is_never_replaced_by_the_relay(host, lane):
    """A profile that owns a Slack bot (disconnected) and a live Telegram bot: Slack output fails
    closed instead of leaving through the primary's Relay."""
    from cron.scheduler_provider import profile_delivery_adapters

    root, home = host()
    relay, own = _Relay(), _OwnBot()
    owned = {PROFILE: {Platform.TELEGRAM, Platform.SLACK}}
    if lane == "ticker":
        error, _standalone = _in_scope(home, lambda: _deliver(home, profile_delivery_adapters(
            PROFILE, adapters={Platform.RELAY: relay}, default_profile="default",
            profile_adapters={PROFILE: {Platform.TELEGRAM: own}}, profile_bot_platforms=owned), f"slack:{DM}"))
    else:
        runner = _gateway_runner(root, home, relay, own={Platform.TELEGRAM: own}, owned=owned)
        error, _standalone = _manual_run(home, runner, f"slack:{DM}")

    assert error is not None
    assert relay.sent == []


@pytest.mark.parametrize("owns_telegram", [False, True], ids=["no-bot", "own-telegram-bot"])
def test_a_bot_on_another_platform_does_not_veto_a_routed_moved_platform(tmp_path, monkeypatch, owns_telegram):
    """A platform that left core, registered only at the primary, exactly routed to the profile: its
    preflight and delivery ride the primary's bot whether or not the profile owns an unrelated bot."""
    from cron.scheduler_preflight import _preflight_check_delivery
    from cron.scheduler_provider import _profile_cron_scope, profile_delivery_adapters
    from gateway.platform_registry import PlatformEntry, platform_registry
    from hermes_constants import hermes_home_key

    root = tmp_path / "custom"
    worker = root / "profiles" / "worker"
    worker.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(root))
    (root / "config.yaml").write_text(yaml.safe_dump({"gateway": {"multiplex_profiles": True, "profile_routes": [
        {"platform": "feishu", "profile": "worker", "chat_id": "oc_chat"}]}}), encoding="utf-8")
    (worker / "config.yaml").write_text(yaml.safe_dump(
        {"platforms": {"telegram": {"enabled": True, "token": "synthetic-telegram-only"}}} if owns_telegram else {}),
        encoding="utf-8")
    platform_registry.register(PlatformEntry(
        name="feishu", label="Feishu", adapter_factory=lambda cfg: None, check_fn=lambda: True,
        cron_deliver_env_var="FEISHU_HOME_CHANNEL"), scope=hermes_home_key(root))
    primary_bot, own = _OwnBot(), ({Platform.TELEGRAM: _OwnBot()} if owns_telegram else {})
    try:
        with _profile_cron_scope(root):
            primary = {Platform("feishu"): primary_bot}
        with _profile_cron_scope(worker):
            assert (Platform.TELEGRAM in load_gateway_config().get_connected_platforms()) is owns_telegram
            job = {"id": "j1", "deliver": "feishu:oc_chat"}
            view = profile_delivery_adapters("worker", adapters=primary, default_profile="default",
                                             profile_adapters={"worker": own}, profile_bot_platforms={"worker": set(own)})
            preflight = _preflight_check_delivery(job)
            error, _standalone = _deliver(worker, view, job["deliver"])
    finally:
        platform_registry.unregister("feishu", scope=hermes_home_key(root))

    assert (preflight, error, primary_bot.sent) == (None, None, ["oc_chat"])


def test_an_owned_bot_on_the_moved_platform_still_fences_it(tmp_path, monkeypatch):
    """Preservation: a profile that owns a Feishu bot never borrows the primary's for it."""
    from cron.scheduler_delivery import resolve_cron_destination
    from cron.scheduler_provider import _profile_cron_scope
    from gateway.platform_registry import PlatformEntry, platform_registry
    from hermes_constants import hermes_home_key

    root = tmp_path / "custom"
    worker = root / "profiles" / "worker"
    worker.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(root))
    (root / "config.yaml").write_text(yaml.safe_dump({"gateway": {"multiplex_profiles": True, "profile_routes": [
        {"platform": "feishu", "profile": "worker", "chat_id": "oc_chat"}]}}), encoding="utf-8")
    (worker / "config.yaml").write_text(yaml.safe_dump(
        {"platforms": {"feishu": {"enabled": True, "token": "synthetic-feishu"}}}), encoding="utf-8")
    platform_registry.register(PlatformEntry(
        name="feishu", label="Feishu", adapter_factory=lambda cfg: None, check_fn=lambda: True,
        cron_deliver_env_var="FEISHU_HOME_CHANNEL"), scope=hermes_home_key(root))
    try:
        with _profile_cron_scope(worker):
            target, error = resolve_cron_destination({"id": "j1"}, "feishu:oc_chat")
    finally:
        platform_registry.unregister("feishu", scope=hermes_home_key(root))

    assert target is None and error
