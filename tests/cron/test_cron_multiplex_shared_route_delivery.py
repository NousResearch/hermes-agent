"""Regression tests for #101113 — a credentialless satellite profile under
``gateway.profile_routes`` delivers cron output through the PRIMARY adapter
for exactly the targets the primary routes to it, and fails closed otherwise.

The multiplex ticker hands such a profile a ``SharedRouteAdapters`` view over
the primary adapter map; ``_deliver_result`` resolves a transport from it per
target using the same ``ProfileRoute.matches`` predicate as inbound routing.
"""
import asyncio
from concurrent.futures import Future
from unittest.mock import MagicMock, patch

import hermes_yaml as yaml

from cron.scheduler import _deliver_result
from cron.scheduler_preflight import SharedRouteAdapters, _primary_profile_routes_for_current_home
from gateway.config import Platform, PlatformConfig
from gateway.profile_routing import ProfileRoute
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

PRIMARY_YAML = {
    "gateway": {
        "multiplex_profiles": True,
        "profile_routes": [
            {"name": "fit", "platform": "discord", "chat_id": "1543065293755256852", "profile": "fitness"},
            {"name": "off", "platform": "discord", "chat_id": "999", "profile": "fitness", "enabled": False},
            {"name": "other", "platform": "discord", "chat_id": "777", "profile": "other"},
        ],
    }
}


def _job(chat_id: str) -> dict:
    return {"id": "a7ae1520356c", "name": "brief", "deliver": f"discord:{chat_id}"}


def _run(job, adapters):
    """Drive ``_deliver_result`` with a live loop and a real DeliveryRouter."""
    loop = MagicMock()
    loop.is_running.return_value = True

    def fake_run_coro(coro, _loop):
        future = Future()
        future.set_result(asyncio.run(coro))
        return future

    standalone = []

    async def _fake_send_to_platform(platform, pconfig, chat_id, text, **kwargs):
        standalone.append(chat_id)
        return {"success": False, "error": "DISCORD_BOT_TOKEN is not set"}

    config = MagicMock()
    config.platforms = {Platform.DISCORD: PlatformConfig(enabled=True)}
    config.get_home_channel = lambda p: None
    with patch("gateway.config.load_gateway_config", return_value=config), \
         patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}), \
         patch("gateway.outbound.send._send_to_platform", _fake_send_to_platform), \
         patch("asyncio.run_coroutine_threadsafe", side_effect=fake_run_coro):
        error = _deliver_result(job, "hello", adapters=adapters, loop=loop)
    return error, standalone


def _primary_adapter():
    adapter = MagicMock()
    adapter.sent = []

    async def send(chat_id, content, metadata=None):
        adapter.sent.append(chat_id)
        return {"success": True, "message_id": "m1"}

    adapter.send = send
    return adapter


def test_satellite_routes_exact_target_through_primary_adapter(tmp_path, monkeypatch):
    root = tmp_path / "root"
    fitness_home = root / "profiles" / "fitness"
    fitness_home.mkdir(parents=True)
    (root / "config.yaml").write_text(yaml.safe_dump(PRIMARY_YAML), encoding="utf-8")
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    primary = _primary_adapter()

    token = set_hermes_home_override(str(fitness_home))
    try:
        shared = SharedRouteAdapters(
            {Platform.DISCORD: primary}, _primary_profile_routes_for_current_home()
        )
        # exact enabled route → primary adapter sends, no standalone attempt
        error, standalone = _run(_job("1543065293755256852"), shared)
        assert error is None, error
        assert primary.sent == ["1543065293755256852"]
        assert standalone == []

        # unmatched chat, disabled route, route for another profile → the
        # primary bot is NEVER used; delivery stays on the satellite's own
        # (credentialless) standalone path and reports its failure.
        for chat in ("424242", "999", "777"):
            primary.sent.clear()
            error, standalone = _run(_job(chat), shared)
            assert error is not None and "DISCORD_BOT_TOKEN" in error
            assert primary.sent == []
            assert standalone == [chat]
    finally:
        reset_hermes_home_override(token)


def test_shared_view_is_falsy_without_routes_or_primary_adapters():
    assert not SharedRouteAdapters({}, [])
    assert SharedRouteAdapters({Platform.DISCORD: object()}, []).get(Platform.DISCORD) is None


def test_guild_scoped_route_authorizes_cron_target_even_when_satellite_has_no_platform_block(
    tmp_path, monkeypatch,
):
    """The documented Discord route shape is ``guild_id + chat_id``. A cron target carries no guild
    anchor, so the route must be matched on its target-exact discriminators; and the satellite's
    missing/disabled ``platforms.discord`` block must not veto the PRIMARY's authorized transport
    (#89302 sibling) — before, both fell to standalone "DISCORD_BOT_TOKEN is not set"."""
    root = tmp_path / "root"
    sat_home = root / "profiles" / "fitness"
    sat_home.mkdir(parents=True)
    (root / "config.yaml").write_text(yaml.safe_dump({
        "gateway": {"multiplex_profiles": True, "profile_routes": [
            {"platform": "discord", "guild_id": "G1", "chat_id": "C1", "profile": "fitness"}]},
    }), encoding="utf-8")
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    primary = _primary_adapter()

    token = set_hermes_home_override(str(sat_home))
    try:
        shared = SharedRouteAdapters({Platform.DISCORD: primary}, _primary_profile_routes_for_current_home())
        for satellite_platforms in ({}, {Platform.DISCORD: PlatformConfig(enabled=False)}):
            primary.sent.clear()
            config = MagicMock()
            config.platforms = satellite_platforms
            config.get_home_channel = lambda p: None
            with patch("gateway.config.load_gateway_config", return_value=config):
                error, standalone = _run(_job("C1"), shared)
            assert error is None, error
            assert primary.sent == ["C1"] and standalone == []
    finally:
        reset_hermes_home_override(token)


def test_live_native_adapter_without_platform_block_is_not_treated_as_disabled():
    """#89302: a live native adapter handed in by the gateway is the authorization; an absent
    ``platforms.<p>`` block in the firing profile means "no config", not "disabled"."""
    from cron.scheduler_delivery import _resolve_target_transport

    config = MagicMock()
    config.platforms = {}
    adapter = object()
    resolved, err = _resolve_target_transport(
        {"id": "j"}, Platform.DISCORD, "discord", {"platform": "discord", "chat_id": "C1"},
        {Platform.DISCORD: adapter}, config)
    assert err is None and resolved[2] is adapter and resolved[1].enabled
    # an explicitly disabled block still vetoes
    config.platforms = {Platform.DISCORD: PlatformConfig(enabled=False)}
    resolved, err = _resolve_target_transport(
        {"id": "j"}, Platform.DISCORD, "discord", {"platform": "discord", "chat_id": "C1"},
        {Platform.DISCORD: adapter}, config)
    assert resolved is None and "not configured/enabled" in err


def test_multiplex_tick_routes_desktop_served_satellite_with_only_local_adapter(
    tmp_path, monkeypatch,
):
    """#139825: a satellite profile also chatted with from Hermes Desktop holds
    ``{LOCAL: adapter}`` in ``_profile_adapters``. LOCAL carries no platform credential, so its
    cron tick must still hand it the routed primary view — before, the non-empty map skipped
    ``SharedRouteAdapters`` and delivery fell through to the profile's own credentialless config
    (``platform 'discord' not configured/enabled``)."""
    import threading

    from cron.scheduler_provider import InProcessCronScheduler
    from cron.scheduler_preflight import SharedRouteAdapters

    root = tmp_path / "root"
    sat_home = root / "profiles" / "sat"
    (sat_home / "cron").mkdir(parents=True)
    (root / "config.yaml").write_text(yaml.safe_dump({
        "gateway": {"multiplex_profiles": True, "profile_routes": [
            {"platform": "discord", "guild_id": "G1", "chat_id": "C1", "profile": "sat"}]},
    }), encoding="utf-8")
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)

    primary = _primary_adapter()
    captured = {}
    stop = threading.Event()

    def _tick_and_stop(*_args, **kwargs):
        captured["adapters"] = kwargs["adapters"]
        stop.set()

    provider = InProcessCronScheduler()
    with patch("cron.scheduler.tick", side_effect=_tick_and_stop):
        thread = threading.Thread(
            target=provider.start,
            args=(stop,),
            kwargs={
                "interval": 0,
                "profile_homes": [("sat", sat_home)],
                "adapters": {Platform.DISCORD: primary},
                "profile_adapters": {"sat": {Platform.LOCAL: object()}},
                "default_profile": "default",
            },
            daemon=True,
        )
        thread.start()
        thread.join(timeout=10)
        stop.set()
        thread.join(timeout=10)

    assert not thread.is_alive()
    shared = captured["adapters"]
    assert isinstance(shared, SharedRouteAdapters)
    # The routed view releases the primary adapter for exactly the route-mapped target.
    assert shared.get(Platform.DISCORD, {"chat_id": "C1"}) is primary
    assert shared.get(Platform.DISCORD, {"chat_id": "unmapped"}) is None


def test_telegram_dm_user_id_only_route_authorizes_cron_target():
    """#146336 — the documented Telegram DM route shape declares only ``user_id``. A DM's chat id
    IS the user id for every bot (#104933), so the route is as target-exact for a cron delivery to
    that chat as a ``chat_id`` one; before, ``get()`` skipped user_id-only routes as not
    target-exact and the credentialless satellite fell to standalone
    "platform 'telegram' not configured/enabled"."""
    primary = object()
    routes = [ProfileRoute(name="dm", platform="telegram", profile="sat", user_id="399611999")]
    shared = SharedRouteAdapters({Platform.TELEGRAM: primary}, routes)
    # the DM itself: chat_id == user_id → the primary adapter is lent
    assert shared.get(Platform.TELEGRAM, {"chat_id": "399611999"}) is primary
    # a route declaring BOTH user_id and chat_id (the workaround shape) is equally exact
    mixed = SharedRouteAdapters({Platform.TELEGRAM: primary}, [
        ProfileRoute(name="dm2", platform="telegram", profile="sat",
                     user_id="399611999", chat_id="399611999")])
    assert mixed.get(Platform.TELEGRAM, {"chat_id": "399611999"}) is primary
    # any other chat (another DM, or a group) stays a miss — fail closed
    assert shared.get(Platform.TELEGRAM, {"chat_id": "42"}) is None
    assert shared.get(Platform.TELEGRAM, {"chat_id": "-1001234"}) is None
    assert shared.get(Platform.TELEGRAM) is None


def test_user_id_route_stays_fail_closed_outside_telegram():
    """Non-Telegram DM chat ids live in a separate id space than user ids, so a ``user_id``-only
    route must NOT treat an equal chat_id as target-exact there — #146336 keeps those fail
    closed."""
    primary = object()
    routes = [ProfileRoute(name="d", platform="discord", profile="sat", user_id="399611999")]
    shared = SharedRouteAdapters({Platform.DISCORD: primary}, routes)
    assert shared.get(Platform.DISCORD, {"chat_id": "399611999"}) is None


def test_satellite_cron_job_reaches_its_telegram_dm_through_the_primary_bot(tmp_path, monkeypatch):
    """End to end through ``_deliver_result``: a satellite whose primary routes it a Telegram DM by
    ``user_id`` only (the documented DM shape) delivers its cron output to that DM through the
    primary bot; another chat still never borrows the primary bot (#146336)."""
    root = tmp_path / "root"
    sat_home = root / "profiles" / "emil"
    sat_home.mkdir(parents=True)
    (root / "config.yaml").write_text(yaml.safe_dump({"gateway": {
        "multiplex_profiles": True,
        "profile_routes": [{"name": "emil", "platform": "telegram", "user_id": "399611999", "profile": "emil"}],
    }}), encoding="utf-8")
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    primary = _primary_adapter()
    config = MagicMock()
    config.platforms = {}
    config.get_home_channel = lambda p: None

    token = set_hermes_home_override(str(sat_home))
    try:
        shared = SharedRouteAdapters({Platform.TELEGRAM: primary}, _primary_profile_routes_for_current_home())
        for chat, delivered in (("399611999", True), ("42", False)):
            primary.sent.clear()
            job = {"id": "a7ae1520356c", "name": "reminder", "deliver": f"telegram:{chat}"}
            with patch("gateway.config.load_gateway_config", return_value=config):
                error, _standalone = _run(job, shared)
            assert (error is None) is delivered, error
            assert primary.sent == ([chat] if delivered else [])
    finally:
        reset_hermes_home_override(token)


def _tick_adapters(sat_home, primary, own, owned):
    """Run one multiplex tick for profile ``sat`` and return the adapter map it was handed."""
    import threading

    from cron.scheduler_provider import InProcessCronScheduler

    captured = {}
    stop = threading.Event()

    def _tick_and_stop(*_args, **kwargs):
        captured["adapters"] = kwargs["adapters"]
        stop.set()

    provider = InProcessCronScheduler()
    with patch("cron.scheduler.tick", side_effect=_tick_and_stop):
        thread = threading.Thread(
            target=provider.start,
            args=(stop,),
            kwargs={
                "interval": 0,
                "profile_homes": [("sat", sat_home)],
                "adapters": {Platform.DISCORD: primary},
                "profile_adapters": {"sat": own},
                "profile_bot_platforms": {"sat": owned},
                "default_profile": "default",
            },
            daemon=True,
        )
        thread.start()
        thread.join(timeout=10)
        stop.set()
        thread.join(timeout=10)
    assert not thread.is_alive()
    return captured["adapters"]


def _sat_root(tmp_path, monkeypatch):
    root = tmp_path / "root"
    sat_home = root / "profiles" / "sat"
    (sat_home / "cron").mkdir(parents=True)
    (root / "config.yaml").write_text(yaml.safe_dump({
        "gateway": {"multiplex_profiles": True, "profile_routes": [
            {"platform": "discord", "guild_id": "G1", "chat_id": "C1", "profile": "sat"}]},
    }), encoding="utf-8")
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    return sat_home


def test_multiplex_tick_lends_routed_platform_to_profile_with_own_bot_on_another_platform(
    tmp_path, monkeypatch,
):
    """A profile with a bot of its own on one platform (here Slack) and a primary route on another
    (Discord) must still ride the routed primary on Discord. Before, any own credential made the tick
    hand it only its own map, so its cron output to the routed channel failed with
    ``platform 'discord' not configured/enabled`` (the #139825 sibling for a real bot, not LOCAL)."""
    from cron.scheduler_preflight import SharedRouteAdapters

    sat_home = _sat_root(tmp_path, monkeypatch)
    primary, own_slack = _primary_adapter(), object()
    adapters = _tick_adapters(sat_home, primary, {Platform.SLACK: own_slack}, {Platform.SLACK})

    assert isinstance(adapters, SharedRouteAdapters)
    assert adapters.get(Platform.DISCORD, {"chat_id": "C1"}) is primary
    assert adapters.get(Platform.DISCORD, {"chat_id": "unmapped"}) is None
    # Its own platform stays its own bot, with or without a target.
    assert adapters.get(Platform.SLACK, {"chat_id": "S1"}) is own_slack
    assert adapters.get(Platform.SLACK) is own_slack


def test_profile_owning_a_dropped_bot_on_the_routed_platform_never_borrows_the_primary(
    tmp_path, monkeypatch,
):
    """Its own Discord bot is down (owned, not in the live map): the routed Discord target must NOT
    go out through the primary bot meanwhile (wrong identity) — a miss, as before."""
    sat_home = _sat_root(tmp_path, monkeypatch)
    primary, own_slack = _primary_adapter(), object()
    adapters = _tick_adapters(
        sat_home, primary, {Platform.SLACK: own_slack}, {Platform.SLACK, Platform.DISCORD})

    assert adapters.get(Platform.DISCORD, {"chat_id": "C1"}) is None
    assert adapters.get(Platform.SLACK, {"chat_id": "S1"}) is own_slack


def test_profile_with_own_bot_and_no_route_here_keeps_its_own_map(tmp_path, monkeypatch):
    root = tmp_path / "root"
    sat_home = root / "profiles" / "sat"
    (sat_home / "cron").mkdir(parents=True)
    (root / "config.yaml").write_text(yaml.safe_dump({"gateway": {"multiplex_profiles": True}}), encoding="utf-8")
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    own = {Platform.SLACK: object()}

    assert _tick_adapters(sat_home, _primary_adapter(), own, {Platform.SLACK}) is own


def test_routed_target_of_profile_with_own_bot_delivers_through_primary(tmp_path, monkeypatch):
    sat_home = _sat_root(tmp_path, monkeypatch)
    primary, own_slack = _primary_adapter(), _primary_adapter()
    token = set_hermes_home_override(str(sat_home))
    try:
        routes = _primary_profile_routes_for_current_home()
        view = SharedRouteAdapters({Platform.DISCORD: primary}, routes,
                                   own_adapters={Platform.SLACK: own_slack}, owned={Platform.SLACK})
        error, standalone = _run({"id": "j1", "name": "brief", "deliver": "discord:C1"}, view)
    finally:
        reset_hermes_home_override(token)
    assert error is None, error
    assert primary.sent == ["C1"] and own_slack.sent == [] and standalone == []


def test_own_platform_target_resolves_through_own_adapter_and_config():
    from cron.scheduler_delivery import _resolve_target_transport

    primary, own_slack = object(), object()
    config = MagicMock()
    config.platforms = {Platform.SLACK: PlatformConfig(enabled=True)}
    view = SharedRouteAdapters({Platform.DISCORD: primary, Platform.SLACK: primary}, [],
                               dispatch_routes=[], own_adapters={Platform.SLACK: own_slack},
                               owned={Platform.SLACK})
    resolved, error = _resolve_target_transport(
        {"id": "j1"}, Platform.SLACK, "slack", {"chat_id": "S1"}, view, config)
    assert error is None, error
    _transport, _pconfig, runtime_adapter, target_adapters = resolved
    assert runtime_adapter is own_slack and target_adapters == {Platform.SLACK: own_slack}

    # Owned but dropped: fails closed, never the primary's Slack bot.
    dropped = SharedRouteAdapters({Platform.SLACK: primary}, [], dispatch_routes=[],
                                  own_adapters={}, owned={Platform.SLACK})
    resolved, error = _resolve_target_transport(
        {"id": "j1"}, Platform.SLACK, "slack", {"chat_id": "S1"}, dropped, config)
    assert resolved is None or resolved[2] is not primary


def test_shared_route_serves_checks_per_platform_ownership(tmp_path, monkeypatch):
    """``shared_route_serves`` borrows the primary route for ``target["platform"]`` unless this
    profile owns a connected bot on that same platform; owning a bot on another platform (or only
    LOCAL) must not block the routed target."""
    from cron.scheduler_preflight import shared_route_serves

    sat_home = _sat_root(tmp_path, monkeypatch)
    target = {"platform": "discord", "chat_id": "C1"}
    unrouted = {"platform": "discord", "chat_id": "unmapped"}

    def _cfg(platforms):
        cfg = MagicMock()
        cfg.get_connected_platforms.return_value = platforms
        return cfg

    token = set_hermes_home_override(str(sat_home))
    try:
        with patch("gateway.config.load_gateway_config", return_value=_cfg([Platform.SLACK])):
            assert shared_route_serves(target) is True
            assert shared_route_serves(unrouted) is False
        with patch("gateway.config.load_gateway_config", return_value=_cfg([Platform.LOCAL])):
            assert shared_route_serves(target) is True
        with patch("gateway.config.load_gateway_config", return_value=_cfg([Platform.SLACK, Platform.DISCORD])):
            assert shared_route_serves(target) is False
    finally:
        reset_hermes_home_override(token)


def test_cron_fire_delivery_adapters_lends_routed_platform_when_profile_owns_another_bot(
    tmp_path, monkeypatch,
):
    """``gateway.cron_fire._delivery_adapters`` (via ``profile_delivery_adapters``) uses the same
    per-platform ``SharedRouteAdapters`` view as the multiplex ticker."""
    from types import SimpleNamespace

    from gateway.cron_fire import _delivery_adapters

    sat_home = _sat_root(tmp_path, monkeypatch)
    primary, own_slack = _primary_adapter(), object()
    runner = SimpleNamespace(
        adapters={Platform.DISCORD: primary},
        _primary_profile_name="default",
        _profile_adapters={"sat": {Platform.SLACK: own_slack}},
        _profile_bot_platforms={"sat": {Platform.SLACK}},
    )

    token = set_hermes_home_override(str(sat_home))
    try:
        adapters = _delivery_adapters(runner, "sat")
        assert isinstance(adapters, SharedRouteAdapters)
        assert adapters.get(Platform.DISCORD, {"chat_id": "C1"}) is primary
        assert adapters.get(Platform.DISCORD, {"chat_id": "unmapped"}) is None
        assert adapters.get(Platform.SLACK) is own_slack

        # If the profile also owns a (dropped) Discord bot, it never borrows the primary on Discord.
        runner._profile_bot_platforms = {"sat": {Platform.SLACK, Platform.DISCORD}}
        dropped = _delivery_adapters(runner, "sat")
        assert isinstance(dropped, SharedRouteAdapters)
        assert dropped.get(Platform.DISCORD, {"chat_id": "C1"}) is None
        assert dropped.get(Platform.SLACK) is own_slack
    finally:
        reset_hermes_home_override(token)


def test_shared_route_adapters_observes_live_reconnect_hot_add_and_drop_mid_run(tmp_path, monkeypatch):
    """In-flight jobs hold one ``SharedRouteAdapters`` view across execution: reconnects,
    credential hot-adds, and mid-run drops on the gateway's live maps must be seen at delivery
    time — both for a profile that started with a bot and for a credentialless satellite."""
    from types import SimpleNamespace

    from cron.scheduler_delivery import _resolve_target_transport
    from gateway.cron_fire import _delivery_adapters

    sat_home = _sat_root(tmp_path, monkeypatch)
    primary, old_slack, reconnected_slack, new_discord, hot_discord, local_bot = (object() for _ in range(6))
    config = SimpleNamespace(platforms={p: PlatformConfig(enabled=True) for p in (Platform.SLACK, Platform.DISCORD)})

    def selected(view, platform):
        resolved, _error = _resolve_target_transport(
            {"id": "j1"}, platform, platform.value, {"platform": platform.value, "chat_id": "C1"},
            view, config)
        return resolved[2] if resolved else None

    token = set_hermes_home_override(str(sat_home))
    try:
        # Profile starting with its own Slack bot + LOCAL adapter.
        live = {Platform.SLACK: old_slack, Platform.LOCAL: local_bot}
        owned = {Platform.SLACK, Platform.LOCAL}
        runner = SimpleNamespace(
            adapters={Platform.DISCORD: primary, Platform.LOCAL: local_bot},
            _primary_profile_name="default",
            _profile_adapters={"sat": live},
            _profile_bot_platforms={"sat": owned},
        )
        view = _delivery_adapters(runner, "sat")
        assert isinstance(view, SharedRouteAdapters)
        assert view.owns("local") is False and view.owns(Platform.LOCAL) is False
        assert view.get(Platform.LOCAL) is None and view.get(Platform.LOCAL, {"chat_id": "C1"}) is None
        assert selected(view, Platform.SLACK) is old_slack
        assert selected(view, Platform.DISCORD) is primary

        # 1) Slack adapter reconnects in place.
        live[Platform.SLACK] = reconnected_slack
        assert selected(view, Platform.SLACK) is reconnected_slack

        # 2) Discord credential hot-added mid-run.
        owned.add(Platform.DISCORD)
        live[Platform.DISCORD] = new_discord
        assert selected(view, Platform.DISCORD) is new_discord

        # 3) Hot-added Discord bot drops while still owned -> never borrows primary.
        live.pop(Platform.DISCORD)
        assert selected(view, Platform.DISCORD) is None

        # 4) Credentialless satellite (empty adapter dict, no _profile_bot_platforms key yet)
        #    hot-adds and then drops a Discord bot mid-run.
        sat_live = {}
        sat_runner = SimpleNamespace(
            adapters={Platform.DISCORD: primary},
            _primary_profile_name="default",
            _profile_adapters={"sat": sat_live},
            _profile_bot_platforms={},
        )
        sat_view = _delivery_adapters(sat_runner, "sat")
        assert isinstance(sat_view, SharedRouteAdapters)
        assert selected(sat_view, Platform.DISCORD) is primary

        sat_runner._profile_bot_platforms.setdefault("sat", set()).add(Platform.DISCORD)
        sat_live[Platform.DISCORD] = hot_discord
        assert selected(sat_view, Platform.DISCORD) is hot_discord

        sat_live.pop(Platform.DISCORD)
        assert selected(sat_view, Platform.DISCORD) is None
    finally:
        reset_hermes_home_override(token)
