"""``reconcile-plugin-platforms`` applies one plugin's platform changes and leaves every other platform alone,
for the launch profile and a named one, without marking the untouched changes as applied."""
import asyncio
import json
import os
import threading

import pytest

from gateway.config import GatewayConfig, Platform, load_gateway_config
from gateway.platform_registry import PlatformEntry, platform_registry
from gateway.run_plugin_platforms import reconcile_plugin_platforms, reconcile_plugin_platforms_verb

OWN, OTHER = "ownchat", "otherchat"


@pytest.fixture
def chats(monkeypatch):
    """Two platforms, each registered by its own plugin; the log names every connect and disconnect."""
    from gateway.platforms.base import BasePlatformAdapter, SendResult
    monkeypatch.setattr("hermes_cli.gateway._get_restart_drain_timeout", lambda: 0.0)
    log: list[str] = []

    def factory(name):
        class _Adapter(BasePlatformAdapter):
            async def connect(self, *, is_reconnect=False):
                log.append(f"+{name}")
                self._mark_connected()
                return True

            async def disconnect(self):
                log.append(f"-{name}")
                self._mark_disconnected()

            async def send(self, chat_id, content, reply_to=None, metadata=None):
                return SendResult(success=True, message_id="1")

            async def get_chat_info(self, chat_id):
                return {"name": chat_id, "type": "dm"}

        return lambda config: _Adapter(config=config, platform=Platform(name))

    for name in (OWN, OTHER):
        platform_registry.register(PlatformEntry(
            name=name, label=name, adapter_factory=factory(name), check_fn=lambda: True, source="plugin",
            plugin_name=f"{name}-plugin"))
    yield log
    for name in (OWN, OTHER):
        platform_registry.unregister(name)


def _write(home, **platforms):
    (home / "config.yaml").write_text(json.dumps({
        "gateway": {"multiplex_profiles": False},
        "platforms": {name: {"enabled": value is not None, "token": f"{home.name}-{name}", "extra": {"v": value}}
                      for name, value in platforms.items()}}), encoding="utf-8")


async def _boot(home, monkeypatch):
    from gateway.run import GatewayRunner
    monkeypatch.setenv("HERMES_HOME", str(home))
    runner = GatewayRunner(load_gateway_config())
    _aborted, _count, _skipped, pending = await runner._start_prefilter_platforms()
    raw = await runner._start_connect_pending(pending)
    await runner._start_aggregate_connect_results(raw or [], [], [])
    await runner._note_boot_platform_signature()
    runner._running = True
    monkeypatch.setattr(runner, "_recover_primary_plugins", lambda home: [])
    return runner


@pytest.mark.asyncio
async def test_the_launch_profile_applies_only_the_plugins_own_platform(tmp_path, monkeypatch, chats):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("", encoding="utf-8")
    _write(home, ownchat=1, otherchat=1)
    runner = await _boot(home, monkeypatch)
    assert sorted(chats) == [f"+{OTHER}", f"+{OWN}"]

    async def ask():
        chats.clear()
        return await reconcile_plugin_platforms(runner, None, f"{OWN}-plugin")

    _write(home, ownchat=2, otherchat=2)
    answer = await ask()
    assert (answer["applied"], answer["restarted"], answer["stopped"]) == (True, [OWN], [])
    assert chats == [f"-{OWN}", f"+{OWN}"]

    _write(home, ownchat=None, otherchat=None)
    answer = await ask()
    assert answer["stopped"] == [OWN] and chats == [f"-{OWN}"]
    assert Platform(OTHER) in runner.adapters

    _write(home, ownchat=3, otherchat=None)
    assert (await ask())["started"] == [OWN]
    assert chats == [f"+{OWN}"]
    assert (await ask())["changed"] is False and chats == []

    # The other plugin's change was left pending, not marked as seen.
    chats.clear()
    await runner._reconcile_primary_platforms_if_changed()
    assert chats == [f"-{OTHER}"]


@pytest.mark.asyncio
async def test_a_plugin_without_a_platform_and_a_built_in_are_left_alone(tmp_path, monkeypatch, chats):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("", encoding="utf-8")
    _write(home, ownchat=1, otherchat=1)
    runner = await _boot(home, monkeypatch)
    chats.clear()
    _write(home, ownchat=2, otherchat=None, webhook=1)
    answer = await reconcile_plugin_platforms(runner, None, "someone-else")
    assert answer["applied"] is True and answer["changed"] is False and chats == []


def _edit(home, **changes):
    """Merge *changes* into config.yaml's top level (``platforms`` per platform)."""
    config = json.loads((home / "config.yaml").read_text())
    for name, block in changes.pop("platforms", {}).items():
        config["platforms"].setdefault(name, {}).update(block)
    config.update(changes)
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")


def _home_channels(runner):
    return tuple(runner.config.get_home_channel(Platform(name)).chat_id for name in (OWN, OTHER))


@pytest.mark.asyncio
@pytest.mark.parametrize("plugin", [f"{OWN}-plugin", "no-platform"])
async def test_unrelated_pending_settings_stay_out_of_the_live_environment(tmp_path, monkeypatch, chats, plugin):
    """Adapters and gates read ``os.environ``: only the plugin's own names may change there, whether the
    edit is in ``.env`` or in YAML the loader bridges. The rest stays pending for the watcher."""
    from gateway.run import _is_slack_ignored_channel
    others = {"OTHERCHAT_COLOR": "blue", "SLACK_IGNORED_CHANNELS": "C1", "UNRELATED_KEY": "x"}
    for name in ("OWNCHAT_COLOR", "SIGNAL_REQUIRE_MENTION", *others):
        monkeypatch.setenv(name, "")  # restored afterwards, whatever the reconcile writes
        monkeypatch.delenv(name)
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("", encoding="utf-8")
    _write(home, ownchat=1, otherchat=1)
    runner = await _boot(home, monkeypatch)
    chats.clear()

    (home / ".env").write_text("".join(f"{k}={v}\n" for k, v in {"OWNCHAT_COLOR": "red", **others}.items()))
    _edit(home, signal={"require_mention": True})
    answer = await reconcile_plugin_platforms(runner, None, plugin)
    own = plugin != "no-platform"
    assert answer["applied"] is True and answer["restarted"] == ([OWN] if own else [])
    assert chats == ([f"-{OWN}", f"+{OWN}"] if own else [])
    assert os.environ.get("OWNCHAT_COLOR") == ("red" if own else None)
    assert [name for name in (*others, "SIGNAL_REQUIRE_MENTION") if name in os.environ] == []
    assert not _is_slack_ignored_channel(runner.config, "C1")

    chats.clear()
    await runner._reconcile_primary_platforms_if_changed()
    assert {name: os.environ.get(name) for name in others} == others
    assert os.environ.get("SIGNAL_REQUIRE_MENTION") == "true"
    assert f"+{OTHER}" in chats and (f"+{OWN}" in chats) is not own


@pytest.mark.asyncio
async def test_an_unreadable_config_leaves_the_environment_as_it_was(tmp_path, monkeypatch, chats):
    monkeypatch.setenv("OWNCHAT_COLOR", "")
    monkeypatch.delenv("OWNCHAT_COLOR")
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("", encoding="utf-8")
    _write(home, ownchat=1)
    runner = await _boot(home, monkeypatch)
    (home / ".env").write_text("OWNCHAT_COLOR=red\n")
    (home / "config.yaml").write_text("platforms: [unclosed")
    answer = await reconcile_plugin_platforms(runner, None, f"{OWN}-plugin")
    assert answer["reason"] == "config_unreadable" and "OWNCHAT_COLOR" not in os.environ


def test_an_env_name_belongs_to_its_most_specific_platform(chats):
    from gateway.run_plugin_platforms import _env_owner
    longer = f"{OWN}_pro"
    platform_registry.register(PlatformEntry(
        name=OWN, label=OWN, adapter_factory=lambda c: None, check_fn=lambda: True, plugin_name=f"{OWN}-plugin",
        required_env=["SHARED_VENDOR_KEY", "SLACK_BOT_TOKEN"], allow_all_env="GATEWAY_ALLOW_ALL_USERS"))
    platform_registry.register(PlatformEntry(
        name=longer, label=longer, adapter_factory=lambda c: None, check_fn=lambda: True, plugin_name="pro"))
    try:
        owns = _env_owner({Platform(OWN)})
        names = ("OWNCHAT_TOKEN", "SHARED_VENDOR_KEY", "OWNCHAT_PRO_TOKEN", "SLACK_BOT_TOKEN",
                 "GATEWAY_ALLOW_ALL_USERS", "UNRELATED_KEY")
        assert [name for name in names if owns(name)] == ["OWNCHAT_TOKEN", "SHARED_VENDOR_KEY"]
    finally:
        platform_registry.unregister(longer)


@pytest.mark.asyncio
async def test_a_home_channel_edit_is_live_for_the_plugins_own_platform_only(tmp_path, monkeypatch, chats):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("", encoding="utf-8")

    def channels(chat_id):
        _edit(home, platforms={n: {"home_channel": {"platform": n, "chat_id": chat_id}} for n in (OWN, OTHER)})

    _write(home, ownchat=1, otherchat=1)
    channels("before")
    runner = await _boot(home, monkeypatch)
    chats.clear()
    channels("after")
    answer = await reconcile_plugin_platforms(runner, None, f"{OWN}-plugin")
    assert (answer["applied"], answer["changed"], chats) == (True, False, [])
    assert _home_channels(runner) == ("after", "before")
    await runner._reconcile_primary_platforms_if_changed()
    assert _home_channels(runner) == ("after", "after")


@pytest.mark.asyncio
async def test_a_named_profile_applies_only_the_plugins_own_platform(tmp_path, monkeypatch, chats):
    from agent.secret_scope import is_multiplex_active, set_multiplex_active
    root = tmp_path / ".hermes"
    named = root / "profiles" / "work"
    named.mkdir(parents=True)
    for home in (root, named):
        (home / ".env").write_text("", encoding="utf-8")
    _write(root, ownchat=1)
    _write(named, ownchat=1, otherchat=1)
    runner = await _boot(root, monkeypatch)
    launch_adapter = runner.adapters[Platform(OWN)]
    multiplexed = is_multiplex_active()
    set_multiplex_active(True)
    try:
        monkeypatch.setattr(runner, "config", GatewayConfig(multiplex_profiles=True, platforms=runner.config.platforms))
        monkeypatch.setattr("gateway.run_startup.recover_left_core_in", lambda *a, **k: [])
        runner._served_profile_homes = {"default": root, "work": named}
        await runner._start_one_profile_adapters("work", named, {})
        assert set(runner._profile_adapters["work"]) == {Platform(OWN), Platform(OTHER)}

        async def ask():
            chats.clear()
            return await reconcile_plugin_platforms(runner, "work", f"{OWN}-plugin")

        _write(named, ownchat=2, otherchat=2)
        answer = await ask()
        assert (answer["profile"], answer["restarted"], answer["stopped"]) == ("work", [OWN], [])
        assert chats == [f"-{OWN}", f"+{OWN}"]

        # Another bot of the profile that is down keeps its record: only the profile's rescan judges it.
        runner._profile_bot_platforms["work"].add(Platform.TELEGRAM)
        _write(named, ownchat=None, otherchat=None)
        assert (await ask())["stopped"] == [OWN]
        assert chats == [f"-{OWN}"] and set(runner._profile_adapters["work"]) == {Platform(OTHER)}
        # Its bot is no longer the profile's, so a route may borrow the launch profile's at once.
        assert runner._profile_bot_platforms["work"] == {Platform(OTHER), Platform.TELEGRAM}

        _write(named, ownchat=3, otherchat=None)
        assert (await ask())["started"] == [OWN]
        assert chats == [f"+{OWN}"]
        assert runner.adapters[Platform(OWN)] is launch_adapter
        assert runner._profile_bot_platforms["work"] == {Platform(OWN), Platform(OTHER), Platform.TELEGRAM}

        # The profile's own rescan still finds the other plugin's change.
        chats.clear()
        await runner._start_one_profile_adapters("work", named, {})
        assert chats == [f"-{OTHER}"]
    finally:
        set_multiplex_active(multiplexed)


def test_the_verb_refuses_an_unserved_home_and_a_missing_plugin(tmp_path, monkeypatch, chats):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("", encoding="utf-8")
    _write(home, ownchat=1)
    runner = asyncio.run(_boot(home, monkeypatch))
    runner._profile_reconcile_lock = None
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        verb = reconcile_plugin_platforms_verb(runner, loop)
        assert verb({"home": str(home)})["applied"] is False
        assert "not served" in verb({"home": str(tmp_path / "other"), "plugin": "p"})["error"]
        assert verb({"home": str(home), "plugin": f"{OWN}-plugin"})["changed"] is False
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()
