"""``reconcile-plugin-platforms`` applies one plugin's platform changes and leaves every other platform alone,
for the launch profile and a named one, without marking the untouched changes as applied."""
import asyncio
import contextlib
import json
import os
import threading
from dataclasses import replace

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
        owns = _env_owner(f"{OWN}-plugin", {Platform(OWN)})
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


# ── credentials named outside the platform's prefix ──────────────────────────────────────────────

VENDOR, REGISTERED, PORTABLE = "ACME_BOT_TOKEN", "ACME_REGISTERED_KEY", "ACME_PORTABLE_KEY"


def _declare(monkeypatch, home, key, **manifest):
    """*home*'s record of the plugin *key*, as a load of its manifest leaves it in that profile's manager."""
    from gateway.run import _profile_runtime_scope
    from hermes_cli.plugins import LoadedPlugin, discover_plugins, get_plugin_manager
    from hermes_cli.plugins_manifest import PluginManifest
    monkeypatch.setenv("HERMES_HOME", str(home))
    with _profile_runtime_scope(home):
        discover_plugins()
        monkeypatch.setitem(get_plugin_manager()._plugins, key,
                            LoadedPlugin(PluginManifest(name=key, key=key, **manifest), enabled=True))


def _reregister(name, **changes):
    platform_registry.register(replace(platform_registry.get(name), **changes))


def _dotenv(home, **values):
    (home / ".env").write_text("".join(f"{k}={v}\n" for k, v in values.items()), encoding="utf-8")


def _absent(monkeypatch, *names):
    for name in names:
        monkeypatch.setenv(name, "")  # restored afterwards, whatever a reconcile writes
        monkeypatch.delenv(name)


@contextlib.asynccontextmanager
async def _multiplexed(root, named, monkeypatch):
    """A multiplexing gateway: *root* is its launch profile, *named* the served profile ``work``."""
    from agent.secret_scope import is_multiplex_active, set_multiplex_active
    monkeypatch.setattr("gateway.run_startup.recover_left_core_in", lambda *a, **k: [])
    runner = await _boot(root, monkeypatch)
    multiplexed = is_multiplex_active()
    set_multiplex_active(True)
    try:
        runner.config.multiplex_profiles = True  # as a gateway that starts multiplexing in place does
        monkeypatch.setattr(runner, "_primary_platform_home", lambda: root)
        runner._served_profile_homes = {"default": root, "work": named}
        await runner._start_one_profile_adapters("work", named, {})
        yield runner
    finally:
        set_multiplex_active(multiplexed)


def _homes(tmp_path):
    root = tmp_path / ".hermes"
    named = root / "profiles" / "work"
    named.mkdir(parents=True)
    _dotenv(root)
    _dotenv(named)
    return root, named


def test_a_manifest_declares_its_plugins_env_names(tmp_path, monkeypatch, chats):
    """Native string and mapping entries, and a portable package's secrets under their ``env`` or default
    name. Reserved names, Hermes' own and another platform's stay out."""
    from gateway.run_plugin_platforms import _env_owner
    key = f"{OWN}-plugin"
    foreign = ["GATEWAY_ALLOW_ALL_USERS", "HERMES_YOLO_MODE", "HTTPS_PROXY", "SLACK_BOT_TOKEN", "OTHERCHAT_TOKEN"]
    _declare(monkeypatch, tmp_path, key, requires_env=["ACME_A", {"name": "ACME_B"}, {"prompt": "nameless"}, *foreign],
             optional_env=["ACME_C", {"name": "ACME_D"}])
    owns = _env_owner(key, {Platform(OWN)})
    names = ("ACME_A", "ACME_B", "ACME_C", "ACME_D", "OWNCHAT_TOKEN", "UNRELATED_KEY", *foreign)
    assert [name for name in names if owns(name)] == ["ACME_A", "ACME_B", "ACME_C", "ACME_D", "OWNCHAT_TOKEN"]
    assert not _env_owner(f"{OTHER}-plugin", {Platform(OTHER)})("ACME_A")

    _declare(monkeypatch, tmp_path, key, portable=True, config_schema={
        "token": {"type": "secret", "env": "ACME_A"}, "api_key": {"type": "secret", "required": True},
        "region": {"type": "str", "env": "ACME_REGION"}, "proxy": {"type": "secret", "env": "HTTPS_PROXY"},
        "slack": {"type": "secret", "env": "SLACK_BOT_TOKEN"}})
    owns = _env_owner(key, {Platform(OWN)})
    names = ("ACME_A", "OWNCHAT_PLUGIN_API_KEY", "ACME_REGION", "HTTPS_PROXY", "SLACK_BOT_TOKEN")
    assert [name for name in names if owns(name)] == ["ACME_A", "OWNCHAT_PLUGIN_API_KEY"]


@pytest.mark.asyncio
@pytest.mark.parametrize("watcher_first", [False, True])
async def test_a_manifest_credential_starts_the_platform_and_its_yaml_reaches_the_environment(
        tmp_path, monkeypatch, chats, watcher_first):
    """The platform is enabled by a variable only its manifest names. Whichever of the scoped reconcile and
    the watcher comes first starts it, once; the scoped one leaves the other plugin's changes pending."""
    from gateway.platforms._shared import apply_yaml_bridge
    from hermes_cli.config import get_env_value
    names = (VENDOR, "ACME_SERVER", "OTHERVENDOR_SERVER", "OTHERCHAT_COLOR")
    _absent(monkeypatch, *names)
    home = tmp_path / "home"
    home.mkdir()
    _dotenv(home)
    _declare(monkeypatch, home, f"{OWN}-plugin", requires_env=[{"name": VENDOR}], optional_env=["ACME_SERVER"])
    _declare(monkeypatch, home, f"{OTHER}-plugin", optional_env=["OTHERVENDOR_SERVER"])
    for name, server in ((OWN, "ACME_SERVER"), (OTHER, "OTHERVENDOR_SERVER")):
        _reregister(name, apply_yaml_config_fn=lambda _yaml, cfg, server=server: apply_yaml_bridge(
            cfg, [("server", server, "str")]))
    _reregister(OWN, env_enablement_fn=lambda: {"seen": get_env_value(VENDOR)} if get_env_value(VENDOR) else None,
                is_connected=lambda config: bool(config.extra.get("seen")))
    _write(home, otherchat=1)
    runner = await _boot(home, monkeypatch)
    assert chats == [f"+{OTHER}"]
    chats.clear()

    _dotenv(home, **{VENDOR: "new", "OTHERCHAT_COLOR": "blue"})
    _edit(home, ownchat={"server": "own.example"}, otherchat={"server": "other.example"})
    everything = {VENDOR: "new", "ACME_SERVER": "own.example", "OTHERVENDOR_SERVER": "other.example",
                  "OTHERCHAT_COLOR": "blue"}

    def live():
        return {name: os.environ[name] for name in names if name in os.environ}

    if watcher_first:
        await runner._reconcile_primary_platforms_if_changed()
        assert live() == everything and sorted(chats) == [f"+{OTHER}", f"+{OWN}", f"-{OTHER}"]
        chats.clear()
        assert (await reconcile_plugin_platforms(runner, None, f"{OWN}-plugin"))["changed"] is False
        assert live() == everything and chats == []
        return
    answer = await reconcile_plugin_platforms(runner, None, f"{OWN}-plugin")
    assert answer["started"] == [OWN] and chats == [f"+{OWN}"]
    assert live() == {VENDOR: "new", "ACME_SERVER": "own.example"}
    chats.clear()
    await runner._reconcile_primary_platforms_if_changed()
    assert live() == everything and chats == [f"-{OTHER}", f"+{OTHER}"]


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", [True, False], ids=["plugin", "full"])
@pytest.mark.parametrize("profile", ["standalone", "primary", "named"])
@pytest.mark.parametrize("name", [VENDOR, REGISTERED, PORTABLE])
async def test_rotating_a_credential_only_the_adapter_reads_restarts_it(
        tmp_path, monkeypatch, chats, profile, name, scoped):
    """The config never carries the value. A gate the runner reads itself restarts nothing."""
    from hermes_cli.config import get_env_value
    _absent(monkeypatch, name, "ACME_USERS")
    root, named = _homes(tmp_path)
    home = named if profile == "named" else root
    _declare(monkeypatch, home, f"{OWN}-plugin", **(
        {"portable": True, "config_schema": {"key": {"type": "secret", "env": PORTABLE}}} if name == PORTABLE
        else {"requires_env": [VENDOR], "optional_env": ["ACME_USERS"]}))
    read, make = [], platform_registry.get(OWN).adapter_factory

    def reads_it(config):
        read.append(get_env_value(name))
        return make(config)

    _reregister(OWN, adapter_factory=reads_it, required_env=[REGISTERED], allowed_users_env="ACME_USERS")
    _dotenv(home, **{name: "old"})
    if profile != "named":
        monkeypatch.setenv(name, "old")  # as the gateway's own start loads its .env
    for each in (root, named):
        _write(each, ownchat=1 if each == home else None, otherchat=1)

    async with contextlib.AsyncExitStack() as stack:
        if profile == "standalone":
            runner = await _boot(root, monkeypatch)
        else:
            runner = await stack.enter_async_context(_multiplexed(root, named, monkeypatch))
            if profile == "primary":  # its prints and adapters under multiplexing
                await runner.reconcile_profile_platforms(None, reason="test")
        which = "work" if profile == "named" else None

        async def ask():
            chats.clear()
            if scoped:
                return await reconcile_plugin_platforms(runner, which, f"{OWN}-plugin")
            return await runner.reconcile_profile_platforms(which, reason="test")

        assert (await ask())["changed"] is False and read[-1] == "old"
        _dotenv(home, **{name: "new"})
        assert (await ask())["restarted"] == [OWN]
        assert chats == [f"-{OWN}", f"+{OWN}"] and read[-1] == "new"
        _dotenv(home, **{name: "new", "ACME_USERS": "someone"})
        assert (await ask())["changed"] is False and chats == []


@pytest.mark.asyncio
async def test_a_manifest_does_not_take_over_names_another_platforms_entry_claims(tmp_path, monkeypatch, chats):
    """The plugin's manifest repeats names the other platform's registry entry declares: neither its
    credential nor its YAML gate is published or hashed for this plugin, and both wait for the watcher."""
    from gateway.config import PlatformConfig
    from gateway.platforms._shared import apply_yaml_bridge
    from gateway.run_platform_reconcile import platform_build_print
    from gateway.run_plugin_platforms import _env_owner
    claimed = ("VENDOR_BOT_TOKEN", "VENDOR_USERS", "VENDOR_POLICY", "VENDOR_ENABLE", "VENDORTOOL_KEY")
    _absent(monkeypatch, *claimed, VENDOR)
    home, key = tmp_path / "home", f"{OWN}-plugin"
    home.mkdir()
    _dotenv(home)
    _write(home, ownchat=1, otherchat=1)
    _declare(monkeypatch, home, key, requires_env=[VENDOR, *claimed])
    _reregister(OTHER, required_env=["VENDOR_BOT_TOKEN"], allowed_users_env="VENDOR_USERS",
                own_policy_env=("VENDOR_POLICY", ""), env_enable_credentials=("VENDOR_ENABLE",),
                shared_env_prefixes=("VENDORTOOL_",),
                apply_yaml_config_fn=lambda _yaml, cfg: apply_yaml_bridge(cfg, [("users", "VENDOR_USERS", "str")]))

    def selected():
        owns = _env_owner(key, {Platform(OWN)})
        prints = {n: platform_build_print(Platform(OWN), PlatformConfig(enabled=True), home, dotenv=dotenv).env
                  for n, dotenv in {"": {}, **{n: {n: "x"} for n in (VENDOR, *claimed)}}.items()}
        return [n for n in (VENDOR, *claimed) if owns(n)], [n for n in (VENDOR, *claimed) if prints[n] != prints[""]]

    assert selected() == ([VENDOR], [VENDOR])
    runner = await _boot(home, monkeypatch)
    chats.clear()
    _dotenv(home, VENDOR_BOT_TOKEN="new")
    _edit(home, otherchat={"users": "alice"})
    answer = await reconcile_plugin_platforms(runner, None, key)
    assert answer["changed"] is False and chats == [] and not {*claimed} & os.environ.keys()
    await runner._reconcile_primary_platforms_if_changed()
    assert (os.environ["VENDOR_BOT_TOKEN"], os.environ["VENDOR_USERS"]) == ("new", "alice")
    assert chats == [f"-{OTHER}", f"+{OTHER}"]

    # A credential both entries declare is each one's own: a rotation must reach both adapters.
    _reregister(OWN, required_env=["VENDOR_BOT_TOKEN"])
    assert selected() == ([VENDOR, "VENDOR_BOT_TOKEN"],) * 2


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", [True, False], ids=["plugin", "full"])
async def test_a_plugins_credential_restarts_each_of_its_platforms(tmp_path, monkeypatch, chats, scoped):
    """One plugin, two platforms, one vendor credential only one of their entries lists: both adapters read
    it. A third platform, another plugin's or one without an owner, keeps what its entry claims."""
    from gateway.config import PlatformConfig
    from gateway.run_platform_reconcile import platform_build_print
    third = "thirdchat"
    _absent(monkeypatch, VENDOR, "THIRD_KEY")
    home, key = tmp_path / "home", f"{OWN}-plugin"
    home.mkdir()
    _dotenv(home, **{VENDOR: "old"})
    monkeypatch.setenv(VENDOR, "old")  # as the gateway's own start loads its .env
    _write(home, ownchat=1, otherchat=1)
    _declare(monkeypatch, home, key, requires_env=[VENDOR, "THIRD_KEY"])
    _reregister(OWN, required_env=[VENDOR])
    _reregister(OTHER, plugin_name=key)
    try:
        for owner in ("third-plugin", ""):
            platform_registry.register(PlatformEntry(
                name=third, label=third, adapter_factory=lambda c: None, check_fn=lambda: False, plugin_name=owner,
                required_env=["THIRD_KEY"]))
            for name in (OWN, OTHER):
                empty, vendor, foreign = (platform_build_print(
                    Platform(name), PlatformConfig(enabled=True), home, dotenv=dotenv).env
                    for dotenv in ({}, {VENDOR: "x"}, {"THIRD_KEY": "x"}))
                assert vendor != empty and foreign == empty
    finally:
        platform_registry.unregister(third)

    runner = await _boot(home, monkeypatch)
    chats.clear()
    _dotenv(home, **{VENDOR: "new"})
    answer = await (reconcile_plugin_platforms(runner, None, key) if scoped
                    else runner.reconcile_profile_platforms(None, reason="test"))
    assert sorted(answer["restarted"]) == [OTHER, OWN] and os.environ[VENDOR] == "new"
    assert sorted(chats) == [f"+{OTHER}", f"+{OWN}", f"-{OTHER}", f"-{OWN}"]


@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", [True, False], ids=["plugin", "full"])
@pytest.mark.parametrize("declared_by", ["manifest", "sibling entry"])
async def test_a_declared_credential_under_a_siblings_prefix_restarts_both_platforms(
        tmp_path, monkeypatch, chats, declared_by, scoped):
    """``acme_chat`` and ``acme_alerts`` of one plugin share the declared ``ACME_CHAT_TOKEN``. An undeclared
    name stays with the platform whose prefix it has, a gate restarts neither, and names under another
    plugin's or a built-in platform's prefix stay out although declared."""
    chat, alerts, foreign, key = "acme_chat", "acme_alerts", "acme_chat_pro", "acme"
    token, extra, users, thread = ("ACME_CHAT_TOKEN", "ACME_CHAT_EXTRA", "ACME_CHAT_ALLOWED_USERS",
                                   "ACME_CHAT_HOME_CHANNEL_THREAD_ID")
    outside = ["ACME_CHAT_PRO_TOKEN", "SLACK_BOT_TOKEN"]
    _absent(monkeypatch, token, extra, users, thread, *outside)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv(token, "old")  # as the gateway's own start loads its .env
    _dotenv(home, **{token: "old"})
    names = [token, *outside]
    _declare(monkeypatch, home, key, optional_env=[users, thread, *(names if declared_by == "manifest" else ())])
    make = platform_registry.get(OWN).adapter_factory

    def factory(name):
        def build(config):
            adapter = make(config)
            adapter.platform = Platform(name)
            chats.append(name)
            return adapter
        return build

    entries = {chat: {"plugin_name": key, "allowed_users_env": users, "cron_deliver_env_var": "ACME_CHAT_HOME_CHANNEL"},
               alerts: {"plugin_name": key, "required_env": [] if declared_by == "manifest" else names},
               foreign: {"plugin_name": "acme-pro"}}
    try:
        for name, fields in entries.items():
            platform_registry.register(PlatformEntry(
                name=name, label=name, adapter_factory=factory(name), check_fn=lambda: True, source="plugin", **fields))
        _write(home, **{name: 1 for name in entries})
        runner = await _boot(home, monkeypatch)

        async def restarted(**env):
            _dotenv(home, **env)
            chats.clear()
            answer = await (reconcile_plugin_platforms(runner, None, key) if scoped
                            else runner.reconcile_profile_platforms(None, reason="test"))
            assert sorted(n for n in chats if n in entries) == sorted(answer["restarted"])
            return sorted(answer["restarted"])

        env = {token: "new"}
        assert await restarted(**env) == [alerts, chat]
        env[extra] = "x"
        assert await restarted(**env) == [chat]
        env |= {users: "someone", thread: "7"}
        assert await restarted(**env) == []
        env |= dict.fromkeys(outside, "x")
        assert alerts not in await restarted(**env)
    finally:
        for name in entries:
            platform_registry.unregister(name)


# ── dependency verdicts ──────────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_a_dependency_failure_and_its_recovery_replace_only_the_plugins_own_reason(
        tmp_path, monkeypatch, chats):
    met = {OWN: True}
    _absent(monkeypatch, "OWNCHAT_TOKEN")
    _reregister(OWN, check_fn=lambda: met[OWN], env_enablement_fn=lambda: {"on": True},
                is_connected=lambda _config: True)
    home = tmp_path / "home"
    home.mkdir()
    _dotenv(home, OWNCHAT_TOKEN="t")
    monkeypatch.setenv("OWNCHAT_TOKEN", "t")
    _write(home)
    runner = await _boot(home, monkeypatch)
    runner._primary_blocked_platforms = {OTHER: "its own reason"}
    assert Platform(OWN) in runner.adapters

    async def ask():
        chats.clear()
        answer = await reconcile_plugin_platforms(runner, None, f"{OWN}-plugin")
        recorded = runner.platform_change_ledger.drain("default")
        assert (recorded["platforms"], recorded["reasons"]) == (answer["platforms"], answer["reasons"])
        return answer

    met[OWN] = False
    answer = await ask()
    assert answer["stopped"] == [OWN] and chats == [f"-{OWN}"]
    assert answer["platforms"][OWN] == "unavailable" and "dependencies" in answer["reasons"][OWN]
    assert answer["reasons"][OTHER] == "its own reason"

    met[OWN] = True
    answer = await ask()
    assert answer["started"] == [OWN] and chats == [f"+{OWN}"]
    assert answer["platforms"][OWN] == "connected" and answer["reasons"] == {OTHER: "its own reason"}


# ── the named-profile executor both paths share ──────────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("scoped", [True, False], ids=["plugin", "rescan"])
async def test_a_failed_named_profile_start_releases_its_claims_and_is_retried(
        tmp_path, monkeypatch, chats, scoped):
    root, named = _homes(tmp_path)
    _write(root)
    _write(named, otherchat=1)
    async with _multiplexed(root, named, monkeypatch) as runner:
        async def ask():
            chats.clear()
            if scoped:
                return await reconcile_plugin_platforms(runner, "work", f"{OWN}-plugin")
            return await runner._start_one_profile_adapters("work", named, {})

        stage, held = runner._stage_or_defer_adapter, []

        def fails_once_staged(candidate, claimed, batch):
            stage(candidate, claimed, batch)
            held.extend(runner._secondary_held_claims)
            raise RuntimeError("staging failed")

        _write(named, ownchat=1, otherchat=1)
        monkeypatch.setattr(runner, "_stage_or_defer_adapter", fails_once_staged)
        with pytest.raises(RuntimeError, match="staging failed"):
            await ask()
        assert held == [("work", Platform(OWN))] and not runner._secondary_held_claims
        assert f"+{OWN}" not in chats and set(runner._profile_adapters["work"]) == {Platform(OTHER)}

        monkeypatch.setattr(runner, "_stage_or_defer_adapter", stage)
        await ask()
        assert chats == [f"+{OWN}"] and set(runner._profile_adapters["work"]) == {Platform(OWN), Platform(OTHER)}


@pytest.mark.asyncio
async def test_the_plugin_path_and_a_rescan_leave_a_named_profile_in_the_same_state(tmp_path, monkeypatch, chats):
    """The same edits through either path; with nothing else edited they agree at every step."""
    async def walk(base, scoped):
        root, named = _homes(base)
        _write(root)
        _write(named, ownchat=1, otherchat=1)
        steps = []
        async with _multiplexed(root, named, monkeypatch) as runner:
            other = runner._profile_adapters["work"][Platform(OTHER)]
            other_config = runner._profile_configs["work"].platforms[Platform(OTHER)]
            for value in (2, None, 3, 3):
                chats.clear()
                _write(named, ownchat=value, otherchat=1)
                if scoped:
                    answer = await reconcile_plugin_platforms(runner, "work", f"{OWN}-plugin")
                    assert runner._profile_configs["work"].platforms[Platform(OTHER)] is other_config
                else:
                    answer = await runner.reconcile_profile_platforms("work", reason="test")
                assert runner._profile_adapters["work"][Platform(OTHER)] is other
                steps.append((answer, list(chats), set(runner._profile_bot_platforms["work"]),
                              runner._profile_configs["work"].platforms[Platform(OWN)].extra["v"],
                              runner.platform_plan_in_flight("work")))
        return steps

    scoped = await walk(tmp_path / "scoped", True)
    assert [bots for _answer, _log, bots, _v, _plan in scoped] == [
        {Platform(OWN), Platform(OTHER)}, {Platform(OTHER)}, *[{Platform(OWN), Platform(OTHER)}] * 2]
    assert [log for _answer, log, *_rest in scoped] == [[f"-{OWN}", f"+{OWN}"], [f"-{OWN}"], [f"+{OWN}"], []]
    assert scoped == await walk(tmp_path / "full", False)


async def _boot_for_reload(tmp_path, monkeypatch, chats):
    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").write_text("", encoding="utf-8")
    _write(home, ownchat=1, otherchat=1)
    runner = await _boot(home, monkeypatch)
    chats.clear()
    return home, runner


@pytest.mark.asyncio
@pytest.mark.parametrize("restart_seen", ["pending", "draining", "during_the_read"])
async def test_a_plugin_reload_waits_out_a_restart_and_runs_if_it_is_cancelled(
        tmp_path, monkeypatch, chats, restart_seen):
    """The restart loads the new plugin code anyway, so the reload takes no live adapter down for it
    (#174598). Calling the restart off applies the reload that was held back."""
    from gateway.restart_when_idle import cancel_update_pause
    home, runner = await _boot_for_reload(tmp_path, monkeypatch, chats)
    live, seen = dict(runner.adapters), runner._primary_platform_signature
    _write(home, ownchat=2, otherchat=1)
    read_config = runner._load_primary_platforms_now

    def restart_requested_meanwhile():
        runner._restart_requested = True
        return read_config()

    if restart_seen == "during_the_read":
        monkeypatch.setattr(runner, "_load_primary_platforms_now", restart_requested_meanwhile)
    runner._restart_requested = restart_seen == "pending"
    runner._draining = restart_seen == "draining"

    answer = await runner.reconcile_profile_platforms(None, reason="reload-plugins")
    assert (answer["applied"], answer["changed"], answer["restarted"]) == (True, False, []), answer
    assert chats == [] and runner.adapters == live
    assert runner._primary_platform_signature == seen

    monkeypatch.setattr(runner, "_load_primary_platforms_now", read_config)
    runner._draining, runner._restart_requested = False, True  # still pending, so it can be called off
    assert cancel_update_pause(runner)["cancelled"] is True
    await asyncio.gather(*runner._background_tasks)
    assert chats == [f"-{OWN}", f"+{OWN}"]


@pytest.mark.asyncio
async def test_an_explicit_config_reload_yields_to_a_restart_asked_for_while_it_reads(tmp_path, monkeypatch, chats):
    """``--config``: the reload compares plugin code only, on its own path to retiring an adapter."""
    _home, runner = await _boot_for_reload(tmp_path, monkeypatch, chats)
    read_print = runner._primary_build_print
    prints = runner._primary_build_prints
    prints.update({platform: replace(built, plugin="old code") for platform, built in prints.items()})

    def updated_plugin(platform, settings):
        runner._restart_requested = True
        return replace(read_print(platform, settings), plugin="new code")

    monkeypatch.setattr(runner, "_primary_config_is_file_backed", lambda: False)
    monkeypatch.setattr(runner, "_primary_build_print", updated_plugin)
    answer = await runner.reconcile_profile_platforms(None, reason="plugin-reloaded")
    assert answer["changed"] is False and chats == []
    assert runner._deferred_plugin_reload is True


@pytest.mark.asyncio
async def test_a_config_edit_is_still_applied_while_a_restart_is_pending(tmp_path, monkeypatch, chats):
    """Only a plugin reload waits: the edit it left unacknowledged is the watcher's to apply."""
    home, runner = await _boot_for_reload(tmp_path, monkeypatch, chats)
    runner._restart_requested = True
    _write(home, ownchat=2, otherchat=1)
    await runner.reconcile_profile_platforms(None, reason="plugin-reloaded")
    assert chats == []
    await runner._reconcile_primary_platforms_if_changed()
    assert chats == [f"-{OWN}", f"+{OWN}"] and Platform(OWN) in runner.adapters
