"""Catalog platforms a home does not have yet: listed by every setup surface, installed on pick.

Also: a platform plugin installed after this process imported config is labelled and masked from
its own manifest on the Channels card, not shown as raw env names in plain text.
"""

import contextlib
import os

import pytest

from gateway.platform_registry import PlatformEntry, platform_registry
from hermes_cli import catalog_platform_listing, gateway, plugins_cmd, setup
from hermes_cli.config import load_config, save_config
from hermes_constants import get_hermes_home


LABS = "https://github.com/NousResearch/hermes-labs-plugins"


@pytest.fixture
def fixture_catalog(monkeypatch):
    """A small catalog, one entry per rule the list applies, instead of the shipped one."""
    from hermes_cli import plugin_catalog
    from hermes_cli.plugin_catalog import PluginCatalogEntry

    def entry(name, tier, repo="https://github.com/NousResearch/hermes-official-plugins", category="platform"):
        return PluginCatalogEntry(name=name, repo=repo, sha="1" * 40, description=f"{name} platform. Disclosure — Sends messages. Opens a local webhook.",
                                  maintainer="Nous Research", tier=tier, category=category)

    entries = [entry("chatone", "official"), entry("chattwo", "verified"), entry("labschat", "community", repo=LABS),
               entry("commchat", "community", repo="https://github.com/someone/commchat"),
               entry("toolx", "official", category="desktop")]
    monkeypatch.setattr(plugin_catalog, "load_catalog_live", lambda: list(entries))
    monkeypatch.setattr(plugin_catalog, "load_catalog", lambda *a, **k: list(entries))
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)  # the suite's opt-out; config decides here


def test_only_supported_catalog_platforms_are_offered_not_labs_or_community(fixture_catalog):
    from hermes_cli.catalog_platform_listing import available_catalog_platforms, install_catalog_platform

    rows = {row.name: row for row in available_catalog_platforms(provided=())}
    # Hermes Labs, community and non-platform entries are not setup picks: the plugin browser has them.
    assert set(rows) == {"chatone", "chattwo"}
    assert rows["chatone"].badge == "official" and rows["chattwo"].badge == "verified"
    assert rows["chatone"].install_command == "hermes plugins install chatone"
    assert rows["chatone"].summary == "chatone platform." and rows["chatone"].blocked == ""
    assert rows["chatone"].disclosure == "Sends messages. Opens a local webhook."
    wire = rows["chatone"].to_dict()
    assert (wire["disclosure"], wire["disclosure_more"]) == ("Sends messages.", "Opens a local webhook.")
    assert "chatone" not in {row.name for row in available_catalog_platforms(provided={"chatone"})}
    for name in ("labschat", "commchat"):  # a hand-crafted request does not get past the list's rule
        refused = install_catalog_platform(name)
        assert refused["ok"] is False and "not a catalog platform this home can add" in refused["error"]
    assert not (get_hermes_home() / "plugins" / "labschat").exists()


def test_setup_menu_lists_catalog_platforms_and_lazy_off_says_why(fixture_catalog):
    from hermes_cli import gateway

    rows = gateway._all_platforms(catalog=True)
    pick = next(p for p in rows if p["key"] == "chatone" and p.get("_catalog_platform"))
    assert gateway._platform_status(pick) == "not installed · official"
    assert not any(p["key"] == "labschat" and p.get("_catalog_platform") for p in rows)
    assert not any(p.get("_catalog_platform") for p in gateway._all_platforms())  # summaries: no progress

    (get_hermes_home() / "config.yaml").write_text("security:\n  allow_lazy_installs: false\n", encoding="utf-8")
    from hermes_cli.catalog_platform_listing import install_catalog_platform
    refused = install_catalog_platform("chatone")
    assert refused["ok"] is False and "allow_lazy_installs is off" in refused["error"]
    assert refused["install_command"] == "hermes plugins install chatone"


def test_setup_wizard_prints_the_whole_disclosure_before_it_asks(fixture_catalog, monkeypatch, capsys):
    from hermes_cli.gateway_setup_wizard import _install_catalog_pick

    shown = []

    def decline(*args):
        shown.append(capsys.readouterr().out)
        return False

    monkeypatch.setattr(gateway, "prompt_yes_no", decline)
    row = next(r for r in catalog_platform_listing.available_catalog_platforms(provided=()) if r.name == "chatone")
    assert _install_catalog_pick(row) == []
    assert len(shown) == 1 and "Sends messages. Opens a local webhook." in shown[0]


@pytest.fixture
def gateway_catalog_setup(fixture_catalog, monkeypatch):
    def admit(enabled, disabled, **kwargs):
        saved = load_config()
        saved["plugins"].update(enabled=sorted(enabled), disabled=sorted(disabled))
        save_config(saved)

    monkeypatch.setattr("hermes_cli.plugins_admission.admit_plugin_set_change", admit)
    monkeypatch.setattr(gateway, "_is_service_running", lambda: False)
    monkeypatch.setattr("hermes_cli.gateway_setup_service.ensure_gateway_service", lambda **kwargs: None)


@pytest.mark.parametrize("existing_config", [False, True])
def test_gateway_setup_keeps_catalog_enable_and_earlier_wizard_choices(gateway_catalog_setup, monkeypatch, existing_config):
    def install(name):
        assert plugins_cmd._set_plugin_enabled(name, enable=True)
        assert name in load_config()["plugins"]["enabled"]
        return {"ok": True, "plugin_name": name, "platforms": []}

    monkeypatch.setattr(catalog_platform_listing, "install_catalog_platform", install)
    monkeypatch.setattr(setup, "prompt_checklist", lambda _, items, pre: [next(
        i for i, item in enumerate(items) if "chatone" in item)])
    monkeypatch.setattr(gateway, "prompt_yes_no", lambda *args: True)
    if existing_config:
        save_config(load_config())
    config = load_config()
    config["agent"]["max_turns"] = 37
    setup._run_setup_section(config, "gateway")

    saved = load_config()
    assert "chatone" in saved["plugins"].get("enabled", [])
    assert saved["agent"]["max_turns"] == 37


def test_gateway_setup_keeps_catalog_enable_after_back_from_plugin_form(gateway_catalog_setup, monkeypatch):
    navigate = setup._handle_setup_menu_navigation
    event = setup.MenuNavigationEvent
    scope = platform_registry.current_scope_key()
    visits = []

    def prompt(answer):
        start = navigate(event.BEGIN)
        assert start is not None
        if start.should_replay:
            answer = start.replay_value
            visits.append("replay")
        navigate(event.RESOLVE, answer)
        return answer

    def form():
        visits.append("form")
        navigate(event.BEGIN)
        if visits.count("form") == 1:
            navigate(event.BACK)
        navigate(event.RESOLVE, True)

    def install(name):
        visits.append("install")
        assert plugins_cmd._set_plugin_enabled(name, enable=True)
        entry = PlatformEntry(name=name, label=name, plugin_name=name, setup_fn=form,
                              adapter_factory=lambda cfg: None, check_fn=lambda: True, required_env=["CHATONE_TOKEN"])
        platform_registry.register(entry, scope=scope)
        return {"ok": True, "plugin_name": name, "platforms": [name]}

    monkeypatch.setattr(catalog_platform_listing, "install_catalog_platform", install)
    monkeypatch.setattr(catalog_platform_listing, "refresh_platform_plugins", lambda: None)
    monkeypatch.setattr(setup, "prompt_checklist", lambda _, items, pre: prompt([
        next(i for i, item in enumerate(items) if "chatone" in item)]))
    monkeypatch.setattr(gateway, "prompt_yes_no", lambda *args: prompt(True))
    save_config(load_config())
    try:
        with setup._setup_navigation_scope():
            setup._run_setup_section(load_config(), "gateway")
    finally:
        platform_registry.unregister("chatone", scope=scope)
    assert visits == ["install", "form", "replay", "form"]
    assert "chatone" in load_config()["plugins"].get("enabled", [])


def test_platform_plugin_installed_after_import_is_labelled_and_masked():
    from hermes_cli.web_routers.messaging import _messaging_env_info
    from hermes_cli.web_server_messaging import _messaging_platform_catalog

    plugin_dir = get_hermes_home() / "plugins" / "lateplat"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(
        "name: lateplat\nkind: platform\nlabel: Late Platform\n"
        "requires_env:\n  - name: LATEPLAT_APP_SECRET\n    prompt: App Secret\n"
        "optional_env:\n  - name: LATEPLAT_ALLOWED_USERS\n    prompt: Allowed users\n    password: false\n",
        encoding="utf-8")
    entry = PlatformEntry(name="lateplat", label="Late Platform", adapter_factory=lambda cfg: None,
                          check_fn=lambda: True, required_env=["LATEPLAT_APP_SECRET"], plugin_name="lateplat")
    scope = platform_registry.current_scope_key()
    platform_registry.register(entry, scope=scope)
    try:
        card = next(c for c in _messaging_platform_catalog() if c["id"] == "lateplat")
        assert card["env_vars"] == ("LATEPLAT_APP_SECRET", "LATEPLAT_ALLOWED_USERS")
        secret = _messaging_env_info("LATEPLAT_APP_SECRET", card["env_info"].get("LATEPLAT_APP_SECRET"))
        assert secret["is_password"] is True and secret["prompt"] == "App Secret"
        assert _messaging_env_info("LATEPLAT_ALLOWED_USERS", card["env_info"]["LATEPLAT_ALLOWED_USERS"])["is_list"]
    finally:
        platform_registry.unregister("lateplat", scope=scope)


def _install_late_platform(dir_name: str, platform: str, *, catalog_name: str = "",
                           repo: str = "https://github.com/NousResearch/hermes-official-plugins") -> None:
    """What an installer running in another process leaves behind: the tree, its install record when
    it came from the catalog, and the enable in config.yaml."""
    import json

    home = get_hermes_home()
    plugin_dir = home / "plugins" / dir_name
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(f"name: {dir_name}\nkind: platform\nversion: 1.0.0\n", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(
        "def register(ctx):\n"
        f"    ctx.register_platform(name={platform!r}, label='Late', adapter_factory=lambda cfg: None,\n"
        "                          check_fn=lambda: True, required_env=['LATE_TOKEN'])\n", encoding="utf-8")
    if catalog_name:
        record = {"catalog": {"name": catalog_name, "repo": repo, "tier": "official" if repo != LABS else "community",
                              "sha": "0" * 40, "pin": "0" * 40}}
        (home / "plugins" / ".install-metadata.json").write_text(json.dumps({dir_name: record}), encoding="utf-8")
    (home / "config.yaml").write_text(f"plugins:\n  enabled:\n    - {dir_name}\n", encoding="utf-8")


def test_channels_page_open_before_an_install_elsewhere_lists_it_on_the_next_read():
    from hermes_cli.web_server_messaging import _messaging_platform_catalog

    assert "lateplug" not in {card["id"] for card in _messaging_platform_catalog()}  # discovery ran, cached
    _install_late_platform("lateplug", "lateplug")
    assert "lateplug" in {card["id"] for card in _messaging_platform_catalog()}


def test_install_between_a_backends_start_and_its_first_channels_read_is_listed():
    from hermes_cli.plugins import discover_plugins
    from hermes_cli.web_server_messaging import _messaging_platform_catalog

    discover_plugins()  # the backend's start loads the plugins of that moment
    _install_late_platform("lateplug", "lateplug")  # the background default install lands
    assert "lateplug" in {card["id"] for card in _messaging_platform_catalog()}


@pytest.mark.parametrize("home_named", ["by its full path", "relative to the working directory"])
def test_first_channels_read_keeps_the_plugins_a_backend_loaded_at_start(home_named, monkeypatch):
    """A backend holds live objects of the plugins it loaded at start (a plugin's own server, the
    callbacks it registered). With no install since, its first Channels read finds the registry
    current and loads nothing again: a second load leaves those objects on one copy of the plugin's
    modules and every later import on another. ``HERMES_HOME=./root`` is supported and names the
    directory the plugin manager holds by its full path: the read compares the tree as the load saw it."""
    from hermes_cli.plugins import discover_plugins
    from hermes_cli.web_server_messaging import _messaging_platform_catalog

    if home_named == "relative to the working directory":
        home = get_hermes_home()
        monkeypatch.chdir(home.parent)
        monkeypatch.setenv("HERMES_HOME", os.path.join(".", home.name))
        assert not get_hermes_home().is_absolute()
    plugin_dir = get_hermes_home() / "plugins" / "stayplug"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text("name: stayplug\nversion: 1.0.0\n", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(  # one more character each time this process runs the module
        "from pathlib import Path\n"
        "with open(Path(__file__).with_name('loads'), 'a') as f:\n    f.write('x')\n"
        "def register(ctx):\n    pass\n", encoding="utf-8")
    (get_hermes_home() / "config.yaml").write_text("plugins:\n  enabled:\n    - stayplug\n", encoding="utf-8")

    discover_plugins()  # the backend's start
    assert (plugin_dir / "loads").read_text() == "x"
    _messaging_platform_catalog()  # its first Channels read; nothing was installed in between
    assert (plugin_dir / "loads").read_text() == "x"


@pytest.mark.parametrize("missing", [[], ["chat-sdk"]])
def test_catalog_install_without_a_card_keeps_warnings_and_explains_restart(fixture_catalog, monkeypatch, missing):
    def install(source, *, force, enable, catalog_name):
        assert enable and catalog_name == "chatone"
        return {"ok": True, "plugin_name": catalog_name, "warnings": ["Installer note"],
                "restart_required": bool(missing),
                "activation": {"missing_dependencies": missing, "missing_in": ["backend"]} if missing else None}

    monkeypatch.setattr("hermes_cli.plugins_cmd_install.dashboard_install_plugin", install)
    monkeypatch.setattr("hermes_cli.plugins_loader.installed_in_selected_environment", lambda deps: True)
    result = catalog_platform_listing.install_catalog_platform("chatone")
    assert result["ok"] and result["platforms"] == []
    assert "Installer note" in result["warnings"]
    advice = " ".join(result["warnings"]).lower()
    assert "restart" in advice
    if missing:
        assert "chat-sdk" in advice and "dashboard" in advice


def test_catalog_platform_installed_by_another_process_is_not_offered_and_install_says_already(fixture_catalog):
    from hermes_cli.catalog_platform_listing import available_catalog_platforms, install_catalog_platform

    assert "chatone" in {row.name for row in available_catalog_platforms()}  # the page drew it as installable
    _install_late_platform("chatone", "chatone", catalog_name="chatone")  # the background default install lands
    assert "chatone" not in {row.name for row in available_catalog_platforms()}
    result = install_catalog_platform("chatone")  # the stale page's Install click
    assert result["ok"] is True and result["already_installed"] is True
    assert result["plugin_name"] == "chatone" and result["platforms"] == ["chatone"]


def test_an_installed_labs_platform_keeps_its_channel_card(fixture_catalog):
    # A home that already has a Hermes Labs platform (installed by hand or by the left-core migration)
    # configures it like any other: only the not-installed offer leaves out Labs.
    from hermes_cli.catalog_platform_listing import available_catalog_platforms
    from hermes_cli.web_server_messaging import _messaging_platform_catalog

    _install_late_platform("labschat", "labschat", catalog_name="labschat", repo=LABS)
    assert "labschat" in {card["id"] for card in _messaging_platform_catalog()}
    assert "labschat" not in {row.name for row in available_catalog_platforms()}


def test_channels_page_poll_signature_moves_when_a_platform_plugin_lands_elsewhere():
    import asyncio

    from hermes_cli.web_routers.messaging import get_messaging_platforms_signature

    def poll():
        return asyncio.run(get_messaging_platforms_signature())["signature"]

    loaded = poll()
    assert poll() == loaded  # nothing moved: the page does not reload
    _install_late_platform("lateplug", "lateplug")  # the background default install lands
    assert poll() != loaded


_WORKS = """from gateway.platforms.base import BasePlatformAdapter
def register(ctx):
    ctx.register_platform(name="brokenchat", label="Broken Chat", adapter_factory=lambda config: None, check_fn=lambda: True)
"""
_NEEDS_SDK = "import an_sdk_that_is_gone\n"


def _put_brokenchat(home, code, version="1.0.0", enabled=True):
    """``brokenchat`` in *home* as an install or update leaves it: files replaced, config enabling it."""
    plugin = home / "plugins" / "brokenchat"
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.yaml").write_text(f"name: brokenchat\nkind: platform\nversion: {version}\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(code, encoding="utf-8")
    (home / "config.yaml").write_text(
        f"plugins:\n  enabled: [brokenchat]\nplatforms:\n  brokenchat:\n    enabled: {str(enabled).lower()}\n", encoding="utf-8")


@contextlib.contextmanager
def _agent_home(home):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    token = set_hermes_home_override(home)
    try:
        yield
    finally:
        reset_hermes_home_override(token)


def _brokenchat_card(profile=None):
    import asyncio

    from hermes_cli.web_routers.messaging import get_messaging_platforms
    cards = asyncio.run(get_messaging_platforms(profile=profile) if profile else get_messaging_platforms())["platforms"]
    return next((c for c in cards if c["id"] == "brokenchat"), None)


_BROKEN = ("fatal", "plugin_load_failed")


def _failure(card):
    return card["state"], card["error_code"]


def test_an_enabled_platform_plugin_that_cannot_load_keeps_its_card_and_says_why():
    """#170885: after an update broke the plugin, the channel vanished from the Messaging page."""
    home = get_hermes_home()
    _put_brokenchat(home, _NEEDS_SDK)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    assert _brokenchat_card() is None  # installed but never enabled: not a channel the user expects
    _put_brokenchat(home, _NEEDS_SDK, version="1.0.1")
    card = _brokenchat_card()
    assert card["enabled"] and _failure(card) == _BROKEN
    assert "an_sdk_that_is_gone" in card["error_message"]
    assert card["missing_module"] == "an_sdk_that_is_gone"  # clients word the sentence from this


@pytest.mark.parametrize("raises", [
    "RuntimeError(f'cannot read {__file__}: token={KEY}')",
    "ModuleNotFoundError(f'{__file__} {KEY}', name=KEY)",
    "ModuleNotFoundError(f\"No module named '{__file__}'\", name=__file__)",
])
def test_a_plugins_exception_text_never_reaches_the_response(raises):
    secret = "sk_live_" + "9f8e7d6c" * 3
    _put_brokenchat(get_hermes_home(), f"KEY = {secret!r}\nraise {raises}\n")
    card = _brokenchat_card()
    assert _failure(card) == _BROKEN
    assert secret not in str(card) and str(get_hermes_home()) not in str(card) and "__init__" not in str(card)
    assert "gateway log" in card["error_message"] and card["missing_module"] is None


def test_one_agents_broken_plugin_is_not_hidden_by_another_agents_working_copy():
    root = get_hermes_home()
    for name, code in (("ana", _WORKS), ("ben", _NEEDS_SDK)):
        home = root / "profiles" / name
        home.mkdir(parents=True)
        _put_brokenchat(home, code)
    assert _failure(_brokenchat_card("ben")) == _BROKEN
    assert _brokenchat_card("ana")["error_code"] is None
    with _agent_home(root / "profiles" / "ana"):  # ana's chats run in this process too, which names the platform for good
        from gateway.config import Platform
        assert Platform("brokenchat").value == "brokenchat"
    assert _failure(_brokenchat_card("ben")) == _BROKEN


def test_an_update_that_breaks_a_working_plugin_is_reported_and_off_stays_off():
    home = get_hermes_home()
    _put_brokenchat(home, _WORKS)
    assert _brokenchat_card()["error_code"] is None
    _put_brokenchat(home, _NEEDS_SDK, version="1.10.0")
    assert _failure(_brokenchat_card()) == _BROKEN
    _put_brokenchat(home, _NEEDS_SDK, version="1.10.0", enabled=False)
    card = _brokenchat_card()
    assert (card["enabled"], card["error_message"], *_failure(card)) == (False, None, "disabled", None)


def _both_agents(put):
    """Run *put* on the launch home and on a named agent's home: ``[(home, profile)]``."""
    root = get_hermes_home()
    named = root / "profiles" / "ana"
    named.mkdir(parents=True)
    for home in (root, named):
        put(home)
    return [(root, None), (named, "ana")]


def _card_and_test_answer(profile):
    import asyncio

    from hermes_cli.web_routers.messaging import test_messaging_platform as press_test
    return _brokenchat_card(profile), asyncio.run(press_test("brokenchat", profile=profile))


def test_the_running_gateways_word_outranks_a_load_failure_in_this_process(monkeypatch):
    """The package was added and only the gateway restarted: it runs the channel, this process still cannot load it."""
    import json
    from types import SimpleNamespace

    from hermes_cli.web_routers import messaging
    running = SimpleNamespace(running=True)
    monkeypatch.setattr(messaging, "resolve_gateway_liveness", lambda **_: running)
    for home, profile in _both_agents(lambda home: _put_brokenchat(home, _NEEDS_SDK)):
        def report(writer_pid=41, **entry):
            stamped = {**entry, "writer_pid": writer_pid, "writer_start_time": 7}
            (home / "gateway_state.json").write_text(json.dumps(
                {"kind": "gateway", "pid": 41, "start_time": 7, "platforms": {"brokenchat": stamped}}), encoding="utf-8")
            return _card_and_test_answer(profile)

        card, answer = report(state="connected")
        assert (card["configured"], card["missing_module"], *_failure(card)) == (True, None, "connected", None)
        assert answer["ok"] is True
        card, answer = report(state="fatal", error_code="bad_token", error_message="Token refused")
        assert (*_failure(card), card["error_message"], answer["message"]) == ("fatal", "bad_token", "Token refused", "Token refused")
        # Entries outlive their gateway: what an earlier one wrote is not the running one's word.
        card, answer = report(writer_pid=40, state="connected")
        assert _failure(card) == _BROKEN and answer["ok"] is False
    running.running = False
    card, answer = report(state="connected")
    assert _failure(card) == _BROKEN and answer["ok"] is False


def test_a_connected_plugin_without_declared_credentials_does_not_ask_for_setup(monkeypatch):
    import json
    from types import SimpleNamespace

    from hermes_cli.web_routers import messaging
    monkeypatch.setattr(messaging, "resolve_gateway_liveness", lambda **_: SimpleNamespace(running=True))
    for home, profile in _both_agents(lambda home: _put_brokenchat(home, _WORKS)):
        (home / "gateway_state.json").write_text(json.dumps(
            {"kind": "gateway", "pid": 41, "platforms": {"brokenchat": {"state": "connected", "writer_pid": 41}}}), encoding="utf-8")
        card, answer = _card_and_test_answer(profile)
        assert (card["configured"], card["state"], answer["ok"]) == (True, "connected", True)


def test_test_names_the_missing_package_before_setup_and_a_stopped_gateway():
    for _home, profile in _both_agents(lambda home: _put_brokenchat(home, _NEEDS_SDK)):
        card, answer = _card_and_test_answer(profile)
        assert _failure(card) == _BROKEN
        assert answer["ok"] is False and "an_sdk_that_is_gone" in answer["message"]


@pytest.mark.parametrize("file, text", [
    ("config.yaml", "gateway:\n  platforms:\n    brokenchat:\n      enabled: false\n"),
    ("config.yaml", "gateway:\n  brokenchat:\n    enabled: false\n"),
    ("config.yaml", "brokenchat:\n  enabled: false\n"),
    ("config.yaml", "platforms:\n  BrokenChat:\n    enabled: 'off'\n"),
    ("gateway.json", '{"platforms": {"brokenchat": {"enabled": false}}}'),
])
def test_a_broken_plugin_switched_off_anywhere_the_gateway_reads_shows_no_error(file, text):
    def put(home):
        _put_brokenchat(home, _NEEDS_SDK)
        lists = "plugins:\n  enabled: [brokenchat]\n"
        (home / "config.yaml").write_text(lists + (text if file == "config.yaml" else ""), encoding="utf-8")
        if file != "config.yaml":
            (home / file).write_text(text, encoding="utf-8")

    for _home, profile in _both_agents(put):
        card = _brokenchat_card(profile)
        assert (card["enabled"], card["error_message"], *_failure(card)) == (False, None, "disabled", None)


@pytest.mark.parametrize("lists, shown", [
    ("enabled: [platforms/qqbot]", True),  # the name it had while it shipped with Hermes
    ("enabled: [qqbot]\n  disabled: [platforms/qqbot]", False),
])
def test_a_failed_plugin_is_judged_by_the_names_the_loader_accepts(lists, shown):
    from hermes_cli.catalog_platform_listing import failed_platform_plugins, refresh_platform_plugins

    plugin = get_hermes_home() / "plugins" / "qqbot"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: qqbot\nkind: platform\nversion: 1.0.0\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(_NEEDS_SDK, encoding="utf-8")
    (get_hermes_home() / "config.yaml").write_text(f"plugins:\n  {lists}\n", encoding="utf-8")
    refresh_platform_plugins()
    assert ("qqbot" in failed_platform_plugins()) is shown


@pytest.mark.parametrize("config, expected", [
    ("platforms:\n  discord:\n    enabled: true\n", _BROKEN),
    ("plugins:\n  enabled: [discord-platform]\nplatforms:\n  discord:\n    enabled: true\n", _BROKEN),
    ("plugins:\n  enabled: [discord-platform]\nplatforms:\n  discord:\n    enabled: false\n", ("disabled", None)),
    ("{}\n", ("disabled", None)),  # never set up: its broken SDK is not this user's problem
])
def test_a_bundled_platform_that_cannot_load_has_one_card(monkeypatch, config, expected):
    import asyncio

    from hermes_cli.plugins import PluginManager
    from hermes_cli.web_routers.messaging import get_messaging_platforms
    load = PluginManager._load_directory_module

    def incompatible_sdk(self, manifest, **kwargs):
        if manifest.name == "discord-platform":
            raise ImportError("cannot import name 'Intents' from 'discord'")
        return load(self, manifest, **kwargs)

    monkeypatch.setattr(PluginManager, "_load_directory_module", incompatible_sdk)
    monkeypatch.delenv("DISCORD_BOT_TOKEN", raising=False)
    (get_hermes_home() / "config.yaml").write_text(config, encoding="utf-8")
    for _read in range(2):  # the first read is what imports it
        cards = asyncio.run(get_messaging_platforms())["platforms"]
        assert [(c["id"], *_failure(c)) for c in cards if "discord" in c["id"]] == [("discord", *expected)]


def test_one_bad_entry_never_takes_the_other_cards_away(monkeypatch):
    import asyncio

    from hermes_cli.web_routers.messaging import get_messaging_platforms
    home = get_hermes_home()
    _put_brokenchat(home, _NEEDS_SDK)
    numeric = home / "plugins" / "chats" / "numeric"
    numeric.mkdir(parents=True)
    (numeric / "plugin.yaml").write_text("name: 123\nkind: platform\nversion: 1.0.0\n", encoding="utf-8")
    (numeric / "__init__.py").write_text(_NEEDS_SDK, encoding="utf-8")
    (home / "config.yaml").write_text("plugins:\n  enabled: [brokenchat, chats/numeric]\nplatforms: [telegram]\n", encoding="utf-8")

    def ids():
        return {card["id"] for card in asyncio.run(get_messaging_platforms())["platforms"]}

    assert {"brokenchat", "discord", "telegram"} <= ids()

    def unreadable():
        raise RuntimeError("dictionary changed size during iteration")

    from hermes_cli.web_server_messaging import _messaging_platform_catalog
    monkeypatch.setattr(catalog_platform_listing, "failed_platform_plugins", unreadable)
    # Discord's own name comes from its registration; without that the card is a bare id.
    assert next(card for card in _messaging_platform_catalog() if card["id"] == "discord")["docs_url"]
