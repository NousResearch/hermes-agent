"""``i18n.languages`` lists bundled English, installed layers and catalog-offered languages;
``i18n.catalog`` returns the pack/overlay layer per surface and nothing bundled; ``i18n.install`` installs
the offering pack and never writes ``display.language`` (``config.set language`` does, validated). All
answer for the requested profile's home."""

from __future__ import annotations

import hermes_yaml as yaml
import pytest

from agent import i18n, i18n_layers


@pytest.fixture
def clean_layers():
    i18n_layers._reset_registry_for_tests()
    i18n.reset_language_cache()
    yield
    i18n_layers._reset_registry_for_tests()
    i18n.reset_language_cache()


def _call(server, method, params):
    return server.handle_request({"jsonrpc": "2.0", "id": 3, "method": method, "params": params})


def test_languages_and_catalog_serve_pack_layers_per_surface(tmp_path, monkeypatch, clean_layers):
    from tui_gateway import server
    from hermes_cli.plugins import PluginContext, PluginManager
    from hermes_cli.plugins_manifest import PluginManifest

    home = tmp_path / "home"
    (home / "locales").mkdir(parents=True)
    (home / "locales" / "de.yaml").write_text(yaml.safe_dump({"approval": {"denied": "Overlay-DE"}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(server, "_hermes_home", home)
    i18n.reset_language_cache()

    ctx = PluginContext(PluginManifest(name="hermes-lang-pl", source="user", path=str(home)), PluginManager())
    ctx.register_locale("pl", {"approval": {"denied": "Odrzucono"}}, endonym="Polski")
    ctx.register_locale("pl", {"status": {"ready": "Gotowy"}}, surface="tui")
    ctx.register_locale("pl", {"settings": {"title": "Ustawienia"}}, surface="desktop", rtl=False)

    languages = _call(server, "i18n.languages", {})["result"]["languages"]
    ids = [row["id"] for row in languages]
    assert ids == ["en", *sorted(ids[1:])]
    assert {"id": "pl", "endonym": "Polski", "rtl": False, "source": "plugin:hermes-lang-pl",
            "surfaces": ["core", "tui", "desktop"]} in languages
    # Offered by the official catalog pack, not installed: listed with the pack's declared surfaces.
    assert {"id": "ar", "endonym": "العربية", "rtl": True, "source": "catalog",
            "surfaces": ["core", "tui", "desktop"]} in languages

    core = _call(server, "i18n.catalog", {"lang": "pl"})["result"]
    assert core == {"lang": "pl", "surface": "core", "messages": {"approval.denied": "Odrzucono"}}
    tui = _call(server, "i18n.catalog", {"lang": "PL", "surface": "tui"})["result"]
    assert tui == {"lang": "pl", "surface": "tui", "messages": {"status.ready": "Gotowy"}}
    desktop = _call(server, "i18n.catalog", {"lang": "pl", "surface": "desktop"})["result"]
    assert desktop["messages"] == {"settings.title": "Ustawienia"}
    # The overlay layer is served too (it is the only German there is: nothing non-English is bundled).
    de = _call(server, "i18n.catalog", {"lang": "de"})["result"]
    assert de["messages"] == {"approval.denied": "Overlay-DE"}
    # Unknown ids resolve to en with an empty layer; a bad surface is a client error.
    assert _call(server, "i18n.catalog", {"lang": "xx-nope"})["result"] == {"lang": "en", "surface": "core", "messages": {}}
    assert _call(server, "i18n.catalog", {"lang": "pl", "surface": "web"})["error"]["code"] in (4000, 4002)


def test_catalog_answers_for_the_requested_profile_home(tmp_path, monkeypatch, clean_layers):
    """Two on-disk homes; only the named profile overlays de. The method must read that home's overlay
    and leave the launch home's (empty) view intact."""
    from tui_gateway import server

    launch, named = tmp_path / "launch", tmp_path / "profiles" / "named"
    (launch / "locales").mkdir(parents=True)
    (named / "locales").mkdir(parents=True)
    (named / "locales" / "de.yaml").write_text(yaml.safe_dump({"approval": {"denied": "Nur named"}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setattr(server, "_hermes_home", launch)
    monkeypatch.setattr(server, "_profile_home", lambda name: str(named) if name == "named" else None)
    i18n.reset_language_cache()

    assert _call(server, "i18n.catalog", {"lang": "de", "profile": "named"})["result"]["messages"] == {"approval.denied": "Nur named"}
    assert _call(server, "i18n.catalog", {"lang": "de"})["result"]["messages"] == {}


def test_cold_gateway_serves_an_installed_pack_before_any_agent_exists(tmp_path, monkeypatch, clean_layers):
    """The Desktop asks for ``i18n.languages`` / ``i18n.catalog`` right after connecting, before anything
    in the gateway has discovered plugins. An installed, enabled pack must already be in both answers."""
    from tui_gateway import server
    from hermes_cli import plugins as plugins_mod

    home = tmp_path / "home"
    plugin = home / "plugins" / "hermes-lang-ko"
    (plugin / "locales").mkdir(parents=True)
    empty_bundled = tmp_path / "bundled"
    empty_bundled.mkdir()
    (plugin / "plugin.yaml").write_text(yaml.safe_dump({
        "name": "hermes-lang-ko", "version": "1.0.0", "description": "Korean pack",
        "provides_locales": [{"id": "ko", "endonym": "한국어"}]}, allow_unicode=True), encoding="utf-8")
    (plugin / "locales" / "ko.yaml").write_text("{}\n", encoding="utf-8")
    (plugin / "locales" / "ko.desktop.yaml").write_text(
        yaml.safe_dump({"settings": {"appearance": {"modelPricingTitle": "모델 가격"}}}, allow_unicode=True),
        encoding="utf-8")
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": ["hermes-lang-ko"]}}), encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(server, "_hermes_home", home)
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: empty_bundled)
    i18n.reset_language_cache()
    manager = plugins_mod.get_plugin_manager()
    assert "ko" not in i18n_layers.pack_languages()  # nothing has loaded plugins in this home yet
    try:
        ko = next(row for row in _call(server, "i18n.languages", {})["result"]["languages"] if row["id"] == "ko")
        assert ko["source"] == "plugin:hermes-lang-ko" and "desktop" in ko["surfaces"]
        desktop = _call(server, "i18n.catalog", {"lang": "ko", "surface": "desktop"})["result"]
        assert desktop["messages"] == {"settings.appearance.modelPricingTitle": "모델 가격"}
    finally:
        manager.unload()


def test_failed_plugin_discovery_still_answers_with_offered_languages(tmp_path, monkeypatch, clean_layers):
    from tui_gateway import server
    from hermes_cli import plugins as plugins_mod

    def boom(force=False):
        raise RuntimeError("plugin loader broke")

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(server, "_hermes_home", tmp_path)
    monkeypatch.setattr(plugins_mod, "discover_plugins", boom)
    i18n.reset_language_cache()

    languages = _call(server, "i18n.languages", {})["result"]["languages"]
    assert {"id": "ko", "endonym": "한국어", "rtl": False, "source": "catalog",
            "surfaces": ["core", "tui", "desktop"]} in languages
    assert _call(server, "i18n.catalog", {"lang": "ko", "surface": "desktop"})["result"]["messages"] == {}


@pytest.mark.parametrize("method", ["i18n.languages", "i18n.catalog"])
def test_slow_plugin_discovery_does_not_hold_up_other_requests(method, tmp_path, monkeypatch, clean_layers):
    """Cold discovery loads every enabled plugin, so it runs on the RPC pool: the reader keeps serving."""
    import queue
    import threading

    from hermes_cli import plugins as plugins_mod
    from tui_gateway import server

    class Transport:
        def __init__(self):
            self.frames = queue.Queue()

        def write(self, frame):
            self.frames.put(frame)
            return True

    entered, release = threading.Event(), threading.Event()

    def slow_discovery(force=False):
        entered.set()
        assert release.wait(10)

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(server, "_hermes_home", tmp_path)
    monkeypatch.setattr(plugins_mod, "discover_plugins", slow_discovery)
    transport = Transport()
    try:
        params = {"lang": "ko", "surface": "desktop"} if method == "i18n.catalog" else {}
        assert server.dispatch({"jsonrpc": "2.0", "id": "slow", "method": method, "params": params}, transport) is None
        assert entered.wait(10)
        pong = server.dispatch({"jsonrpc": "2.0", "id": "ping", "method": "ping", "params": {}}, transport)
        assert pong["id"] == "ping" and "result" in pong
    finally:
        release.set()
    reply = transport.frames.get(timeout=10)
    assert reply["id"] == "slow" and "result" in reply


@pytest.fixture
def config_home(tmp_path, monkeypatch, clean_layers):
    """One temp profile home for both the i18n layers (``HERMES_HOME``) and ``config.set``'s writes."""
    from hermes_cli import plugins as plugins_mod
    from tui_gateway import server

    empty_bundled = tmp_path / "bundled-plugins"
    empty_bundled.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(server, "_hermes_home", tmp_path)
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: empty_bundled)
    server._cfg_cache = server._cfg_sig = server._cfg_path = None
    yield tmp_path
    server._cfg_cache = server._cfg_sig = server._cfg_path = None


def _saved_language(home):
    path = home / "config.yaml"
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("display", {}).get("language") \
        if path.exists() else None


def test_install_resolves_the_offered_id_and_leaves_the_saved_language_alone(config_home, monkeypatch):
    """The TUI's ``/language german`` path: install answers the canonical id; only the follow-up
    ``config.set`` persists it. The installer itself (catalog pin, clone) is the boundary stood in for."""
    from hermes_cli import language_packs
    from tui_gateway import server

    installed = []
    monkeypatch.setattr(language_packs, "ensure_language_pack", installed.append)

    assert _call(server, "i18n.install", {"lang": "German"})["result"] == {"lang": "de"}
    assert _call(server, "i18n.install", {"lang": "en"})["result"] == {"lang": "en"}
    assert installed == ["de"]  # English never downloads
    assert _saved_language(config_home) is None

    assert _call(server, "i18n.install", {"lang": "xx-nope"})["error"]["code"] == 4002
    assert _call(server, "i18n.install", {})["error"]["code"] == 4002
    assert installed == ["de"]


def test_failed_install_is_an_error_and_saves_nothing(config_home, monkeypatch):
    from hermes_cli import language_packs
    from tui_gateway import server

    def refuse(lang):
        raise language_packs.LanguagePackError("clone refused")

    monkeypatch.setattr(language_packs, "ensure_language_pack", refuse)
    reply = _call(server, "i18n.install", {"lang": "de"})
    assert "clone refused" in reply["error"]["message"]
    assert _saved_language(config_home) is None


def test_config_set_language_saves_the_canonical_id_and_refuses_unknown_ones(config_home):
    """``/language`` persists through ``config.set language``: validated like ``hermes config set``,
    canonicalized, ``auto`` clears to auto-detect, an unknown id writes nothing."""
    from tui_gateway import server

    def config_set(value):
        return server._methods["config.set"](1, {"key": "language", "value": value})

    assert config_set("xx-nope")["error"]["code"] == 4002
    assert _saved_language(config_home) is None

    assert config_set("pt_BR")["result"] == {"key": "language", "value": "pt-br"}
    assert _saved_language(config_home) == "pt-br"
    assert config_set("auto")["result"] == {"key": "language", "value": ""}
    assert _saved_language(config_home) == ""


def test_snapshot_language_installs_nothing_and_serves_every_surface(config_home, monkeypatch):
    """Desktop/TUI on a native build: the staged official snapshot is listed as bundled, its catalogs are
    served, and the explicit install (and the saved-language restore) never reaches the installer."""
    from hermes_cli import language_packs
    from tui_gateway import server

    locales = config_home / "bundled-locales"
    snap = locales / i18n.SNAPSHOT_DIRNAME
    (snap / "locales").mkdir(parents=True)
    (locales / "en.yaml").write_text("hello: Hello\n", encoding="utf-8")
    (snap / "plugin.yaml").write_text("name: hermes-language-packs\nprovides_locales: [ja]\n", encoding="utf-8")
    (snap / "locales" / "ja.yaml").write_text("hello: こんにちは\n", encoding="utf-8")
    (snap / "locales" / "ja.desktop.yaml").write_text("settings:\n  title: 設定\n", encoding="utf-8")
    monkeypatch.setattr(i18n, "_locales_dir", lambda: locales)
    (config_home / "config.yaml").write_text("display:\n  language: ja\n", encoding="utf-8")
    i18n.reset_language_cache()

    def no_download(*_a, **_k):
        raise AssertionError("the snapshot language reached the installer")

    monkeypatch.setattr(language_packs, "_install_pinned", no_download)
    monkeypatch.setattr(language_packs, "_upgrade_attempted", set())

    rows = {row["id"]: row for row in _call(server, "i18n.languages", {})["result"]["languages"]}
    assert rows["ja"]["source"] == "bundled" and rows["ja"]["surfaces"] == ["core", "desktop"]
    desktop = _call(server, "i18n.catalog", {"lang": "japanese", "surface": "desktop"})["result"]
    assert desktop == {"lang": "ja", "surface": "desktop", "messages": {"settings.title": "設定"}}
    assert _call(server, "i18n.install", {"lang": "ja"})["result"] == {"lang": "ja"}
    assert _call(server, "i18n.restore", {})["result"] == {"installed": False}


@pytest.mark.parametrize(("staged", "listed"), [
    ("hermes-language-packs", ["hermes-language-packs"]),  # the reviewed official entry
    ("community-language-pack", []),  # a snapshot naming any other entry hides nothing
    (None, []),  # source checkout: no snapshot
])
def test_plugin_list_names_only_the_staged_official_pack_as_preinstalled(config_home, monkeypatch, staged, listed):
    """Desktop's marketplace leaves out what this install already ships: ``plugins.manage list`` names the
    staged snapshot's catalog entry only when it is the official entry offering its languages."""
    from tui_gateway import server

    locales = config_home / "bundled-locales"
    (locales / i18n.SNAPSHOT_DIRNAME / "locales").mkdir(parents=True)
    (locales / "en.yaml").write_text("hello: Hello\n", encoding="utf-8")
    if staged:
        snap = locales / i18n.SNAPSHOT_DIRNAME
        (snap / "plugin.yaml").write_text(f"name: {staged}\nprovides_locales: [ja]\n", encoding="utf-8")
        (snap / "locales" / "ja.yaml").write_text("hello: こんにちは\n", encoding="utf-8")
    monkeypatch.setattr(i18n, "_locales_dir", lambda: locales)
    i18n.reset_language_cache()

    reply = _call(server, "plugins.manage", {"action": "list"})["result"]
    assert reply["preinstalled_catalog_names"] == listed
    assert all(row.get("catalog_name") != "hermes-language-packs" for row in reply["plugins"])  # not installed
