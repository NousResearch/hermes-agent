"""``i18n.languages`` lists bundled + pack languages; ``i18n.catalog`` returns the pack/overlay layer per
surface and nothing bundled; both answer for the requested profile's home."""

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
    assert {"id": "ar", "endonym": "العربية", "rtl": True, "source": "bundled", "surfaces": ["core", "tui"]} in languages

    core = _call(server, "i18n.catalog", {"lang": "pl"})["result"]
    assert core == {"lang": "pl", "surface": "core", "messages": {"approval.denied": "Odrzucono"}}
    tui = _call(server, "i18n.catalog", {"lang": "PL", "surface": "tui"})["result"]
    assert tui == {"lang": "pl", "surface": "tui", "messages": {"status.ready": "Gotowy"}}
    desktop = _call(server, "i18n.catalog", {"lang": "pl", "surface": "desktop"})["result"]
    assert desktop["messages"] == {"settings.title": "Ustawienia"}
    # The overlay layer is served too; bundled German stays out of the wire payload.
    de = _call(server, "i18n.catalog", {"lang": "de"})["result"]
    assert de["messages"] == {"approval.denied": "Overlay-DE"}
    # Unknown ids resolve to en with an empty layer; a bad surface is a client error.
    assert _call(server, "i18n.catalog", {"lang": "xx-nope"})["result"] == {"lang": "en", "surface": "core", "messages": {}}
    assert _call(server, "i18n.catalog", {"lang": "pl", "surface": "web"})["error"]["code"] in (4000, 4002)


def test_languages_picks_up_overlay_changes_without_restarting(tmp_path, monkeypatch, clean_layers):
    from tui_gateway import server

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(server, "_hermes_home", tmp_path)

    def surfaces():
        rows = _call(server, "i18n.languages", {})["result"]["languages"]
        return {row["id"]: row["surfaces"] for row in rows}

    initial = surfaces()
    assert "desktop" not in initial["pt"] and "eo" not in initial
    locales = tmp_path / "locales"
    locales.mkdir(exist_ok=True)
    pt = locales / "pt.desktop.yaml"
    eo = locales / "eo.desktop.yaml"
    pt.write_text("title: Preferências\n", encoding="utf-8")
    eo.write_text("title: Agordoj\n", encoding="utf-8")
    added = surfaces()
    assert "desktop" in added["pt"] and added["eo"] == ["desktop"]

    pt.write_text("# no messages\n", encoding="utf-8")
    eo.unlink()
    assert surfaces() == initial


def test_catalog_refreshes_overlays_before_language_list(tmp_path, monkeypatch, clean_layers):
    """Desktop requests the catalog and the language list in parallel. Either may arrive first."""
    from tui_gateway import server

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(server, "_hermes_home", tmp_path)

    def catalog():
        return _call(server, "i18n.catalog", {"lang": "eo", "surface": "desktop"})["result"]

    assert catalog()["lang"] == "en"
    overlay = tmp_path / "locales" / "eo.desktop.yaml"
    overlay.parent.mkdir(exist_ok=True)
    overlay.write_text("title: Unu\n", encoding="utf-8")
    assert catalog() == {"lang": "eo", "surface": "desktop", "messages": {"title": "Unu"}}
    overlay.write_text("title: Du\n", encoding="utf-8")
    assert catalog()["messages"] == {"title": "Du"}
    overlay.unlink()
    assert catalog()["lang"] == "en"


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


def test_failed_plugin_discovery_still_answers_with_bundled_languages(tmp_path, monkeypatch, clean_layers):
    from tui_gateway import server
    from hermes_cli import plugins as plugins_mod

    def boom(force=False):
        raise RuntimeError("plugin loader broke")

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(server, "_hermes_home", tmp_path)
    monkeypatch.setattr(plugins_mod, "discover_plugins", boom)
    i18n.reset_language_cache()

    languages = _call(server, "i18n.languages", {})["result"]["languages"]
    assert {"id": "ko", "endonym": "한국어", "rtl": False, "source": "bundled", "surfaces": ["core", "tui"]} in languages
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
