"""Layered i18n: user overlay > plugin pack > bundled English, partial layers fall through to English,
overlay/pack languages become installed, packs stay in the profile that loaded them, and unload drops
the layer. Real temp homes, a real plugin directory with a
manifest loaded through the real discovery path — no loader mocks."""

from __future__ import annotations

import hermes_yaml as yaml
import pytest

from agent import i18n, i18n_layers
from hermes_cli.plugins import PluginManager

# A bundled English key every test can lean on.
_KEY = "approval.denied"


def _en(key: str = _KEY) -> str:
    return i18n.t(key, lang="en")


@pytest.fixture
def clean_layers():
    i18n_layers._reset_registry_for_tests()
    i18n.reset_language_cache()
    yield
    i18n_layers._reset_registry_for_tests()
    i18n.reset_language_cache()


@pytest.fixture
def home(tmp_path, monkeypatch, clean_layers):
    """A temp HERMES_HOME with no plugins and an empty bundled plugin dir."""
    from hermes_cli import plugins as plugins_mod

    home = tmp_path / "home"
    (home / "locales").mkdir(parents=True)
    empty_bundled = tmp_path / "bundled"
    empty_bundled.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_LANGUAGE", raising=False)
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: empty_bundled)
    i18n.reset_language_cache()
    return home


def _write_pack_plugin(home, name="hermes-lang-pl", *, lang="pl", core=None, tui=None, desktop=None,
                       manifest_extra=None, with_init=False):
    plugin = home / "plugins" / name
    (plugin / "locales").mkdir(parents=True)
    manifest = {"name": name, "version": "1.0.0", "description": f"{lang} language pack",
                "provides_locales": [lang], **(manifest_extra or {})}
    (plugin / "plugin.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    for surface, data in (("", core), (".tui", tui), (".desktop", desktop)):
        if data is not None:
            (plugin / "locales" / f"{lang}{surface}.yaml").write_text(yaml.safe_dump(data, allow_unicode=True),
                                                                      encoding="utf-8")
    if with_init:
        (plugin / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": [name]}}), encoding="utf-8")
    return plugin


def _load(home) -> PluginManager:
    manager = PluginManager()
    manager.discover_and_load()
    return manager


# ── overlay ───────────────────────────────────────────────────────────────────────────────────


def test_user_overlay_of_an_offered_language_is_partial_over_english(home):
    """``de`` is offered by the catalog but not installed: English until an overlay supplies strings, then
    the overlay for its keys and English for the rest (no bundled German exists to fall back to)."""
    assert i18n.t(_KEY, lang="de") == _en()
    (home / "locales" / "de.yaml").write_text(yaml.safe_dump({"approval": {"denied": "Überschrieben"}}),
                                              encoding="utf-8")
    i18n.reset_language_cache()
    assert "de" in i18n.installed_languages()
    assert i18n.t(_KEY, lang="de") == "Überschrieben"
    other = next(k for k in i18n._load_bundled("en") if k != _KEY)
    assert i18n.t(other, lang="de") == _en(other)


def test_overlay_only_language_is_supported_and_falls_back_to_english(home):
    (home / "locales" / "eo.yaml").write_text(yaml.safe_dump({"approval": {"denied": "Esperanto titolo"}}),
                                              encoding="utf-8")
    i18n.reset_language_cache()
    assert "eo" in i18n.supported_languages()
    assert i18n.t(_KEY, lang="eo") == "Esperanto titolo"
    other = next(k for k in i18n._load_bundled("en") if k != _KEY)
    assert i18n.t(other, lang="eo") == _en(other)
    assert i18n.supported_languages()[0] == "en"


def test_overlay_is_profile_scoped_across_two_homes(tmp_path, monkeypatch, clean_layers):
    """Home A overlays de; home B does not. A → B → A must never serve A's overlay to B or B's miss to A."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    home_a, home_b = tmp_path / "a", tmp_path / "b"
    (home_a / "locales").mkdir(parents=True)
    home_b.mkdir()
    (home_a / "locales" / "de.yaml").write_text(yaml.safe_dump({"approval": {"denied": "Nur A"}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    i18n.reset_language_cache()

    assert i18n.t(_KEY, lang="de") == "Nur A"
    token = set_hermes_home_override(home_b)
    try:
        assert i18n.t(_KEY, lang="de") == _en()
        assert "de" not in i18n.installed_languages()
        assert "eo" not in i18n.supported_languages()
    finally:
        reset_hermes_home_override(token)
    assert i18n.t(_KEY, lang="de") == "Nur A"


# ── plugin packs through the real loader ──────────────────────────────────────────────────────


def test_picker_defers_official_catalog_parsing_and_keeps_one_version(home, monkeypatch):
    name = "sample-pack"
    plugin = _write_pack_plugin(home, name, lang="eo", desktop={"settings.title": "Agordoj"})
    offer = i18n.OfferedPack(name, "official", ("desktop",))
    monkeypatch.setattr(i18n, "offered_language_packs", lambda: {"eo": offer})
    parsed = []
    load = yaml.safe_load

    def record_load(data, *args, **kwargs):
        result = load(data, *args, **kwargs)
        if result == {"settings.title": "Agordoj"}:
            parsed.append(result)
        return result

    monkeypatch.setattr(yaml, "safe_load", record_load)
    manager = _load(home)
    assert any(row["id"] == "eo" and row["surfaces"] == ["desktop"] for row in i18n.language_options())
    assert not parsed
    (plugin / "locales" / "eo.desktop.yaml").unlink()
    assert i18n.surface_catalog("eo", "desktop")["settings.title"] == "Agordoj"
    assert len(parsed) == 1
    manager.unload()
    assert not i18n.surface_catalog("eo", "desktop")


def test_manifest_only_pack_registers_language_and_display_language_resolves(home):
    _write_pack_plugin(home, core={"approval": {"denied": "Zatwierdzenie"}},
                       tui={"status": {"ready": "Gotowy"}}, desktop={"settings": {"title": "Ustawienia"}})
    assert "pl" not in i18n.installed_languages()  # offered by the catalog, but nothing local supplies it

    manager = _load(home)
    loaded = manager._plugins["hermes-lang-pl"]
    assert loaded.enabled, loaded.error

    assert "pl" in i18n.supported_languages()
    assert i18n.t(_KEY, lang="pl") == "Zatwierdzenie"
    # Partial pack: a missing key falls through to English (there is no bundled pl).
    other = next(k for k in i18n._load_bundled("en") if k != _KEY)
    assert i18n.t(other, lang="pl") == _en(other)
    # Surfaces are kept apart and served separately.
    assert i18n.surface_catalog("pl", "tui") == {"status.ready": "Gotowy"}
    assert i18n.surface_catalog("pl", "desktop") == {"settings.title": "Ustawienia"}
    assert i18n.surface_catalog("pl", "core") == {"approval.denied": "Zatwierdzenie"}
    # Registration never touches display.language; setting it makes the pack the active language.
    assert i18n.get_language() == "en"
    (home / "config.yaml").write_text(
        yaml.safe_dump({"plugins": {"enabled": ["hermes-lang-pl"]}, "display": {"language": "pl"}}), encoding="utf-8")
    i18n.reset_language_cache()
    assert i18n.get_language() == "pl"
    assert i18n.t(_KEY) == "Zatwierdzenie"
    option = next(o for o in i18n.language_options() if o["id"] == "pl")
    assert option == {"id": "pl", "endonym": "Polski", "rtl": False, "source": "plugin:hermes-lang-pl",
                      "surfaces": ["core", "tui", "desktop"]}


def test_pack_with_register_function_and_metadata(home):
    _write_pack_plugin(home, core={"approval": {"denied": "Zatwierdzenie"}}, with_init=True,
                       manifest_extra={"provides_locales": [{"id": "pl", "endonym": "Polski", "rtl": False}]})
    manager = _load(home)
    assert manager._plugins["hermes-lang-pl"].enabled
    option = next(o for o in i18n.language_options() if o["id"] == "pl")
    assert option["endonym"] == "Polski" and option["source"] == "plugin:hermes-lang-pl"


def test_partial_overlay_corrects_the_pack_instead_of_hiding_it(home):
    """A user overlay is a few corrected strings: it wins for its keys, the pack serves the rest, and
    unloading the pack leaves only the overlay."""
    other = next(k for k in i18n._load_bundled("en") if k != _KEY)
    (home / "locales" / "de.yaml").write_text(yaml.safe_dump({"approval": {"denied": "Overlay"}}), encoding="utf-8")
    (home / "locales" / "de.tui.yaml").write_text(yaml.safe_dump({"status": {"ready": "Overlay-TUI"}}),
                                                  encoding="utf-8")
    _write_pack_plugin(home, "hermes-lang-de", lang="de", core={"approval": {"denied": "Pack"}, other: "Pack-other"},
                       tui={"status": {"ready": "Pack-TUI", "busy": "Pack-busy"}})
    i18n.reset_language_cache()
    assert i18n.t(_KEY, lang="de") == "Overlay"

    manager = _load(home)
    assert manager._plugins["hermes-lang-de"].enabled
    assert i18n.t(_KEY, lang="de") == "Overlay"
    assert i18n.t(other, lang="de") == "Pack-other"
    assert i18n.surface_catalog("de", "tui") == {"status.ready": "Overlay-TUI", "status.busy": "Pack-busy"}

    manager.unload()
    assert i18n.t(_KEY, lang="de") == "Overlay"
    assert i18n.t(other, lang="de") == _en(other)
    assert i18n_layers.registered_packs() == ()


def test_a_pack_one_profile_loaded_is_invisible_to_another(tmp_path, monkeypatch, clean_layers):
    """One process serving profiles A and B (multiplexed gateway): A's loaded pack renders only for A."""
    from hermes_cli import plugins as plugins_mod
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    empty_bundled = tmp_path / "bundled"
    empty_bundled.mkdir()
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: empty_bundled)
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    home_a, home_b = tmp_path / "a", tmp_path / "b"
    for home in (home_a, home_b):
        (home / "locales").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home_a))
    _write_pack_plugin(home_a, "hermes-lang-de", lang="de", core={"approval": {"denied": "Nur A"}},
                       tui={"status": {"ready": "A-TUI"}})
    _load(home_a)
    assert i18n.t(_KEY, lang="de") == "Nur A"

    token = set_hermes_home_override(home_b)
    try:
        assert i18n.t(_KEY, lang="de") == _en()
        assert "de" not in i18n.installed_languages()
        assert i18n.installed_language_id("de") is None and i18n.complete_language_id("de") is None
        assert i18n.surface_catalog("de", "tui") == {}
        assert i18n_layers.registered_packs() == () and i18n_layers.pack_info("de") is None
        assert not any(row["source"] == "plugin:hermes-lang-de" for row in i18n.language_options())
    finally:
        reset_hermes_home_override(token)
    assert i18n.t(_KEY, lang="de") == "Nur A"
    assert i18n_layers.pack_info("de")["source"] == "plugin:hermes-lang-de"


def test_only_whole_catalogs_count_as_rendering_a_language(home):
    """A partial user overlay makes a language selectable, never complete; a loaded pack does."""
    (home / "locales" / "de.yaml").write_text(yaml.safe_dump({"approval": {"denied": "Overlay"}}), encoding="utf-8")
    i18n.reset_language_cache()
    assert i18n.installed_language_id("de") == "de"
    assert i18n.complete_language_id("de") is None
    i18n_layers.register_pack("de", "core", {"approval.denied": "Pack"}, source="plugin:hermes-language-packs")
    assert i18n.complete_language_id("de-AT") == "de"


def test_pack_only_language_disappears_on_unload(home):
    _write_pack_plugin(home, core={"approval": {"denied": "Zatwierdzenie"}})
    manager = _load(home)
    assert "pl" in i18n.installed_languages()
    manager.unload()
    assert "pl" not in i18n.installed_languages()
    assert i18n.t(_KEY, lang="pl") == _en()  # unknown id → English, never the bare key


def test_later_pack_wins_over_earlier_pack(home):
    _write_pack_plugin(home, "aaa-lang-pl", core={"approval": {"denied": "First"}, "approval.cancelled": "Only first"})
    _write_pack_plugin(home, "zzz-lang-pl", core={"approval": {"denied": "Second"}})
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": ["aaa-lang-pl", "zzz-lang-pl"]}}),
                                      encoding="utf-8")
    _load(home)
    assert i18n.t(_KEY, lang="pl") == "Second"
    assert i18n.t("approval.cancelled", lang="pl") == "Only first"


def test_register_locale_accepts_dicts_and_rejects_bad_ids(home):
    from hermes_cli.plugins import PluginContext
    from hermes_cli.plugins_manifest import PluginManifest

    manager = PluginManager()
    ctx = PluginContext(PluginManifest(name="inline-pack", source="user", path=str(home)), manager)
    handle = ctx.register_locale("PT_BR", {"approval": {"denied": "Título"}}, endonym="Português (Brasil)")
    assert handle.key == "pt-br.core"
    assert i18n.t(_KEY, lang="pt-BR") == "Título"  # the supplied id beats the pt-br → pt alias
    with pytest.raises(ValueError):
        ctx.register_locale("not a lang", {"a": "b"})
    with pytest.raises(ValueError):
        ctx.register_locale("pl", {"a": "b"}, surface="web")
    with pytest.raises(FileNotFoundError):
        ctx.register_locale("pl", home / "missing.yaml")
