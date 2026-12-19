"""A community picker selection imports pinned translations, not a plugin."""

import json

import pytest

from agent.i18n_layers import clear_cache, community_cache_dir, overlay_layer
from hermes_cli import community_locales, plugin_validate_locales
from hermes_cli.plugin_catalog import PluginCatalogEntry


@pytest.fixture
def entry():
    return PluginCatalogEntry(
        name="hermes-lang-ca", repo="https://github.com/example/ca", sha="a" * 40,
        description="Catalan", maintainer="example", provides_locales=["ca"],
        locale_surfaces=["core", "tui", "desktop"],
    )


@pytest.fixture(autouse=True)
def english(tmp_path, monkeypatch):
    """This Hermes's English: core strings, plus the TS packages' key and placeholder exports."""
    from agent import i18n
    monkeypatch.setattr(i18n, "_load_bundled", lambda lang: {"hello": "Hello", "bye": "Bye",
                                                              "ask": "Run {cmd}?", "ok": "Hi {user}"})
    locales = tmp_path / "bundled-locales"
    locales.mkdir()
    exports = {
        "tui": (["files", "ready", "welcome"], ["files"], {"welcome": ["name"]}),
        "desktop": (["common.save", "common.count"], ["common.count"], {}),
    }
    for surface, (keys, positional, named) in exports.items():
        (locales / f"_keys.{surface}.json").write_text(json.dumps({"surface": surface, "keys": keys}))
        (locales / f"_placeholders.{surface}.json").write_text(
            json.dumps({"surface": surface, "positional": positional, "named": named}))
    monkeypatch.setattr(plugin_validate_locales, "_bundled_locales_dir", lambda: locales)


def _serve(monkeypatch, entry, **surfaces):
    """Answer the pinned raw URLs of *entry*'s files; returns the files not fetched yet."""
    root = f"https://raw.githubusercontent.com/example/ca/{entry.sha}/locales"
    names = {"core": "ca.yaml", "tui": "ca.tui.yaml", "desktop": "ca.desktop.yaml"}
    files = {f"{root}/{names[surface]}": body for surface, body in surfaces.items()}
    monkeypatch.setattr(community_locales, "_fetch", lambda url, label: files.pop(url))
    return files


def test_pinned_data_is_profile_local_and_below_user_edits(entry, tmp_path, monkeypatch):
    home = tmp_path / "first"
    (home / "locales").mkdir(parents=True)
    (home / "locales/ca.yaml").write_text("hello: Personal\n", encoding="utf-8")
    files = _serve(monkeypatch, entry, core=b"hello: Hola\nbye: Adeu", tui=b"ready: Llest",
                   desktop=b"common.save: Desa")
    community_locales.install_locale_data(entry, "ca", home=home)
    assert not files
    assert overlay_layer(home, "ca") == {"hello": "Personal", "bye": "Adeu"}
    assert overlay_layer(home, "ca", "desktop") == {"common.save": "Desa"}
    assert not overlay_layer(tmp_path / "second", "ca", "desktop")
    assert not (home / "plugins").exists()


def test_community_formatting_cannot_change_prompt_fields(entry, tmp_path, monkeypatch):
    _serve(monkeypatch, entry, core=b'ask: Run?\nok: "Hola {user}"\nbad: "{user.name}"', tui=b"ready: Llest",
           desktop=b"common.save: Desa")
    community_locales.install_locale_data(entry, "ca", home=tmp_path)
    assert overlay_layer(tmp_path, "ca") == {"ok": "Hola {user}"}


def test_client_surfaces_keep_only_placeholders_english_fills(entry, tmp_path, monkeypatch):
    tui = (b'files: "{0} fitxers"\nready: "Llest {0}"\nwelcome: "Hola {name}"\n'
           b'renamed: "{0} antic"\nretired: Antic\n')
    desktop = (b'common.count: "{count} elements"\ncommon.save: Desa\n'
               b'redesign.catalog.common.save: "Desa-ho"\nredesign.catalog.common.count: "{0} elements"\n')
    _serve(monkeypatch, entry, core=b"hello: Hola", tui=tui, desktop=desktop)
    community_locales.install_locale_data(entry, "ca", home=tmp_path)
    # A string key shows "{0}" verbatim and a function key never fills "{count}": English shows instead.
    # Neither the unknown plain key nor the unknown template enters the cache.
    assert overlay_layer(tmp_path, "ca", "tui") == {"files": "{0} fitxers", "welcome": "Hola {name}"}
    assert overlay_layer(tmp_path, "ca", "desktop") == {
        "common.save": "Desa", "redesign.catalog.common.save": "Desa-ho",
        "redesign.catalog.common.count": "{0} elements"}


def test_surface_sharing_no_english_key_is_refused_and_previous_data_kept(entry, tmp_path, monkeypatch):
    _serve(monkeypatch, entry, core=b"hello: Hola", tui=b"ready: Llest", desktop=b"common.save: Desa")
    community_locales.install_locale_data(entry, "ca", home=tmp_path)
    _serve(monkeypatch, entry, core=b"hello: Canviat", tui=b"ready: Canviat", desktop=b"save: Desa")
    with pytest.raises(community_locales.CommunityLocaleError, match="ca.desktop.yaml: no key matches"):
        community_locales.install_locale_data(entry, "ca", home=tmp_path)
    clear_cache()
    assert overlay_layer(tmp_path, "ca") == {"hello": "Hola"}
    assert overlay_layer(tmp_path, "ca", "desktop") == {"common.save": "Desa"}


@pytest.mark.parametrize("version", [2, 3])  # 2: unfiltered client surfaces; 3: Desktop case lines dropped
def test_data_cached_before_client_filtering_is_fetched_again(entry, tmp_path, monkeypatch, version):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    unfiltered = {"version": version, "lang": "ca", "source": {"name": entry.name, "sha": entry.sha},
                  "surfaces": {"core": {"hello": "Hola"}, "tui": {"ready": "Llest {0}"}, "desktop": {}}}
    cache = community_cache_dir(tmp_path)
    cache.mkdir(parents=True)
    (cache / "ca.json").write_text(json.dumps(unfiltered), encoding="utf-8")
    assert not community_locales.locale_data_current(entry, "ca")
    _serve(monkeypatch, entry, core=b"hello: Hola", tui=b'ready: "Llest {0}"', desktop=b"common.save: Desa")
    community_locales.install_locale_data(entry, "ca")
    assert community_locales.locale_data_current(entry, "ca")
    clear_cache()
    assert overlay_layer(tmp_path, "ca", "tui") == {}


def test_invalid_last_surface_preserves_previous_language(entry, tmp_path, monkeypatch):
    payloads = iter([b"hello: Hola", b"ready: Llest", b"common.save: Desa",
                     b"hello: Changed", b"ready: Canviat", b"common.save: [invalid]"])
    monkeypatch.setattr(community_locales, "_fetch", lambda url, label: next(payloads))
    community_locales.install_locale_data(entry, "ca", home=tmp_path)
    with pytest.raises(community_locales.CommunityLocaleError):
        community_locales.install_locale_data(entry, "ca", home=tmp_path)
    clear_cache()
    assert overlay_layer(tmp_path, "ca") == {"hello": "Hola"}
    assert overlay_layer(tmp_path, "ca", "desktop") == {"common.save": "Desa"}


def test_desktop_case_lines_are_kept_only_for_well_formed_cases_of_functions(entry, tmp_path, monkeypatch):
    desktop = "\n".join([
        'common.count#0:one: "{0} element"',
        'common.count#*: "{0} elements"',
        'common.count#0=0&1:none: Cap element',
        'common.count#0=-1: "{0} menys"',
        'redesign.catalog.common.count#0:few: "{0} elements del shell"',
        "common:",
        '  count#0:two: "{0} dos"',              # nested spelling of the same line
        '  count#0:many: "{count} molts"',       # a function never fills a named token
        'common.count#0:plural: "{0} x"',        # not a CLDR category
        'common.count#0>1: "{0} x"',
        'common.count#0=1&: "{0} x"',
        'common.count#: "{0} x"',
        'common.count#\u0663:one: "{0} x"',     # Arabic-Indic digit: JS \\d is ASCII-only
        'common.count#0:one.x: "{0} x"',
        'common.save#*: Desa',                   # a string key has no cases
        'common.save: Desa',
        'common.gone#*: "{0} antic"',            # no such English function
        '"#*": orfe',
    ]).encode()
    _serve(monkeypatch, entry, core=b"hello: Hola", tui=b'files#*: "{0} fitxers"\nready: Llest', desktop=desktop)
    community_locales.install_locale_data(entry, "ca", home=tmp_path)
    assert overlay_layer(tmp_path, "ca", "desktop") == {
        "common.count#0:one": "{0} element", "common.count#*": "{0} elements",
        "common.count#0=0&1:none": "Cap element", "common.count#0=-1": "{0} menys",
        "redesign.catalog.common.count#0:few": "{0} elements del shell", "common.count#0:two": "{0} dos",
        "common.save": "Desa"}
    assert overlay_layer(tmp_path, "ca", "tui") == {"ready": "Llest"}  # cases are a Desktop feature
