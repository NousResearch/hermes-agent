"""A community picker selection imports pinned translations, not a plugin."""

import pytest

from agent.i18n_layers import clear_cache, overlay_layer
from hermes_cli import community_locales
from hermes_cli.plugin_catalog import PluginCatalogEntry


@pytest.fixture
def entry():
    return PluginCatalogEntry(
        name="hermes-lang-ca", repo="https://github.com/example/ca", sha="a" * 40,
        description="Catalan", maintainer="example", provides_locales=["ca"],
        locale_surfaces=["core", "desktop"],
    )


def test_pinned_data_is_profile_local_and_below_user_edits(entry, tmp_path, monkeypatch):
    home = tmp_path / "first"
    (home / "locales").mkdir(parents=True)
    (home / "locales/ca.yaml").write_text("hello: Personal\n", encoding="utf-8")
    root = f"https://raw.githubusercontent.com/example/ca/{entry.sha}/locales"
    files = {f"{root}/ca.yaml": b"hello: Hola\nbye: Adeu", f"{root}/ca.desktop.yaml": b"save: Desa"}
    monkeypatch.setattr(community_locales, "_fetch", lambda url, label: files.pop(url))
    community_locales.install_locale_data(entry, "ca", home=home)
    assert not files
    assert overlay_layer(home, "ca") == {"hello": "Personal", "bye": "Adeu"}
    assert overlay_layer(home, "ca", "desktop") == {"save": "Desa"}
    assert not overlay_layer(tmp_path / "second", "ca", "desktop")
    assert not (home / "plugins").exists()


def test_community_formatting_cannot_change_prompt_fields(entry, tmp_path, monkeypatch):
    from agent import i18n
    monkeypatch.setattr(i18n, "_load_bundled", lambda lang: {"ask": "Run {cmd}?", "ok": "Hi {user}"})
    payloads = iter([b'ask: Run?\nok: "Hola {user}"\nbad: "{user.name}"', b"save: Desa"])
    monkeypatch.setattr(community_locales, "_fetch", lambda url, label: next(payloads))
    community_locales.install_locale_data(entry, "ca", home=tmp_path)
    assert overlay_layer(tmp_path, "ca") == {"ok": "Hola {user}"}


def test_invalid_last_surface_preserves_previous_language(entry, tmp_path, monkeypatch):
    payloads = iter([b"hello: Hola", b"save: Desa", b"hello: Changed", b"save: [invalid]"])
    monkeypatch.setattr(community_locales, "_fetch", lambda url, label: next(payloads))
    community_locales.install_locale_data(entry, "ca", home=tmp_path)
    with pytest.raises(community_locales.CommunityLocaleError):
        community_locales.install_locale_data(entry, "ca", home=tmp_path)
    clear_cache()
    assert overlay_layer(tmp_path, "ca") == {"hello": "Hola"}
    assert overlay_layer(tmp_path, "ca", "desktop") == {"save": "Desa"}
