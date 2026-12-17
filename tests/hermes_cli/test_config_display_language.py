"""``hermes config set display.language`` accepts every ``supported_languages()`` id — a user overlay
(with its regional tags), a language the official catalog offers (installed before the write), and a plugin
language pack found through real discovery — stores the canonical id, and refuses unknown ids naming the
options. Only English is bundled."""

from __future__ import annotations

import pytest
import hermes_yaml as yaml

from agent import i18n, i18n_layers
from hermes_cli import language_packs
from hermes_cli.config import set_config_value


@pytest.fixture
def home(tmp_path, monkeypatch):
    from hermes_cli import plugins as plugins_mod

    home = tmp_path / "home"
    home.mkdir()
    (home / ".env").touch()
    (home / "config.yaml").write_text("display:\n  language: en\n", encoding="utf-8")
    empty_bundled = tmp_path / "bundled"
    empty_bundled.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: empty_bundled)
    i18n_layers._reset_registry_for_tests()
    i18n.reset_language_cache()
    yield home
    i18n_layers._reset_registry_for_tests()
    i18n.reset_language_cache()


@pytest.fixture
def installs(monkeypatch):
    """Stand-in for the catalog download only: records each language the switch asked to install."""
    calls: list[str] = []
    monkeypatch.setattr(language_packs, "ensure_language_pack", calls.append)
    return calls


def _saved_language(home) -> str:
    return yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))["display"]["language"]


def test_overlay_language_and_its_regional_tag_are_accepted(home, capsys):
    """``nl`` is neither bundled nor offered by the catalog: the user overlay alone supplies it, so the
    switch downloads nothing and a regional tag resolves to it (stored canonical)."""
    (home / "locales").mkdir()
    (home / "locales" / "nl.yaml").write_text(yaml.safe_dump({"approval": {"denied": "Geweigerd"}}),
                                              encoding="utf-8")
    set_config_value("display.language", "nl-BE")
    assert _saved_language(home) == "nl"
    assert i18n.get_language() == "nl"
    assert i18n.t("approval.denied") == "Geweigerd"


def test_offered_language_installs_its_pack_before_the_write(home, installs, capsys):
    set_config_value("display.language", "de")
    assert installs == ["de"] and _saved_language(home) == "de"
    set_config_value("display.language", "zh-TW")  # alias of an offered pack; stored canonical
    assert installs == ["de", "zh-hant"] and _saved_language(home) == "zh-hant"


def test_failed_install_leaves_the_saved_language_alone(home, monkeypatch, capsys):
    def refuse(lang):
        raise language_packs.LanguagePackError("offline")

    monkeypatch.setattr(language_packs, "ensure_language_pack", refuse)
    with pytest.raises(SystemExit):
        set_config_value("display.language", "de")
    assert "offline" in capsys.readouterr().err
    assert _saved_language(home) == "en"


def test_unknown_language_is_refused_with_the_available_list(home, installs, capsys):
    with pytest.raises(SystemExit):
        set_config_value("display.language", "klingon")
    err = capsys.readouterr().err
    assert "klingon" in err and "Available:" in err
    assert "en (English)" in err and "de (Deutsch)" in err  # offered packs are listed before install
    assert installs == []
    assert _saved_language(home) == "en"


def test_pack_language_is_accepted_once_the_pack_is_installed(home, capsys):
    """``eo`` is offered by no catalog entry, so the locally installed pack is its only supplier."""
    plugin = home / "plugins" / "hermes-lang-eo"
    (plugin / "locales").mkdir(parents=True)
    (plugin / "plugin.yaml").write_text(yaml.safe_dump({
        "name": "hermes-lang-eo", "version": "1.0.0", "description": "Esperanto pack", "provides_locales": ["eo"],
    }), encoding="utf-8")
    (plugin / "locales" / "eo.yaml").write_text(yaml.safe_dump({"approval": {"denied": "Rifuzita"}}), encoding="utf-8")
    (home / "config.yaml").write_text(yaml.safe_dump({"display": {"language": "en"},
                                                     "plugins": {"enabled": ["hermes-lang-eo"]}}), encoding="utf-8")

    set_config_value("display.language", "eo")
    assert _saved_language(home) == "eo"
    assert i18n.get_language() == "eo"
    assert i18n.t("approval.denied") == "Rifuzita"
