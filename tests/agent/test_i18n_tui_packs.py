"""TUI catalogs: only English is bundled (``ui-tui/src/i18n/en.ts``; its key list is exported to
``locales/_keys.tui.json`` for pack validation). Every other language reaches the TUI through
``i18n.catalog {surface: 'tui'}`` from an overlay or an installed pack; an offered-but-uninstalled
language serves nothing, so the TUI stays English rather than rendering a stale bundled copy."""

from __future__ import annotations

from pathlib import Path

import hermes_yaml as yaml
import pytest

from agent import i18n, i18n_layers

LOCALES_DIR = Path(__file__).resolve().parents[2] / "locales"


@pytest.fixture
def home(tmp_path, monkeypatch):
    i18n_layers._reset_registry_for_tests()
    home = tmp_path / "home"
    (home / "locales").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "os-home"))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_LANGUAGE", raising=False)
    i18n.reset_language_cache()
    yield home
    i18n_layers._reset_registry_for_tests()
    i18n.reset_language_cache()


def test_no_translated_tui_catalog_is_bundled():
    assert (LOCALES_DIR / "_keys.tui.json").is_file()
    assert not sorted(p.name for p in LOCALES_DIR.glob("*.tui.yaml"))


def test_offered_language_serves_no_tui_strings_until_a_layer_supplies_them(home):
    assert "de" in i18n.offered_language_packs()
    assert i18n.surface_catalog("de", "tui") == {}

    (home / "locales" / "de.tui.yaml").write_text(yaml.safe_dump({"status": {"ready": "Bereit"}}), encoding="utf-8")
    i18n.reset_language_cache()
    assert i18n.surface_catalog("de", "tui") == {"status.ready": "Bereit"}


def test_core_surface_serves_layers_never_the_bundled_english(home):
    (home / "locales" / "de.yaml").write_text(yaml.safe_dump({"approval": {"denied": "Abgelehnt"}}), encoding="utf-8")
    i18n.reset_language_cache()
    assert i18n.surface_catalog("de", i18n_layers.CORE_SURFACE) == {"approval.denied": "Abgelehnt"}
    assert i18n.surface_catalog("en", i18n_layers.CORE_SURFACE) == {}
