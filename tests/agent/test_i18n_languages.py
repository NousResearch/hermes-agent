"""Language identity: every bundled or catalog-offered language has an endonym row; ``language_options``
is ``en`` first, endonym-only, and reports where each language comes from (``catalog`` = offered, not
installed)."""

from __future__ import annotations

from agent import i18n
from agent.i18n_languages import BUNDLED_LANGUAGE_INFO, describe_language


def test_identity_table_covers_bundled_and_offered_languages():
    """The picker lists offered languages before any pack is installed, so their native name and
    direction must come from this table, not from pack metadata that is not on disk yet."""
    assert set(i18n.SUPPORTED_LANGUAGES) | set(i18n.offered_language_packs()) <= set(BUNDLED_LANGUAGE_INFO)
    for lang, (endonym, rtl) in BUNDLED_LANGUAGE_INFO.items():
        assert endonym.strip() and endonym != lang, lang  # a real native name, never the bare id
        assert isinstance(rtl, bool)
    assert BUNDLED_LANGUAGE_INFO["ar"][1] is True


def test_language_options_are_en_first_sorted_and_sourced(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    i18n.reset_language_cache()
    try:
        options = i18n.language_options()
    finally:
        i18n.reset_language_cache()
    ids = [o["id"] for o in options]
    assert ids == ["en", *sorted(set(ids) - {"en"})]
    rows = {row["id"]: row for row in options}
    assert rows["en"]["source"] == "bundled"
    # Both the official pack and a community-only offer must appear before installation.
    for lang in ("de", "ca"):
        assert rows[lang]["source"] == "catalog"
        assert "desktop" in rows[lang]["surfaces"]
    assert not (tmp_path / "plugins" / "hermes-language-packs").exists()
    assert set(options[0]) == {"id", "endonym", "rtl", "source", "surfaces"}


def test_describe_language_precedence():
    # Pack metadata names a pack-only language; the bundled table wins for a bundled id even if a pack
    # re-declares it; an overlay-only language is reported as such and falls back to the bare id.
    pack = {"endonym": "Polski", "rtl": False, "source": "plugin:hermes-lang-pl"}
    assert describe_language("pl", pack=pack, overlay=False, surfaces=("core", "desktop")) == {
        "id": "pl", "endonym": "Polski", "rtl": False, "source": "plugin:hermes-lang-pl", "surfaces": ["core", "desktop"]}
    assert describe_language("ar", pack={**pack, "endonym": "Other", "rtl": False}, overlay=False, surfaces=())["endonym"] == "العربية"
    assert describe_language("ar", pack={**pack, "rtl": False}, overlay=False, surfaces=())["rtl"] is True
    assert describe_language("eo", pack=None, overlay=True, surfaces=()) == {
        "id": "eo", "endonym": "eo", "rtl": False, "source": "overlay", "surfaces": []}
    assert describe_language("en", pack=None, overlay=True, surfaces=(), bundled=True)["source"] == "bundled"


def test_language_surfaces_report_each_layer(monkeypatch, tmp_path):
    """Installed surfaces must stay distinct from surfaces the picker offers for download."""
    import hermes_yaml as yaml

    from agent import i18n_layers

    home = tmp_path / "home"
    (home / "locales").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    bundled = tmp_path / "bundled"
    bundled.mkdir()
    (bundled / "en.yaml").write_text("hello: Hello\n", encoding="utf-8")
    monkeypatch.setattr(i18n, "_locales_dir", lambda: bundled)
    i18n_layers._reset_registry_for_tests()
    i18n.reset_language_cache()
    try:
        surfaces = i18n.language_surfaces()
        assert "ko" not in surfaces
        assert surfaces["en"] == ("core",)

        (home / "locales" / "ko.desktop.yaml").write_text(yaml.safe_dump({"settings": {"title": "설정"}}),
                                                         encoding="utf-8")
        i18n_layers.register_pack("pl", "desktop", {"settings.title": "Ustawienia"}, source="plugin:hermes-lang-pl")
        i18n.reset_language_cache()
        surfaces = i18n.language_surfaces()
        assert surfaces["ko"] == ("desktop",)
        assert surfaces["pl"] == ("desktop",)
        rows = {row["id"]: row for row in i18n.language_options()}
        assert rows["ko"]["surfaces"] == ["core", "tui", "desktop"]
        assert rows["pl"]["surfaces"] == ["desktop"]
        assert rows["ja"]["surfaces"] == ["core", "tui", "desktop"]

        # A layer that loaded no strings advertises nothing: an empty or unparseable overlay, an empty pack.
        (home / "locales" / "ja.desktop.yaml").write_text("# nothing translated yet\n", encoding="utf-8")
        (home / "locales" / "de.desktop.yaml").write_text("settings: [unclosed\n", encoding="utf-8")
        i18n_layers.register_pack("uk", "desktop", {}, source="plugin:hermes-lang-uk")
        i18n.reset_language_cache()
        surfaces = i18n.language_surfaces()
        assert not {"ja", "de", "uk"}.intersection(surfaces)
    finally:
        i18n_layers._reset_registry_for_tests()
        i18n.reset_language_cache()


def test_staged_snapshot_languages_are_bundled_rows_not_install_offers(monkeypatch, tmp_path):
    """A native build's offline snapshot: the picker must not ask to install (``catalog``) a language that
    already renders, and must advertise only the surfaces the snapshot really ships."""
    import hermes_yaml as yaml

    from agent import i18n_layers

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    locales = tmp_path / "locales"
    snap = locales / i18n.SNAPSHOT_DIRNAME
    (snap / "locales").mkdir(parents=True)
    (locales / "en.yaml").write_text("hello: Hello\n", encoding="utf-8")
    (snap / "plugin.yaml").write_text(yaml.safe_dump({"name": "hermes-language-packs", "provides_locales": ["ar"]}),
                                      encoding="utf-8")
    (snap / "locales" / "ar.yaml").write_text("hello: مرحبا\n", encoding="utf-8")
    (snap / "locales" / "ar.desktop.yaml").write_text("settings:\n  title: الإعدادات\n", encoding="utf-8")
    monkeypatch.setattr(i18n, "_locales_dir", lambda: locales)
    i18n_layers._reset_registry_for_tests()
    i18n.reset_language_cache()
    try:
        rows = {row["id"]: row for row in i18n.language_options()}
        assert rows["ar"] == {"id": "ar", "endonym": "العربية", "rtl": True, "source": "bundled",
                              "surfaces": ["core", "desktop"]}
        assert rows["de"]["source"] == "catalog"  # not in the snapshot: still an install offer
    finally:
        i18n_layers._reset_registry_for_tests()
        i18n.reset_language_cache()
