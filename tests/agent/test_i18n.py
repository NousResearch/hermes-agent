"""Tests for agent.i18n -- English-only bundled catalog, fallback, language resolution."""

from __future__ import annotations

from pathlib import Path

import hermes_yaml as yaml

from agent import i18n


LOCALES_DIR = Path(__file__).resolve().parents[2] / "locales"


def _load_raw(lang: str) -> dict:
    with (LOCALES_DIR / f"{lang}.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _flatten(d, prefix="") -> dict:
    flat = {}
    for k, v in (d or {}).items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            flat.update(_flatten(v, key))
        else:
            flat[key] = v
    return flat


# ---------------------------------------------------------------------------
# The bundled catalog is English only: every other language is an on-demand pack (official catalog
# entry ``hermes-language-packs`` or a community entry), whose own repo guards key/placeholder parity.
# ---------------------------------------------------------------------------


def test_bundled_locales_are_english_core_only():
    """``locales/`` ships ``en.yaml`` plus the generated key exports, no file per language or surface:
    a translation left here would drift from the pack that now owns it."""
    assert i18n.SUPPORTED_LANGUAGES == ("en",)
    assert sorted(p.name for p in LOCALES_DIR.glob("*.yaml")) == ["en.yaml"]


def test_english_catalog_values_have_no_escaped_newlines():
    """A double-escaped ``\\\\n`` in YAML loads as a visible backslash-n, so
    pickers render ``\\n`` text instead of line breaks (e.g. /reasoning, /fast)."""
    escaped = [key for key, value in _flatten(_load_raw("en")).items() if "\\n" in value]
    assert not escaped, f"en.yaml has literal \\n in: {escaped}"


# ---------------------------------------------------------------------------
# Language resolution
# ---------------------------------------------------------------------------











def test_default_when_nothing_set(monkeypatch, tmp_path):
    """With no env var and no config override (or an empty language key), falls back to English."""
    monkeypatch.delenv("HERMES_LANGUAGE", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    i18n.reset_language_cache()
    assert i18n.get_language() == "en"
    (tmp_path / "config.yaml").write_text("display:\n  language: ''\n", encoding="utf-8")
    i18n.reset_language_cache()
    assert i18n.get_language() == "en"


def test_language_is_per_profile_under_multiplex(monkeypatch, tmp_path):
    """HERMES_LANGUAGE in the DEFAULT profile's environ must not leak into a secondary profile's
    turn, and the config-language cache must not freeze one profile's ``display.language`` for all."""
    from agent import secret_scope
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    default_home = tmp_path / "default"
    prof_b = tmp_path / "b"
    # Only English is bundled: each profile renders its language from its own overlay.
    for home, lang in ((default_home, "fr"), (prof_b, "de")):
        (home / "locales").mkdir(parents=True)
        (home / "locales" / f"{lang}.yaml").write_text("approval:\n  denied: x\n", encoding="utf-8")
        (home / "config.yaml").write_text(f"display:\n  language: {lang}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_LANGUAGE", "zh")  # default profile's .env, bridged into environ
    monkeypatch.setenv("HERMES_HOME", str(default_home))
    i18n.reset_language_cache()
    secret_scope.set_multiplex_active(True)  # pins the launch home; a served turn binds an override
    token = secret_scope.set_secret_scope({})
    try:
        assert i18n.get_language() == "fr"  # scoped miss: env ignored, this profile's config wins
        home_token = set_hermes_home_override(prof_b)
        try:
            assert i18n.get_language() == "de"  # not the first profile's cached "fr"
        finally:
            reset_hermes_home_override(home_token)
    finally:
        secret_scope.reset_secret_scope(token)
        secret_scope.set_multiplex_active(False)
        i18n.reset_language_cache()


# ---------------------------------------------------------------------------
# t() semantics
# ---------------------------------------------------------------------------







def test_t_missing_key_in_non_english_falls_back_to_english(tmp_path, monkeypatch):
    """If a key exists in English but not in the target locale, fall back."""
    # Stand up a fake incomplete locale under a temp locales dir.
    fake_locales = tmp_path / "locales"
    fake_locales.mkdir()
    (fake_locales / "en.yaml").write_text("foo: English Foo\n", encoding="utf-8")
    (fake_locales / "zh.yaml").write_text("# intentionally empty\n", encoding="utf-8")
    monkeypatch.setattr(i18n, "_locales_dir", lambda: fake_locales)
    i18n.reset_language_cache()
    try:
        assert i18n.t("foo", lang="zh") == "English Foo"
    finally:
        # Clear the cache on teardown so subsequent tests don't see the
        # fake "foo: English Foo" catalog instead of the real locales/*.yaml.
        i18n.reset_language_cache()




# ---------------------------------------------------------------------------
# _locales_dir resolution ladder -- regression for #23943 / #27632 / #35374.
# Sealed installs (Nix store venv, pip wheel) have no source tree next to
# agent/, so _locales_dir must resolve via env override or the data scheme.
# ---------------------------------------------------------------------------



def test_locales_dir_env_override_ignored_when_missing(tmp_path, monkeypatch):
    """A bogus HERMES_BUNDLED_LOCALES falls through to source/wheel resolution
    instead of returning a path that doesn't exist."""
    monkeypatch.setenv("HERMES_BUNDLED_LOCALES", str(tmp_path / "does-not-exist"))
    result = i18n._locales_dir()
    assert result != tmp_path / "does-not-exist"
    # In a source checkout this is the repo-root locales dir.
    assert result.name == "locales"




# ---------------------------------------------------------------------------
# Offline pack snapshot: a native build stages the official pack's DATA under
# ``<locales>/language-packs/`` so its languages render with no download.
# ---------------------------------------------------------------------------


def _stage_snapshot(root: Path, langs=("de",), files=None) -> Path:
    locales = root / "locales"
    snap = locales / i18n.SNAPSHOT_DIRNAME
    (snap / "locales").mkdir(parents=True)
    (locales / "en.yaml").write_text("a: A\nb: B\nc: C\n", encoding="utf-8")
    (snap / "plugin.yaml").write_text(yaml.safe_dump({"name": "hermes-language-packs", "version": "0.1.1",
                                                     "provides_locales": list(langs)}), encoding="utf-8")
    defaults = {"de.yaml": "a: Snap-A\nb: Snap-B\nc: Snap-C\n", "de.tui.yaml": "status: Bereit\n"}
    for name, body in (defaults if files is None else files).items():
        (snap / "locales" / name).write_text(body, encoding="utf-8")
    return locales


def test_snapshot_renders_offline_below_the_overlay_and_enabled_packs(tmp_path, monkeypatch):
    from agent import i18n_layers

    locales = _stage_snapshot(tmp_path)
    home = tmp_path / "home"
    (home / "locales").mkdir(parents=True)
    (home / "locales" / "de.yaml").write_text("b: Overlay-B\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(i18n, "_locales_dir", lambda: locales)
    i18n_layers._reset_registry_for_tests()
    i18n.reset_language_cache()
    try:
        assert "de" in i18n.installed_languages()
        assert i18n.t("a", lang="de") == "Snap-A"
        assert i18n.t("b", lang="de") == "Overlay-B"  # the user overlay stays above the snapshot
        i18n_layers.register_pack("de", "core", {"c": "Profile-C"}, source="plugin:hermes-language-packs")
        assert i18n.t("c", lang="de") == "Profile-C"  # an enabled profile install of the pack wins
        assert i18n.surface_catalog("de", "tui") == {"status": "Bereit"}
        assert i18n.installed_language_id("de-AT") == "de"
    finally:
        i18n_layers._reset_registry_for_tests()
        i18n.reset_language_cache()


def test_snapshot_serves_only_declared_contained_catalogs(tmp_path, monkeypatch):
    """Undeclared ids, files escaping the snapshot and a broken manifest add no language."""
    outside = tmp_path / "outside.yaml"
    outside.write_text("a: Escaped\n", encoding="utf-8")
    locales = _stage_snapshot(tmp_path / "x", langs=("de", "fr"), files={"de.yaml": "a: Snap-A\n", "xx.yaml": "a: XX\n"})
    (locales / i18n.SNAPSHOT_DIRNAME / "locales" / "fr.yaml").symlink_to(outside)
    monkeypatch.setattr(i18n, "_locales_dir", lambda: locales)
    i18n.reset_language_cache()
    try:
        assert i18n.pack_snapshot().languages == frozenset({"de"})
        assert i18n.t("a", lang="fr") == "A" and i18n.t("a", lang="xx") == "A"
        (locales / i18n.SNAPSHOT_DIRNAME / "plugin.yaml").write_text("name: [unclosed\n", encoding="utf-8")
        i18n.reset_language_cache()
        assert i18n.pack_snapshot() is None
        assert i18n.t("a", lang="de") == "A"
    finally:
        i18n.reset_language_cache()
