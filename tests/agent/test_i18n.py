"""Tests for agent.i18n -- catalog parity, fallback, language resolution."""

from __future__ import annotations

from pathlib import Path

import pytest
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
# Catalog completeness -- this is the key invariant test.  If someone adds a
# new key to en.yaml they MUST add it to every other locale, else runtime
# falls back to English for those users and defeats the feature.
# ---------------------------------------------------------------------------



@pytest.mark.parametrize("lang", [l for l in i18n.SUPPORTED_LANGUAGES if l != "en"])
def test_catalog_keys_match_english(lang: str):
    """Every non-English catalog must have exactly the same key set as English."""
    en_keys = set(_flatten(_load_raw("en")).keys())
    lang_keys = set(_flatten(_load_raw(lang)).keys())
    missing = en_keys - lang_keys
    extra = lang_keys - en_keys
    assert not missing, f"{lang}.yaml missing keys: {sorted(missing)}"
    assert not extra, f"{lang}.yaml has keys not in en.yaml: {sorted(extra)}"


@pytest.mark.parametrize("lang", list(i18n.SUPPORTED_LANGUAGES))
def test_catalog_placeholders_match_english(lang: str):
    """Every translated value must use the same {placeholder} tokens as English.

    A mistranslated placeholder (e.g. ``{description}`` typoed as ``{descricao}``)
    would either raise KeyError at runtime or silently drop the interpolated
    value.  Pin parity at the test layer.
    """
    import re
    placeholder_re = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")
    en_flat = _flatten(_load_raw("en"))
    lang_flat = _flatten(_load_raw(lang))
    for key, en_value in en_flat.items():
        en_placeholders = set(placeholder_re.findall(en_value))
        lang_value = lang_flat.get(key, "")
        lang_placeholders = set(placeholder_re.findall(lang_value))
        assert en_placeholders == lang_placeholders, (
            f"{lang}.yaml key={key!r}: placeholders {lang_placeholders} "
            f"don't match English {en_placeholders}"
        )


@pytest.mark.parametrize("lang", list(i18n.SUPPORTED_LANGUAGES))
def test_catalog_values_have_no_escaped_newlines(lang: str):
    """A double-escaped ``\\\\n`` in YAML loads as a visible backslash-n, so
    pickers render ``\\n`` text instead of line breaks (e.g. /reasoning, /fast)."""
    escaped = [key for key, value in _flatten(_load_raw(lang)).items() if "\\n" in value]
    assert not escaped, f"{lang}.yaml has literal \\n in: {escaped}"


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

    default_home = tmp_path / "default"; default_home.mkdir()
    prof_b = tmp_path / "b"; prof_b.mkdir()
    (default_home / "config.yaml").write_text("display:\n  language: fr\n")
    (prof_b / "config.yaml").write_text("display:\n  language: de\n")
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
# Code-to-catalog sync for agent/display.py's dynamic keys (#134523).
# The verb labels are built with f-strings at call time, so locale parity
# alone can't catch a drift: every locale matches en, gaps included. If a
# tool joins _TOOL_VERB_TOOLS (or bridge/_status fixed keys change) without
# its catalog entry, t() falls back to the bare key and the literal
# "display.verb.<tool>" leaks into Telegram/Slack/Discord bubbles.
# ---------------------------------------------------------------------------


def _en_catalog_keys() -> set:
    return set(_flatten(_load_raw("en")).keys())


def test_display_verb_keys_cover_curated_tool_set():
    """Every tool with a curated verb must have a display.verb.<tool> entry in en.yaml."""
    from agent.display import _TOOL_VERB_TOOLS

    missing = {f"display.verb.{tool}" for tool in _TOOL_VERB_TOOLS} - _en_catalog_keys()
    assert not missing, (
        "agent/display.py curates verbs for these tools but en.yaml ships no "
        f"display.verb.* entry (the bare key leaks into chat): {sorted(missing)}"
    )


def test_display_connector_and_status_phrase_keys_exist():
    """tool_verb_connector()/build_status_phrase() resolve fixed display keys."""
    required = {
        "display.verb_connector.search",
        "display.verb_connector.default",
        "display.status_phrase.verb",
        "display.status_phrase.using_tool",
    }
    missing = required - _en_catalog_keys()
    assert not missing, (
        f"en.yaml missing display keys resolved by agent/display.py: {sorted(missing)}"
    )


def test_display_bridge_generating_keys_cover_generating_tool_set():
    """bridge_generating_phrase() builds display.bridge_generating.<tool> per member."""
    from agent.display import _BRIDGE_GENERATING_TOOLS

    missing = {
        f"display.bridge_generating.{tool}" for tool in _BRIDGE_GENERATING_TOOLS
    } - _en_catalog_keys()
    assert not missing, (
        f"en.yaml missing display.bridge_generating.* keys: {sorted(missing)}"
    )
