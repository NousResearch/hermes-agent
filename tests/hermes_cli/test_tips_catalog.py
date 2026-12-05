"""hermes_cli.tips reads its catalog through i18n: count follows the English catalog, text follows the
active language, and a partial translation falls back to English per tip."""

from __future__ import annotations

import pytest

from agent import i18n
from agent.i18n import t
from hermes_cli import tips
from hermes_cli.commands import _is_gateway_available, resolve_command


@pytest.fixture(autouse=True)
def _fresh_caches():
    tips.reset_tips_cache()
    i18n.reset_language_cache()
    yield
    tips.reset_tips_cache()
    i18n.reset_language_cache()


def test_every_tip_key_resolves_to_catalog_text():
    keys = tips.tip_keys()
    assert keys, "the English catalog ships tips"
    assert all(t(k) != k for k in keys), "a bare key echo means the catalog is missing the entry"
    assert len(set(keys)) == len(keys)


def test_random_tip_and_placeholder_come_from_the_catalog():
    assert tips.get_random_tip() in {t(k) for k in tips.tip_keys()}
    assert tips.get_random_composer_placeholder() in {t(k) for k in tips.composer_placeholder_keys()}


def test_surface_tip_pools_only_reference_commands_available_there():
    gateway_keys = set(tips._tip_keys_for_surface("gateway"))
    cli_keys = set(tips._tip_keys_for_surface("cli"))

    assert gateway_keys
    assert cli_keys
    for key in gateway_keys:
        for name in tips._tip_command_refs_for_key(key):
            command = resolve_command(name)
            assert command is not None, key
            assert _is_gateway_available(command), key
    for key in cli_keys:
        for name in tips._tip_command_refs_for_key(key):
            command = tips._resolve_cli_command_ref(name)
            assert command is not None, key
            assert not command.gateway_only, key


def test_every_surface_exclusion_has_explicit_metadata_or_an_unavailable_command():
    from hermes_cli.commands import _resolve_config_gates

    all_keys = set(tips.tip_keys())
    cli_keys = set(tips._tip_keys_for_surface("cli"))
    gateway_keys = set(tips._tip_keys_for_surface("gateway"))
    gateway_overrides = _resolve_config_gates()

    for key, ignored in tips._NON_COMMAND_SLASH_REFS.items():
        assert key in all_keys
        assert ignored <= tips._tip_command_refs(t(key, lang=i18n.DEFAULT_LANGUAGE))
    for key in all_keys - cli_keys:
        refs = tips._tip_command_refs_for_key(key)
        assert refs
        assert any(tips._resolve_cli_command_ref(name) is None for name in refs)
    for key in all_keys - gateway_keys - tips._CLI_ONLY_TIP_KEYS:
        refs = tips._tip_command_refs_for_key(key)
        assert refs
        assert any(
            (command := resolve_command(name)) is None
            or not _is_gateway_available(command, gateway_overrides)
            for name in refs
        )


def test_gateway_pool_rejects_non_command_cli_only_references():
    gateway_tips = tips._tips_for_surface("gateway")

    assert t("tips.t043") not in gateway_tips  # Ctrl+Z / shell fg
    assert t("tips.t051") not in gateway_tips  # hermes chat -t
    assert all("hermes " not in tip for tip in gateway_tips)
    assert all("Ctrl+" not in tip and "Alt+" not in tip for tip in gateway_tips)


def test_cli_pool_keeps_valid_prefix_and_non_command_slash_references():
    cli_tips = tips._tips_for_surface("cli")
    gateway_tips = tips._tips_for_surface("gateway")

    assert t("tips.t205") in cli_tips  # /h and /mod are valid unique CLI prefixes
    assert t("tips.t277") in cli_tips  # /command is a placeholder
    assert t("tips.t375") in cli_tips  # /v1/models is an API route
    assert t("tips.t375") in gateway_tips
    assert t("tips.t376") in cli_tips  # /dashboard-plugins/<name>/ is a path
    assert t("tips.t205") not in gateway_tips
    assert t("tips.t277") not in gateway_tips
    assert t("tips.t376") not in gateway_tips


def test_surface_classification_uses_english_identifiers_not_translated_prose(monkeypatch):
    monkeypatch.setattr(tips, "tip_keys", lambda: ("tips.t001",))

    def fake_t(key, *, lang=None, **_kwargs):
        if key != "tips.t001":
            return key
        return "Try /busy" if lang == i18n.DEFAULT_LANGUAGE else "Try /busy-suffix"

    monkeypatch.setattr(tips, "t", fake_t)

    assert tips._tips_for_surface("cli") == ["Try /busy-suffix"]
    assert tips._tips_for_surface("gateway") == ["Try /busy-suffix"]


def test_cli_pool_rejects_unresolved_command_references(monkeypatch):
    monkeypatch.setattr(tips, "tip_keys", lambda: ("tips.t001", "tips.t002"))
    monkeypatch.setattr(tips, "t", lambda key, **_kwargs: {
        "tips.t001": "Try /definitely_missing",
        "tips.t002": "Try /goal-Judge",
    }.get(key, key))

    assert tips._tips_for_surface("cli") == []
    assert tips.get_random_tip(surface="cli") == tips.SAFE_FALLBACK_TIP


def test_busy_tip_is_available_on_both_surfaces():
    busy_tip = t("tips.t291")

    assert busy_tip in tips._tips_for_surface("cli")
    assert busy_tip in tips._tips_for_surface("gateway")


def test_cli_tip_call_site_requests_cli_surface(monkeypatch):
    from hermes_cli.cli_info_mixin import CLIInfoMixin

    calls = []
    monkeypatch.setattr(tips, "get_random_tip", lambda **kwargs: calls.append(kwargs) or "tip")
    monkeypatch.setattr(CLIInfoMixin, "_console_print", lambda self, line: None, raising=False)
    host = CLIInfoMixin()

    CLIInfoMixin._print_random_tip(host)

    assert calls == [{"surface": "cli"}]


def test_surface_filter_handles_adjacent_commands_and_has_safe_fallback(monkeypatch):
    assert tips._tip_command_refs("Try /queue/skin or /some_command") == {
        "queue", "skin", "some_command"
    }
    monkeypatch.setattr(tips, "tip_keys", lambda: ("tips.t001", "tips.t002"))
    monkeypatch.setattr(tips, "t", lambda key, **_kwargs: {
        "tips.t001": "Try /skin",
        "tips.t002": "Try /verbose",
    }.get(key, key))

    selected = tips.get_random_tip(surface="gateway")

    assert selected == tips.SAFE_FALLBACK_TIP
    assert not tips._tip_command_refs(selected)


def test_pickers_follow_active_language_with_english_fallback(tmp_path, monkeypatch):
    (tmp_path / "en.yaml").write_text(
        "tips:\n  t001: 'first'\n  t002: 'second'\n  placeholder:\n    p01: 'ask'\n", encoding="utf-8")
    (tmp_path / "de.yaml").write_text("tips:\n  t001: 'erstens'\n", encoding="utf-8")
    monkeypatch.setattr(i18n, "_locales_dir", lambda: tmp_path)
    monkeypatch.setenv("HERMES_LANGUAGE", "de")
    i18n.reset_language_cache()
    tips.reset_tips_cache()
    try:
        assert tips.tip_keys() == ("tips.t001", "tips.t002")  # count comes from English
        assert tips.composer_placeholder_keys() == ("tips.placeholder.p01",)
        seen = {tips.get_random_tip() for _ in range(50)}
        assert seen == {"erstens", "second"}  # translated where present, English otherwise
        assert tips.get_random_composer_placeholder() == "ask"
    finally:
        i18n.reset_language_cache()
        tips.reset_tips_cache()
