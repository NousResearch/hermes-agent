"""hermes_cli.tips reads its catalog through i18n: count follows the English catalog, text follows the
active language, and a partial translation falls back to English per tip."""

from __future__ import annotations

import re

import pytest

from agent import i18n
from agent.i18n import t
from hermes_cli import tips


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


def test_gateway_tips_never_recommend_a_command_the_gateway_rejects(tmp_path, monkeypatch):
    """#162603: ``/new`` on a messaging platform recommended ``/statusbar``, which the gateway then
    rejected as unknown. The gateway-safe pool must skip tips that name a ``cli_only`` command."""
    (tmp_path / "en.yaml").write_text(
        "tips:\n"
        "  t001: '/statusbar toggles the context bar.'\n"
        "  t002: '/new starts a fresh session.'\n", encoding="utf-8")
    monkeypatch.setattr(i18n, "_locales_dir", lambda: tmp_path)
    i18n.reset_language_cache()
    tips.reset_tips_cache()
    try:
        assert {tips.get_random_tip() for _ in range(50)} == {
            "/statusbar toggles the context bar.", "/new starts a fresh session."}
        assert {tips.get_random_tip(gateway_safe=True) for _ in range(50)} == {
            "/new starts a fresh session."}
    finally:
        i18n.reset_language_cache()
        tips.reset_tips_cache()


def test_gateway_safe_tips_from_the_shipped_catalog_avoid_gateway_unknown_commands():
    """The real catalog: no gateway-safe draw may name a command the gateway cannot dispatch."""
    from hermes_cli.commands import COMMAND_REGISTRY, resolve_command

    gateway_unknown = {c.name for c in COMMAND_REGISTRY if c.cli_only and not c.gateway_config_gate}
    assert gateway_unknown, "the registry still has cli_only commands"
    for _ in range(300):
        text = tips.get_random_tip(gateway_safe=True)
        for token in re.findall(r"/([A-Za-z][\w-]*)", text):
            command = resolve_command(token)
            assert (command.name if command else token) not in gateway_unknown, text

