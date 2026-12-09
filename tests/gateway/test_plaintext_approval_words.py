"""Adapters and busy-session routing share the same localized approval replies."""

import pytest

from agent import i18n
from gateway.platforms import helpers


@pytest.fixture(autouse=True)
def isolated_language(monkeypatch):
    monkeypatch.delenv("HERMES_LANGUAGE", raising=False)
    i18n.reset_language_cache()
    yield
    i18n.reset_language_cache()


@pytest.mark.parametrize("word,expected", [
    ("yes", ("approve", "")), ("no", ("deny", "")),
    ("always", ("approve", "always")), ("session", ("approve", "session")),
    ("👍", ("approve", "")), ("👎", ("deny", "")),
])
def test_shared_words_keep_existing_approval_choices(word, expected):
    assert helpers.plaintext_approval_words()[word] == expected


def test_shared_words_include_english_and_the_requesting_profiles_language(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("display:\n  language: zh\n", encoding="utf-8")
    words = helpers.plaintext_approval_words()
    assert words["yes"] == words["批准"] == ("approve", "")
    assert words["no"] == words["拒绝"] == ("deny", "")
    assert words["本会话"] == ("approve", "session")


def test_shared_words_use_locale_overlays_without_losing_english(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("display:\n  language: zh\n", encoding="utf-8")
    locales = tmp_path / "locales"
    locales.mkdir()
    (locales / "zh.yaml").write_text('approval.inputs.approve: "准了, yes, 准了, "\n', encoding="utf-8")
    words = helpers.plaintext_approval_words()
    assert words["准了"] == words["yes"] == ("approve", "")
    assert "" not in words


def test_shared_words_do_not_freeze_one_profiles_overlay(tmp_path, monkeypatch):
    for profile, reply in [("first", "准了"), ("second", "开工")]:
        home = tmp_path / profile
        (home / "locales").mkdir(parents=True)
        (home / "config.yaml").write_text("display:\n  language: zh\n", encoding="utf-8")
        (home / "locales/zh.yaml").write_text(f'approval.inputs.approve: "{reply}"\n', encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(home))
        words = helpers.plaintext_approval_words()
        assert words[reply] == ("approve", "")
        assert ("准了" if profile == "second" else "开工") not in words
