"""Localized recovery retains the structured delivery markers introduced upstream."""

from types import SimpleNamespace

import pytest

from agent import i18n
from agent.context_engine import CompactionProgressText, automatic_compaction_status_message
from agent.conversation_compression import COMPACTION_STATUS
from agent.error_classifier import FailoverReason
from agent.manual_compression_feedback import compression_aborted_warning
from agent.stream_max_lifetime import StreamLifetimeExceeded
from agent.turn_failure_copy import exhausted_copy, nonretryable_copy


def test_localized_compaction_keeps_its_progress_marker(monkeypatch):
    monkeypatch.setenv("HERMES_LANGUAGE", "ru")
    i18n.reset_language_cache()
    message = automatic_compaction_status_message(object(), phase="start", default_message=COMPACTION_STATUS)
    assert isinstance(message, CompactionProgressText)
    assert message == COMPACTION_STATUS
    assert i18n.render_localized(message) != str(message)


def test_stream_lifetime_failure_is_localized_only_for_display(monkeypatch):
    monkeypatch.setenv("HERMES_LANGUAGE", "ru")
    i18n.reset_language_cache()
    fields = dict(label="OpenAI", attempts=3, summary="timeout", error=StreamLifetimeExceeded(300, 300))
    stored = exhausted_copy("timeout", **fields)
    shown = exhausted_copy("timeout", lang=None, **fields)
    assert stored.startswith("The response was still streaming when agent.stream_max_lifetime (300s)")
    assert "На всех 3 попытках" in shown and "agent.stream_max_lifetime" in shown


@pytest.mark.parametrize("model,remedy", [("some/model", "/model"), ("stepfun/step-3.7-flash:free", "/billing upgrade")])
def test_localized_data_policy_refusal_preserves_the_model_specific_remedy(monkeypatch, model, remedy):
    monkeypatch.setenv("HERMES_LANGUAGE", "ru")
    i18n.reset_language_cache()
    verdict = SimpleNamespace(reason=FailoverReason.data_policy_denied)
    fields = dict(provider="nous", model=model, summary="No endpoint qualifies.")
    stored = nonretryable_copy(verdict, **fields)
    shown = nonretryable_copy(verdict, lang=None, **fields)
    assert stored.startswith("This chat holds a result from a connected app")
    assert "подключённого приложения" in shown and "без обучения" in shown
    for text in (stored, shown):
        assert remedy in text and "/new" in text and "/compress" not in text


def test_localized_compression_refusal_keeps_the_privacy_guidance(monkeypatch):
    monkeypatch.setenv("HERMES_LANGUAGE", "ru")
    i18n.reset_language_cache()
    warning = compression_aborted_warning("data_policy_denied: No endpoint qualifies.")
    shown = i18n.render_localized(warning)
    assert str(warning).startswith("⚠ Compression skipped.")
    assert "подключённого приложения" in shown and "без обучения" in shown
    for text in (str(warning), shown):
        assert "auxiliary.compression.model" in text and "/new" in text and "/compress" not in text


@pytest.mark.parametrize("lang", i18n.SUPPORTED_LANGUAGES)
def test_every_bundled_privacy_refusal_offers_only_supported_remedies(lang):
    verdict = SimpleNamespace(reason=FailoverReason.data_policy_denied)
    shown = nonretryable_copy(verdict, provider="nous", model="some/model", summary="policy", lang=lang)
    assert "some/model" in shown and "/model" in shown and "/new" in shown
    assert "/compress" not in shown
