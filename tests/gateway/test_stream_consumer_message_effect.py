"""The turn-final gate for completion message effects (see TelegramAdapter._try_send_rich).

The consumer attaches ``metadata["message_effect"]`` only on a FINAL fresh send of a turn
that ran at least ``message_effect_min_seconds``; the adapter then resolves the id and the
platform limits (private chats, verified ids).
"""

from unittest.mock import MagicMock

import pytest

from gateway import run as gateway_run
from gateway import run_turn_stream_config as stream_config
from gateway.config import Platform
from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig


def _consumer(**cfg) -> GatewayStreamConsumer:
    return GatewayStreamConsumer(MagicMock(), "860026573", config=StreamConsumerConfig(**cfg))


class TestMessageEffectMetadata:
    def test_final_send_carries_the_effect(self):
        consumer = _consumer(message_effect="🎉", message_effect_min_seconds=0)
        assert consumer._metadata_for_send(final=True)["message_effect"] == "🎉"

    def test_interim_and_edit_sends_do_not(self):
        consumer = _consumer(message_effect="🎉", message_effect_min_seconds=0)
        assert "message_effect" not in (consumer._metadata_for_send(final=False) or {})
        assert "message_effect" not in (consumer._metadata_for_send(final=False, expect_edits=True) or {})

    def test_short_turn_does_not(self):
        consumer = _consumer(message_effect="🎉", message_effect_min_seconds=3600)
        assert "message_effect" not in (consumer._metadata_for_send(final=True) or {})

    def test_disabled_by_default(self):
        consumer = _consumer()
        assert "message_effect" not in (consumer._metadata_for_send(final=True) or {})

    def test_caller_metadata_is_preserved(self):
        consumer = GatewayStreamConsumer(
            MagicMock(), "860026573", config=StreamConsumerConfig(message_effect="🎉", message_effect_min_seconds=0),
            metadata={"thread_id": "7"})
        meta = consumer._metadata_for_send(final=True)
        assert meta["thread_id"] == "7"
        assert meta["notify"] is True
        assert meta["message_effect"] == "🎉"


class TestCompletionEffectSettings:
    def _settings(self, monkeypatch, display: dict, platform="telegram"):
        monkeypatch.setattr(gateway_run, "_load_gateway_config", lambda: {"display": display})
        monkeypatch.setattr(gateway_run, "_platform_config_key", lambda _platform: platform)
        source = MagicMock()
        source.platform = Platform.TELEGRAM
        return stream_config.completion_effect_settings(source)

    def test_enabled_reads_emoji_and_threshold(self, monkeypatch):
        emoji, minimum = self._settings(monkeypatch, {
            "message_effects": True, "message_effect": "🔥", "message_effect_min_seconds": 5})
        assert (emoji, minimum) == ("🔥", 5.0)

    def test_opt_out_returns_empty(self, monkeypatch):
        assert self._settings(monkeypatch, {})[0] == ""
        assert self._settings(monkeypatch, {"message_effects": False})[0] == ""

    def test_default_threshold_when_unset(self, monkeypatch):
        _emoji, minimum = self._settings(monkeypatch, {"message_effects": True})
        assert minimum == 60.0

    def test_other_platforms_never(self, monkeypatch):
        source = MagicMock()
        source.platform = Platform.DISCORD
        assert stream_config.completion_effect_settings(source) == ("", 60.0)
