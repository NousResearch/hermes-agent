"""Stream-consumer config for a gateway turn: cursor/transport policy plus the turn-final
message-effect settings.

Extracted from ``gateway/run_turn.py`` (the file is at its size ratchet); ``GatewayTurnMixin``
delegates here. ``gateway.run`` internals are imported lazily (import cycle), as everywhere else.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from gateway.config import Platform
from gateway.session import SessionSource


def build_stream_consumer_config(
    source: SessionSource, scfg: Any, adapter: Any, *, on_missing_cursor: str,
) -> tuple[Any, Optional[Callable[[], None]]]:
    """Build the shared ``StreamConsumerConfig`` and optional Telegram pause-typing closure.
    For non-editing adapters ``on_missing_cursor="fallback"`` streams with an empty cursor;
    ``"raise"`` raises ``RuntimeError`` so the caller skips streaming entirely."""
    from gateway.stream_consumer import StreamConsumerConfig
    _pause_typing_before_finalize = None
    if source.platform == Platform.TELEGRAM and hasattr(adapter, "pause_typing_for_chat"):
        def _pause_typing_before_finalize(_adapter=adapter, _chat_id=source.chat_id) -> None:
            _adapter.pause_typing_for_chat(_chat_id)
    # Non-editing platforms (QQ, WeChat) skip streaming — the partial first message could never
    # be updated — unless they have a native-streaming transport (WeCom msgtype "stream").
    _adapter_supports_edit = getattr(adapter, "SUPPORTS_MESSAGE_EDITING", True)
    _adapter_supports_native_stream = bool(getattr(adapter, "SUPPORTS_NATIVE_STREAMING", False))
    if not _adapter_supports_edit and not _adapter_supports_native_stream and on_missing_cursor == "raise":
        raise RuntimeError("skip streaming for non-editable platform")
    _effective_cursor = scfg.cursor if _adapter_supports_edit else ""
    # Some Matrix clients render the cursor as tofu: stream text, no cursor.
    if source.platform == Platform.MATRIX:
        _effective_cursor = ""
    # Fresh-final applies to Telegram only: other platforms either edit in place cheaply (Discord,
    # Slack) or don't have the timestamp-on-edit / edit-timestamp-stays-stale problem.
    # (Ported from openclaw/openclaw#72038.)
    _fresh_final_secs = (
        float(getattr(scfg, "fresh_final_after_seconds", 0.0) or 0.0)
        if source.platform == Platform.TELEGRAM else 0.0
    )
    _message_effect, _message_effect_min = completion_effect_settings(source)
    _consumer_cfg = StreamConsumerConfig(
        edit_interval=scfg.edit_interval, buffer_threshold=scfg.buffer_threshold,
        cursor=_effective_cursor,
        fresh_final_after_seconds=_fresh_final_secs, transport=scfg.transport or "edit",
        chat_type=getattr(source, "chat_type", "") or "",
        message_effect=_message_effect, message_effect_min_seconds=_message_effect_min,
    )
    return _consumer_cfg, _pause_typing_before_finalize


def completion_effect_settings(source: SessionSource) -> tuple[str, float]:
    """``(emoji_name, min_turn_seconds)`` for the turn-final message effect.

    Telegram is the only platform that attaches Bot API effects; everything else (and an
    opt-out config) returns ``("", 60.0)``. The config is read once per turn here instead of
    inside the consumer so the stream consumer stays platform-agnostic."""
    if source.platform != Platform.TELEGRAM:
        return "", 60.0
    from gateway.display_config import resolve_display_setting
    from gateway.run import _load_gateway_config, _platform_config_key
    user_config = _load_gateway_config()
    platform_key = _platform_config_key(source.platform)
    if not bool(resolve_display_setting(user_config, platform_key, "message_effects", False)):
        return "", 60.0
    emoji = str(resolve_display_setting(user_config, platform_key, "message_effect", "🎉") or "")
    minimum = float(resolve_display_setting(user_config, platform_key, "message_effect_min_seconds", 60) or 0)
    return emoji, minimum
