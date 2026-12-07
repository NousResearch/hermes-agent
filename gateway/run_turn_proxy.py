"""Proxy-path stream wiring: forward a turn's stream to a remote API server.

``run_turn.py`` is already over its size cap, so the proxy path's stream
consumer lives in its own mixin; ``GatewayTurnMixin`` inherits it through the MRO.
"""

from __future__ import annotations

import logging
from typing import Any

from gateway.session import SessionSource

logger = logging.getLogger("gateway.run")


class GatewayTurnProxyMixin:
    @staticmethod
    def _proxy_error_result(text: str) -> dict[str, Any]:
        return {"final_response": text, "messages": [], "api_calls": 0, "tools": []}

    def _proxy_stream_consumer(self, source: SessionSource, event_message_id, _thread_metadata, _run_still_current):
        """Platform stream consumer for the proxy path when streaming is enabled, else ``None``."""
        from gateway.run import _load_gateway_config, _platform_config_key
        from gateway.run_config_loaders import streaming_config_for_source
        _scfg = streaming_config_for_source(self, source)
        # #60671 — streaming TTS consumer is created on the outer event-loop thread before run_sync
        # launches.  run_sync only reads it via ``streaming_tts_consumer_holder[0]`` for delta callback
        # wiring.
        # Global master switch first: skips the config.yaml re-read on the default (off) path.
        if not _scfg.globally_enabled:
            return None
        from gateway.display_config import resolve_display_setting
        _plat_streaming = resolve_display_setting(_load_gateway_config(), _platform_config_key(source.platform), "streaming")
        if not _scfg.enabled_for(_plat_streaming):
            return None
        try:
            from gateway.stream_consumer import GatewayStreamConsumer
            _adapter = self._delivery_adapter_for(source)  # ty: ignore[missing-attribute]  # GatewayTurnMixin
            if not _adapter:
                return None
            _consumer_cfg, _pause_typing_before_finalize = self._build_stream_consumer_config(  # ty: ignore[missing-attribute]  # GatewayTurnMixin
                source, _scfg, _adapter, on_missing_cursor="fallback",
            )
            return GatewayStreamConsumer(
                adapter=_adapter, chat_id=source.chat_id, config=_consumer_cfg,
                metadata=_thread_metadata, on_before_finalize=_pause_typing_before_finalize,
                initial_reply_to_id=event_message_id, run_still_current=_run_still_current,
                # A turn can outlive the adapter it started on: a gateway reconnect
                # swaps in a NEW adapter and disconnects the old one, so a fixed
                # reference keeps sending to a dead transport and the final answer is
                # lost. Resolve the live adapter on every send.
                adapter_resolver=(lambda: self._delivery_adapter_for(source)),  # ty: ignore[missing-attribute]  # GatewayTurnMixin
            )
        except Exception:
            logger.debug("Proxy: could not set up stream consumer", exc_info=True)
            return None
