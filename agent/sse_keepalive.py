"""SSE decoder that ignores contentless keepalive frames.

The OpenAI Python SDK's ``SSEDecoder.decode`` treats a persistent ``last_event_id``
as pending event state: after any event carrying an ``id:`` field, a blank line that
closes a comment-only keepalive frame (``:\\n\\n``), an ``event: ping`` frame, or a
``retry:``/``id:``-only frame yields an event with ``data=""``. ``ServerSentEvent.json()``
then runs ``json.loads("")`` and raises ``JSONDecodeError: Expecting value: line 1
column 1 (char 0)``, aborting the stream.

Per the WHATWG HTML event-stream interpretation (SSE § "Interpreting an event
stream"), a blank line dispatches an event only when the data buffer is non-empty;
otherwise it resets the event type buffer and returns, while the last event ID
persists for reconnects. OpenAI-compatible gateways commonly emit comment keepalives
during long reasoning pauses, so the SDK's reading kills otherwise healthy streams
mid-turn (chat completions and Responses API alike).

Installed once per process from ``process_bootstrap._load_openai_cls`` so every
OpenAI/AsyncOpenAI client Hermes builds gets the spec-compliant decoder.
Remove once the SDK ships a fix (https://github.com/openai/openai-python/issues/2722).
"""

from __future__ import annotations

from typing import Any, Optional

_MARK = "_hermes_keepalive_safe_sse_decoder"
_DECODER_CLS: Optional[type] = None


def _decoder_cls() -> type:
    """Resolve the SDK ``SSEDecoder`` subclass lazily (keeps OpenAI import lazy)."""
    global _DECODER_CLS
    if _DECODER_CLS is None:
        from openai._streaming import SSEDecoder

        class KeepaliveSafeSSEDecoder(SSEDecoder):
            def decode(self, line: str) -> Any:
                # A blank line with an empty data buffer dispatches no event and only
                # resets the event-type/retry state; last_event_id stays for reconnects.
                if not line and not self._data:
                    self._event = None
                    self._retry = None
                    return None
                return super().decode(line)

        _DECODER_CLS = KeepaliveSafeSSEDecoder
    return _DECODER_CLS


def install_keepalive_safe_sse_decoder() -> None:
    """Patch the OpenAI SDK base client's SSE decoder factory once per process."""
    from openai import _base_client

    base_client = _base_client.BaseClient
    if getattr(base_client._make_sse_decoder, _MARK, False):
        return
    decoder_cls = _decoder_cls()

    def _make_sse_decoder(self: Any) -> Any:
        return decoder_cls()

    setattr(_make_sse_decoder, _MARK, True)
    base_client._make_sse_decoder = _make_sse_decoder  # type: ignore[method-assign]
