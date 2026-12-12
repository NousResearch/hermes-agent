"""Regression tests for #167937: transformed final delivery on native-streaming adapters.

When ``transform_llm_output`` rewrites ``final_response``, ``TurnRunner._finish_stream_consumer``
already forwards that transformed text to ``stream_consumer.finish(_final_for_stream)``.
For native-streaming adapters (``SUPPORTS_NATIVE_STREAMING = True``), ``send_stream_frame``
returns ``bool`` and leaves ``stream_consumer.message_id`` as ``None``.
``_run_agent_mark_streamed_delivery`` must suppress the normal final send whenever the stream
consumer explicitly confirms ``delivered_final_matches(_final) is True`` — and must still
refuse suppression when ``delivered_final_matches`` returns ``False`` or ``None``.
"""

from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from gateway.turn_context import TurnContext
from tests.gateway.test_run_progress_topics import (
    ProgressCaptureAdapter,
    TransformedStreamAgent,
    _run_with_agent,
)


class NativeStreamingCaptureAdapter(ProgressCaptureAdapter):
    """Native-streaming adapter whose ``send_stream_frame`` returns ``bool`` (no ``message_id``)."""

    SUPPORTS_NATIVE_STREAMING = True
    SUPPORTS_MESSAGE_EDITING = False

    def __init__(self, platform=Platform.TELEGRAM):
        super().__init__(platform=platform)
        self.frames = []

    def supports_native_streaming(self, chat_type=None, metadata=None) -> bool:
        return True

    async def send_stream_frame(
        self, text: str, *, finalize: bool = False, chat_id=None, reply_to=None, **kwargs
    ) -> bool:
        self.frames.append(
            {
                "text": text,
                "finalize": finalize,
                "chat_id": chat_id,
                "reply_to": reply_to,
            }
        )
        return True


@pytest.mark.asyncio
async def test_native_stream_transformed_final_marks_already_sent(monkeypatch, tmp_path):
    """A native-streaming finalize carrying the transformed final must mark ``already_sent=True``."""
    adapter, result = await _run_with_agent(
        monkeypatch,
        tmp_path,
        TransformedStreamAgent,
        session_id="sess-native-transformed",
        config_data={
            "display": {"tool_progress": "off", "interim_assistant_messages": False},
            "streaming": {"enabled": True, "edit_interval": 0.01, "buffer_threshold": 1},
        },
        platform=Platform.TELEGRAM,
        chat_id="-1001",
        chat_type="dm",
        thread_id=None,
        adapter_cls=NativeStreamingCaptureAdapter,
    )

    final_frames = [frame for frame in adapter.frames if frame["finalize"]]
    assert final_frames, f"expected a finalize native frame, got: {adapter.frames!r}"
    assert "[plugin appended this]" in final_frames[-1]["text"]
    assert result.get("already_sent") is True
    assert adapter.sent == []
    assert adapter.edits == []


@pytest.mark.asyncio
@pytest.mark.parametrize("match_result", [False, None])
async def test_transformed_final_not_suppressed_without_exact_delivered_match(match_result):
    """A transformed response must not be suppressed when delivery only matched pre-transform text or is unrecorded."""
    runner = object.__new__(GatewayRunner)
    consumer = SimpleNamespace(
        message_id=None,
        adapter=None,
        final_response_sent=True,
        final_content_delivered=True,
        delivery_uncertain=False,
        stream_deltas_enabled=True,
        delivered_final_matches=lambda _final: match_result,
    )
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="-1001", chat_type="dm")
    turn_ctx = TurnContext(source=source, session_key="agent:main:telegram:dm:-1001")
    turn_ctx.stream_consumer_holder[0] = consumer
    response = {
        "final_response": "original answer\n\n[plugin appended this]",
        "response_previewed": True,
        "response_transformed": True,
    }

    await runner._run_agent_mark_streamed_delivery(response, turn_ctx)

    assert response.get("already_sent") is not True
