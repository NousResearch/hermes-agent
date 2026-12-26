"""Tests that native-stream frames forward routing metadata (thread_id) to send_stream_frame."""
from __future__ import annotations

import asyncio
from types import MethodType, SimpleNamespace

from gateway.stream_consumer_transport import StreamTransportMixin


class _Consumer(StreamTransportMixin):
    pass


def _bind_consumer(adapter, metadata, initial_reply_to='["completion","proc_x",1.0]'):
    c = _Consumer()
    c.adapter = adapter
    c.chat_id = "oc_topic_group"
    c.metadata = metadata
    c._initial_reply_to_id = initial_reply_to
    c._turn_id = "turn_test_1"
    return c


def test_native_seed_and_frame_forward_thread_id_metadata():
    calls = []

    class _Adapter:
        async def send_stream_frame(self, text, *, finalize=False, chat_id=None, reply_to=None, turn_id=None, **kw):
            calls.append((text, finalize, chat_id, reply_to, turn_id, kw))
            return True

    md = {"thread_id": "om_topic_root_anchor_1", "reply_to_message_id": '["completion","proc_x",1.0]'}
    c = _bind_consumer(_Adapter(), md)
    assert asyncio.run(c._try_seed_frame("seed failed")) is True
    assert asyncio.run(c._send_frame("hello world", finalize=False)) is True

    assert len(calls) == 2
    assert calls[0][5].get("metadata") == md, f"seed frame dropped metadata: {calls[0]}"
    assert calls[1][5].get("metadata") == md, f"stream frame dropped metadata: {calls[1]}"


def test_native_seed_and_frame_safe_for_adapter_without_metadata_param():
    calls = []

    class _StrictAdapter:
        async def send_stream_frame(self, text, *, finalize=False, chat_id=None, reply_to=None, turn_id=None):
            calls.append((text, finalize))
            return True

    c = _bind_consumer(_StrictAdapter(), {"thread_id": "om_root_2"})
    assert asyncio.run(c._try_seed_frame("seed failed")) is True
    assert asyncio.run(c._send_frame("body", finalize=True)) is True
    assert len(calls) == 2 and calls[1] == ("body", True)


def test_native_seed_and_frame_omit_empty_metadata():
    calls = []

    class _Adapter:
        async def send_stream_frame(self, text, *, finalize=False, chat_id=None, reply_to=None, turn_id=None, **kw):
            calls.append(kw)
            return True

    c = _bind_consumer(_Adapter(), None)
    assert asyncio.run(c._try_seed_frame("seed failed")) is True
    assert asyncio.run(c._send_frame("body", finalize=False)) is True
    assert "metadata" not in calls[0] and "metadata" not in calls[1]
