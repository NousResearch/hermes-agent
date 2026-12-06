"""Feishu topic sends: the create API rejects ``receive_id_type=thread_id`` (99992402).

Regression: with no ``reply_to`` inside a topic the adapter used to call ``message.create`` with
the thread id as ``receive_id``/``receive_id_type``. Feishu answers ``99992402 field validation
failed`` and the whole reply is dropped, so a topic thread goes silent. The adapter now replies to
the last message in the thread (staying in the topic) and falls back to a plain ``chat_id`` create
when that lookup or the reply fails — a reply outside the topic beats no reply at all.
"""

import asyncio
from types import SimpleNamespace

from plugins.platforms.feishu.adapter import FeishuAdapter

_THREAD = "omt_thread_1"
_CHAT = "oc_chat_1"


def _adapter(*, last_in_thread=None, reply_raises=False):
    """Minimal adapter double: only what ``_send_raw_message`` touches."""
    adapter = object.__new__(FeishuAdapter)
    calls = []

    def _reply(request):
        if reply_raises:
            raise RuntimeError("reply failed")
        calls.append(("reply", request))

    def _create(request):
        calls.append(("create", request))

    adapter._client = SimpleNamespace(
        im=SimpleNamespace(v1=SimpleNamespace(message=SimpleNamespace(reply=_reply, create=_create)))
    )

    async def _run_blocking(func, request):
        return func(request)

    async def _fetch_last(thread_id):
        return last_in_thread

    adapter._run_blocking = _run_blocking
    adapter._fetch_last_message_in_thread = _fetch_last
    adapter._build_reply_message_body = lambda **kw: ("reply-body", kw)
    adapter._build_reply_message_request = lambda target, body: ("reply-req", target, body)
    adapter._build_create_message_body = lambda **kw: ("create-body", kw)
    adapter._build_create_message_request = lambda kind, body: ("create-req", kind, body)
    return adapter, calls


def _send(adapter):
    return asyncio.run(adapter._send_raw_message(
        chat_id=_CHAT, msg_type="text", payload="{}", reply_to=None, metadata={"thread_id": _THREAD},
    ))


def test_thread_send_replies_to_last_message_in_topic():
    adapter, calls = _adapter(last_in_thread="om_last_msg")
    _send(adapter)
    assert [kind for kind, _ in calls] == ["reply"]
    _, request = calls[0]
    assert request[0] == "reply-req" and request[1] == "om_last_msg"
    body_kwargs = request[2][1]
    assert body_kwargs["reply_in_thread"] is True
    assert body_kwargs["content"] == "{}"


def test_thread_send_falls_back_to_chat_create_when_lookup_empty():
    adapter, calls = _adapter(last_in_thread=None)
    _send(adapter)
    assert [kind for kind, _ in calls] == ["create"]
    _, request = calls[0]
    assert request[0] == "create-req" and request[1] == "chat_id"
    assert request[2][1]["receive_id"] == _CHAT


def test_thread_send_falls_back_to_chat_create_when_reply_fails():
    adapter, calls = _adapter(last_in_thread="om_last_msg", reply_raises=True)
    _send(adapter)
    assert [kind for kind, _ in calls] == ["create"]
    _, request = calls[0]
    assert request[1] == "chat_id"
    assert request[2][1]["receive_id"] == _CHAT
