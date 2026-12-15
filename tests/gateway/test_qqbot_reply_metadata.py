"""Verify QQBot reply_to_message_id and user_id forwarding in core thread metadata."""

from types import SimpleNamespace


def test_base_thread_metadata_forwards_qqbot_reply_anchor_and_user():
    from gateway.platforms.base import _thread_metadata_for_source

    source = SimpleNamespace(platform="qqbot", thread_id=None, user_id="MEMBER_OPENID_1")
    meta = _thread_metadata_for_source(source, reply_to_message_id="MSG_PASSIVE_1")
    assert meta == {
        "reply_to_message_id": "MSG_PASSIVE_1",
        "user_id": "MEMBER_OPENID_1",
    }

    # Proactive sends (no reply anchor) and blank anchors must stay anchorless.
    assert _thread_metadata_for_source(source, reply_to_message_id=None) is None
    assert _thread_metadata_for_source(source, reply_to_message_id="   ") is None

    # Non-qqbot platforms remain unaffected.
    other = SimpleNamespace(platform="discord", thread_id=None, user_id="U1")
    assert _thread_metadata_for_source(other, reply_to_message_id="MSG_OTHER") is None


def test_runner_thread_metadata_forwards_qqbot_reply_anchor_and_user():
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    source = SimpleNamespace(
        platform="qqbot", chat_id="GROUP_1", thread_id=None,
        chat_type="group", user_id="MEMBER_OPENID_2", message_id="MSG_RAW",
    )
    meta = runner._thread_metadata_for_source(source, reply_to_message_id="MSG_PASSIVE_2")
    assert meta == {
        "reply_to_message_id": "MSG_PASSIVE_2",
        "user_id": "MEMBER_OPENID_2",
    }

    # Explicit None or blank reply_to_message_id must not fabricate reply_to_message_id from source.message_id.
    assert runner._thread_metadata_for_source(source, reply_to_message_id=None) is None
    assert runner._thread_metadata_for_source(source, reply_to_message_id="   ") is None

    # Non-qqbot platforms without threads remain unaffected.
    other = SimpleNamespace(
        platform="discord", chat_id="CHAN_1", thread_id=None,
        chat_type="group", user_id="U2", message_id="MSG_RAW",
    )
    assert runner._thread_metadata_for_source(other, reply_to_message_id="MSG_OTHER") is None
