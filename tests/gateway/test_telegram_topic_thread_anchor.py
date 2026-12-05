"""DM topics (and forum topics) thread every message under the topic's root message.

That root is a service message with no body, so it is threading, not a quote. Reporting
it as a reply made every turn inside a topic carry a phantom "the user replied to a
message whose text could not be recovered" note — the agent was told to ask which message
the user meant when the user had replied to nothing (#163653).
"""

from types import SimpleNamespace

from gateway.config import PlatformConfig
from gateway.platforms.event import MessageType
from plugins.platforms.telegram.adapter import TelegramAdapter


def _make_adapter() -> TelegramAdapter:
    return TelegramAdapter(PlatformConfig(enabled=True, token="***", extra={}))


def _message(reply_to_message, thread_id: int | None = 488139, text: str = "سلام", chat_type: str = "private"):
    return SimpleNamespace(
        chat=SimpleNamespace(id=111, type=chat_type, title=None, full_name="Alice",
                             is_forum=(chat_type == "supergroup")),
        from_user=SimpleNamespace(id=42, full_name="Alice", is_bot=False),
        text=text,
        caption=None,
        message_thread_id=thread_id,
        message_id=1001,
        reply_to_message=reply_to_message,
        quote=None,
        date=None,
        forum_topic_created=None,
        is_topic_message=thread_id is not None,
    )


def _event(message):
    return _make_adapter()._build_message_event(message, MessageType.TEXT)


def test_dm_topic_root_service_message_is_not_a_quote():
    root = SimpleNamespace(message_id=249, text=None, caption=None,
                           forum_topic_created=SimpleNamespace(name="New topic"))
    event = _event(_message(root))
    assert event.reply_to_message_id is None
    assert event.reply_to_text is None


def test_bodyless_topic_anchor_is_not_a_quote_even_without_the_service_payload():
    """Telegram may echo only id/date for the topic root; a bodyless target is still not a quote."""
    root = SimpleNamespace(message_id=249, text=None, caption=None)
    event = _event(_message(root))
    assert event.reply_to_message_id is None
    assert event.reply_to_text is None


def test_real_quote_in_a_topic_is_kept():
    quoted = SimpleNamespace(message_id=58, text="Draining 1 active agent before restart")
    event = _event(_message(quoted))
    assert event.reply_to_message_id == "58"
    assert event.reply_to_text == "Draining 1 active agent before restart"


def test_reply_to_a_topic_opening_post_that_has_text_is_kept():
    opening = SimpleNamespace(message_id=77, text="شروع تاپیک")
    event = _event(_message(opening, thread_id=77))
    assert event.reply_to_message_id == "77"
    assert event.reply_to_text == "شروع تاپیک"


def test_bodyless_reply_outside_a_topic_still_reports_the_missing_quote():
    """A plain DM reply to a deleted/unindexed message keeps the id, so the note can fire."""
    ghost = SimpleNamespace(message_id=42, text=None, caption=None)
    event = _event(_message(ghost, thread_id=None, chat_type="private"))
    assert event.reply_to_message_id == "42"
    assert event.reply_to_text is None