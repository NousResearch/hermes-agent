"""A Slack group DM (channel_type mpim) keys as "dm" but is shared (#170792)."""

from gateway.config import Platform
from gateway.session import SessionSource, is_shared_multi_user_session, label_shared_sender


def _mpim(**kw):
    return SessionSource(platform=Platform.SLACK, chat_id="G1", chat_type="dm",
                         user_id="U1", user_name="Ana", shared_session=True, **kw)


def test_shared_group_dm_is_shared_multi_user():
    assert is_shared_multi_user_session(_mpim()) is True


def test_shared_group_dm_gets_sender_label():
    assert label_shared_sender(_mpim(), "hello").endswith("hello")
    assert "Ana" in label_shared_sender(_mpim(), "hello")


def test_plain_dm_is_still_not_shared():
    src = SessionSource(platform=Platform.SLACK, chat_id="D1", chat_type="dm", user_id="U1")
    assert is_shared_multi_user_session(src) is False
    assert label_shared_sender(src, "hello") == "hello"
