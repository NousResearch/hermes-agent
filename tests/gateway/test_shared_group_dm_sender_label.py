"""A Slack group DM (channel_type mpim) keys as "dm" but is shared (#170792)."""

from gateway.config import Platform
from gateway.session import (
    SessionContext,
    SessionSource,
    build_session_context_prompt,
    is_shared_multi_user_session,
    label_shared_sender,
)


def _mpim(user_name="Ana", user_id="U1"):
    return SessionSource(platform=Platform.SLACK, chat_id="G1", chat_name="Team group",
                         chat_type="dm", user_id=user_id, user_name=user_name,
                         shared_session=True)


def _context(src):
    return SessionContext(source=src, connected_platforms=[Platform.SLACK], home_channels={},
                          shared_multi_user_session=is_shared_multi_user_session(src))


def test_shared_group_dm_is_shared_multi_user():
    assert is_shared_multi_user_session(_mpim()) is True


def test_shared_group_dm_sender_label_contract():
    assert label_shared_sender(_mpim(), "hello") == "[Ana | Slack user <@U1>] hello"


def test_session_prompt_source_is_stable_across_senders():
    ana = build_session_context_prompt(_context(_mpim("Ana", "U1")))
    bob = build_session_context_prompt(_context(_mpim("Bob", "U2")))
    assert "Multi-user session" in ana and "Multi-user session" in bob
    source_lines = lambda text: [ln for ln in text.splitlines() if ln.startswith("**Source:**")]
    assert source_lines(ana) == source_lines(bob)
    assert "DM with" not in ana and "DM with" not in bob


def test_matrix_shared_dm_is_labelled_and_private_dm_is_not():
    matrix = SessionSource(platform=Platform.MATRIX, chat_id="!room:example", chat_type="dm",
                           user_id="@ana:example", user_name="Ana", shared_session=True)
    assert is_shared_multi_user_session(matrix) is True
    private = SessionSource(platform=Platform.MATRIX, chat_id="!dm:example", chat_type="dm",
                            user_id="@ana:example", user_name="Ana")
    assert is_shared_multi_user_session(private) is False
    assert label_shared_sender(private, "hello") == "hello"


def test_plain_dm_is_still_not_shared():
    src = SessionSource(platform=Platform.SLACK, chat_id="D1", chat_type="dm", user_id="U1")
    assert is_shared_multi_user_session(src) is False
    assert label_shared_sender(src, "hello") == "hello"
    assert "DM with" in build_session_context_prompt(_context(src))


def test_shared_group_dm_mid_turn_steer_carries_the_same_sender_label():
    from gateway.config import GatewayConfig
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner

    src = _mpim("Ana", "U1")
    event = MessageEvent(text="request", source=src, message_id="m1")
    runner = GatewayRunner(config=GatewayConfig())
    rendered = runner._steer_text_with_origin(event.text, event)
    assert rendered.endswith("\n\n[Ana | Slack user <@U1>] request")
