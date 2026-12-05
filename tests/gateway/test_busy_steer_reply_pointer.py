"""Regression test for #162109: busy steer keeps [Replying to] pointer."""

from contextlib import nullcontext
from types import SimpleNamespace

from gateway.config import Platform
from gateway.platforms.base import MessageEvent
from gateway.run_busy import GatewayBusySessionMixin
from gateway.session import SessionSource


def test_steer_text_with_origin_prepends_reply_pointer():
    runner = GatewayBusySessionMixin.__new__(GatewayBusySessionMixin)
    runner.config = SimpleNamespace(group_sessions_per_user=True, thread_sessions_per_user=False)
    runner._profile_scope_for_source = lambda _src: nullcontext()

    src = SessionSource(platform=Platform.TELEGRAM, chat_id="123", chat_type="dm", user_id="u1")
    ev = MessageEvent(
        text="yes, do that",
        source=src,
        reply_to_text="Deploy to staging?",
        reply_to_message_id="m42",
        reply_to_is_own_message=True,
    )
    out = runner._steer_text_with_origin(ev.text, ev)
    assert '[Replying to your previous message: "Deploy to staging?"]' in out
    assert "yes, do that" in out
