"""A background notification can only originate in one identifiable native private turn."""
from contextvars import Context
from unittest.mock import patch

import pytest

from gateway.platforms.plugin_delivery import capture_private_origin
from gateway.session_context import clear_session_vars, set_session_vars


@pytest.mark.parametrize("changes", [
    {"chat_type": "group"}, {"chat_id": "-123"}, {"platform": "ntfy"},
    {"platform": "whatsapp", "chat_id": "123@g.us"}, {"platform": "whatsapp", "chat_id": "status@broadcast"},
    {"actor_id": ""}, {"actor_id": "different"}, {"session_id": "different"}, {"async_delivery": False},
])
def test_capture_refuses_unbound_shared_or_stateless_turn(changes):
    fields = {"platform": "telegram", "chat_id": "123", "chat_type": "dm", "user_id": "123",
              "session_key": "agent:main:telegram:dm:123", "session_id": "request"}
    tokens = set_session_vars(**{**fields, **changes})
    try:
        assert capture_private_origin("request") is None
    finally:
        clear_session_vars(tokens)


def test_capture_never_uses_process_session_identity():
    with patch.dict("os.environ", {"HERMES_SESSION_KEY": "agent:main:telegram:dm:123",
                                   "HERMES_SESSION_ID": "request", "HERMES_SESSION_PLATFORM": "telegram"}):
        assert Context().run(capture_private_origin, "request") is None
