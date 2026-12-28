"""``/ some words`` is a message for the model, on every Python surface that tells commands from prose."""
import pytest

from cli import _looks_like_slash_command
from gateway.platforms.event import MessageEvent


@pytest.mark.parametrize("text, is_command", [
    ("/ some text", False), ("/  some text", False), ("/\nsome text", False), ("/ /help", False),
    ("/", True), ("/  ", True), ("/typo", True), ("/typo words", True),
])
def test_only_a_slash_with_a_name_or_a_lone_slash_is_a_command(text, is_command):
    event = MessageEvent(text=text)
    assert _looks_like_slash_command(text) is is_command
    assert event.is_command() is is_command
    if not is_command:
        assert (event.get_command(), event.get_command_args()) == (None, text)
