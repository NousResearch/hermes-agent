"""Reasoning blocks must never reach the chat through the queued lane.

The queued fallback sends its text directly instead of going through the stream's final-send
sanitizer, so it has to strip ``<think>`` blocks itself. Without that, a model that emits its
reasoning inline leaks the whole trace as the visible answer.
"""

import pytest


class _StubAdapter:
    """Minimal stand-in: the helper only calls ``extract_media``."""

    name = "stub"

    def extract_media(self, response):
        return "", response


@pytest.fixture()
def helper():
    from gateway.run import _prepare_queued_response_text_for_direct_send

    return _prepare_queued_response_text_for_direct_send


def test_closed_think_block_is_stripped(helper):
    raw = "<think>the user seems confused</think>The answer is 42."
    assert helper(raw, _StubAdapter()) == "The answer is 42."


def test_unterminated_think_block_at_boundary_is_stripped(helper):
    raw = "<think>I should check the file first\nThe answer is 42."
    # An unterminated block at a boundary takes everything after it with it.
    out = helper(raw, _StubAdapter())
    assert "<think>" not in out
    assert "the user seems confused" not in out


def test_plain_text_passes_through_unchanged(helper):
    assert helper("Just an answer.", _StubAdapter()) == "Just an answer."


def test_media_tags_still_stripped(helper):
    raw = 'Look at this <think>internal</think>MEDIA:/tmp/x.png'
    out = helper(raw, _StubAdapter())
    assert "<think>" not in out
    assert out == "Look at this"


def test_empty_after_stripping_returns_empty_string(helper):
    assert helper("<think>only reasoning here</think>", _StubAdapter()) == ""


def test_whitespace_is_trimmed(helper):
    assert helper("  <think>x</think>\n  answer  \n", _StubAdapter()) == "answer"
