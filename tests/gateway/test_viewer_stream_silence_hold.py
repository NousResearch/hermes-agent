"""A viewer's ``message.delta`` stream never carries a silence marker.

The gateway decides silence at the final send (``silence_allowed``): a machinery wake's bare
``[SILENT]`` is dropped, a human turn's is replaced with a notice. A Desktop or TUI viewer reads
the turn's execution stream, and the client keeps streamed text when ``message.complete`` is
empty, so the stream holds a reply back while it could still become a marker, as
``gateway.stream_consumer`` does for messaging adapters. Text that never becomes a marker is
released whole, at the latest at the segment boundary or the end of the turn.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.run_turn_runner import TurnRunner


def _turn(platform, published):
    turn = object.__new__(TurnRunner)
    turn._ctx = SimpleNamespace(
        source=SimpleNamespace(platform=platform, chat_id='chat'),
        mute_notification_reply=False, scheduled_heartbeat=False,
        streaming_tts_consumer_holder=[None], stream_consumer_holder=[None],
        interim_assistant_messages_enabled=False, user_config={},
        resolve_display_setting=lambda *a: None, _run_still_current=lambda: True,
        session_id='s',
    )
    turn._runner = SimpleNamespace(config=None, _delivery_adapter_for=lambda source: None)
    turn._approval_owner = (SimpleNamespace(sessions={}), 's', 1)
    turn._publish_execution = lambda kind, payload: published.append((kind, payload)) or True
    return turn


def _stream(platform, chunks, *, end_turn=True):
    published = []
    turn = _turn(platform, published)
    _consumer, delta_cb, _interim, _want = turn._setup_stream_consumer('cli')
    for chunk in chunks:
        delta_cb(chunk)  # a held delta counts as streamed: no _NoStreamConsumer, which would fail here
    if end_turn:
        turn._release_viewer_hold()
    return published


def _text(published):
    return ''.join(p['text'] for kind, p in published if kind == 'message.delta' and p['text'])


@pytest.mark.parametrize('platform', [Platform.LOCAL, Platform.TELEGRAM])
def test_bare_marker_never_reaches_the_viewer(platform):
    assert _stream(platform, ['[SIL', 'ENT]']) == []
    assert _stream(platform, ['NO_', 'REPLY']) == []


def test_closing_marker_is_cut_and_the_answer_kept():
    assert _text(_stream(Platform.LOCAL, ['Done.', '\n\n[SIL', 'ENT]'])) == 'Done.'


@pytest.mark.parametrize('chunks', [['NO', ' problem, here it is.'], ['Paris.', '\n\nNO', 'TE: done']])
def test_text_that_only_starts_like_a_marker_arrives_whole(chunks):
    assert _text(_stream(Platform.LOCAL, chunks)) == ''.join(chunks)


def test_a_held_tail_is_released_before_the_segment_boundary():
    """A tool call ends the segment: what was held is published first, then the boundary."""
    published = _stream(Platform.LOCAL, ['Checking.', '\n\nNO_RE', None], end_turn=False)
    assert _text(published) == 'Checking.\n\nNO_RE'
    assert published[-1] == ('message.delta', {'text': None})


def test_a_segment_that_was_only_a_marker_publishes_no_boundary():
    """Nothing reached the viewer, so there is no open reply box to close."""
    assert _stream(Platform.LOCAL, ['[SILENT]', None], end_turn=False) == []
