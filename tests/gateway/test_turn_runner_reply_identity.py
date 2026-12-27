"""The session authority stamps a turn's reply frames with the same wire identity as tui_gateway's ``_emit``.

A viewer upserts a re-sent delta or seal by ``turn_id``/``segment``/``offset`` instead of painting a second copy.
The cursor is minted at ``message.start`` (``_stamp_claim``) and advanced in ``publish_execution`` under the
event-stream lock that publishes the frame, so every publisher of the execution (``TurnRunner``, a managed
worker's deltas) shares the one cursor.
"""
from types import SimpleNamespace

from gateway.session_authority import SessionAuthority
from gateway.session_contract import SessionRef
from gateway.session_events import SessionEvents


def _authority():
    published = []
    stream = SessionEvents()
    stream.observers.add(lambda frame: published.append((frame['params']['type'], frame['params']['payload'])))
    live = SimpleNamespace(event_stream=stream)
    authority = SimpleNamespace(epoch=1, executing={}, sessions={'s': live}, _publish_pending=lambda ref: None)
    return authority, live, published


def _claim(authority, live, generation):
    SessionAuthority._stamp_claim(authority, SessionRef('p', 's'), live,
                                  {'generation': generation, 'admission_id': f'adm-{generation}', 'payload': {}})


def test_reply_frames_share_the_cursor_minted_at_message_start():
    authority, live, published = _authority()
    _claim(authority, live, 1)
    for event_type, payload in (('message.delta', {'text': 'a\U0001F440'}), ('message.delta', {'text': 'b'}),
                                ('message.interim', {'text': 'a\U0001F440b'}), ('message.delta', {'text': 'c'}),
                                ('message.delta', {'text': None}), ('tool.start', {'name': 'terminal'})):
        assert SessionAuthority.publish_execution(authority, 's', 1, event_type, payload)
    _claim(authority, live, 2)
    SessionAuthority.publish_execution(authority, 's', 2, 'message.delta', {'text': 'next'})

    stamps = [{k: p.get(k) for k in ('turn_id', 'segment', 'offset') if k in p} for _, p in published]
    first, second = stamps[0]['turn_id'], stamps[-1]['turn_id']
    assert stamps[:7] == [
        {'turn_id': first},
        {'turn_id': first, 'segment': 0, 'offset': 0},
        {'turn_id': first, 'segment': 0, 'offset': 3},  # the emoji is two UTF-16 code units
        {'turn_id': first, 'segment': 0},
        {'turn_id': first, 'segment': 1, 'offset': 0},
        {},  # a ``None`` boundary carries no text to dedupe
        {},  # not a reply frame: unchanged
    ]
    assert stamps[7] == {'turn_id': second} and stamps[8] == {'turn_id': second, 'segment': 0, 'offset': 0}
    assert second != first


def test_a_stale_generation_neither_publishes_nor_advances_the_cursor():
    authority, live, published = _authority()
    _claim(authority, live, 1)
    assert not SessionAuthority.publish_execution(authority, 's', 0, 'message.delta', {'text': 'late'})
    SessionAuthority.publish_execution(authority, 's', 1, 'message.delta', {'text': 'x'})
    assert len(published) == 2 and published[-1][1]['offset'] == 0
