"""Real plugin injection -> admission -> AIAgent -> typed live frame -> stored row."""
import json
import sqlite3

import pytest

from tests.gateway.test_plugin_keyless_inject import keyless_gateway, noted, landed_once
from tests.gateway.test_cli_plugin_command_in_gateway import _Wire
from tests.waiting import wait_until


@pytest.mark.platforms('linux')
def test_notification_provenance_precedes_reply_on_the_real_canonical_wire(tmp_path):
    with keyless_gateway(tmp_path) as (desc, home, work, log, peer):
        wire = _Wire(home, desc)
        try:
            sid = wire.call('session.create', request_id='typed-input', source='tui',
                            toolsets=[], cwd=str(work))['session_id']
            wire.call('session.resume', session_id=sid)
            wire.call('slash.exec', session_id=sid, command='/inj NOTICE_INPUT')
            assert noted(log, 'command', 'NOTICE_INPUT')
            assert landed_once(home, peer, 'NOTICE_INPUT') == sid
            snapshot = wait_until(lambda: _complete(wire, sid), timeout=20, what='notification completion')
            events = snapshot['events']
            projections = [(i, e) for i, e in enumerate(events) if e.get('payload', {}).get('input_row')]
            assert projections, 'the common prologue must publish structured provenance on the live wire'
            i, frame = projections[0]
            assert frame['payload']['input_row'] == {
                'role': 'user', 'display_kind': 'internal_notification', 'completion_admission': False}
            assert frame.get('execution_generation') is not None
            reply_frames = [(n, e) for n, e in enumerate(events) if e['type'] in ('message.delta', 'message.complete')
                            and e.get('payload', {}).get('text')]
            assert reply_frames and all(n > i for n, _ in reply_frames)
            assert all(e.get('admission_id') == frame['admission_id'] for _, e in reply_frames)
            with sqlite3.connect(home / 'state.db') as db:
                row, = db.execute("SELECT role, display_kind FROM messages WHERE session_id=? AND content=?",
                                  (sid, 'NOTICE_INPUT')).fetchall()
            assert row == ('user', 'internal_notification')
        finally:
            wire.close()


def _complete(wire, sid):
    snapshot = wire.call('session.events.since', session_id=sid, replay_epoch='', last_sequence=0)
    # First read gives the current epoch; replay with it to obtain the retained frames.
    snapshot = wire.call('session.events.since', session_id=sid, replay_epoch=snapshot['epoch'], last_sequence=0)
    return snapshot if any(e['type'] == 'message.complete' for e in snapshot['events']) else None
