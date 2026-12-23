"""A background completion's durable user row carries the ``turn_id`` its ``message.start`` did.

Desktop hydrates the row from ``session.messages`` and, after a reconnect, may replay that
turn's ``message.start``. A stored card renders as ``row-<id>`` while a live card renders as
``uid-<turn_id>``, so without a shared identity the same completion paints twice. The persisted
row's ``message_uid`` is therefore the wire turn id, not a freshly minted uid.
"""
from types import SimpleNamespace

import pytest

from agent.turn_context import _stage_turn_user_message
from gateway.run_turn_runner import TurnRunner
from gateway.turn_context import TurnContext
from run_agent import AIAgent
from session_rules.display_kinds import PRODUCER_NOTICE_DISPLAY_KINDS
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle
from tui_gateway.stream_segments import TurnSegments, stamp_reply_frame


def _start_payload(segments):
    """The wire payload ``_stamp_claim`` / the TUI gateway publishes for a turn start."""
    return stamp_reply_frame(segments, 'message.start', {})


def _stage(agent, turn_uid, kind):
    return _stage_turn_user_message(
        agent, 'notice text', 'notice text', None, None, kind,
        {'display_text': 'Checks finished'}, turn_uid,
    )[0]


def _background_runner(live_segments, generation=7):
    stream = SimpleNamespace(turn_segments=live_segments, lock=None)
    authority = SimpleNamespace(sessions={'s': SimpleNamespace(event_stream=stream)})
    runner = TurnRunner(SimpleNamespace(), TurnContext(session_id='s', session_key='key'))
    runner._approval_owner = (authority, 's', generation)
    return runner


def test_turn_runner_reads_the_claim_wire_identity_for_producer_notices():
    segments = TurnSegments()
    payload = _start_payload(segments)

    for kind in PRODUCER_NOTICE_DISPLAY_KINDS:
        runner = _background_runner((7, segments))
        runner._ctx.persist_user_display_kind = kind
        assert runner._notice_wire_turn_id() == payload['turn_id']

    human = _background_runner((7, segments))
    assert human._ctx.persist_user_display_kind is None
    assert human._notice_wire_turn_id() is None
    stale = _background_runner((7, segments), generation=8)
    stale._ctx.persist_user_display_kind = 'process_complete'
    assert stale._notice_wire_turn_id() is None


@pytest.mark.parametrize('kind', sorted(PRODUCER_NOTICE_DISPLAY_KINDS))
def test_producer_notice_row_stages_the_wire_turn_id(kind):
    segments = TurnSegments()
    payload = _start_payload(segments)
    agent = SimpleNamespace(session_id='s', _pending_cli_user_message=None)

    user = _stage(agent, payload['turn_id'], kind)

    assert user['message_uid'] == payload['turn_id']
    assert agent._current_turn_message_uid == payload['turn_id']


def test_human_turn_still_mints_its_own_uid():
    agent = SimpleNamespace(session_id='s', _pending_cli_user_message=None)
    user = _stage(agent, None, None)

    assert isinstance(user.get('message_uid'), str) and user['message_uid']


def _flushing_agent(db, session_id):
    """Agent shell owning the real per-turn flush that writes the user row's ``message_uid``."""
    agent = SimpleNamespace(
        _session_db=db, persistence=db, _session_db_created=True, _persist_disabled=False, session_id=session_id,
        _session_persist_lock=None, _flushed_db_message_ids=set(), _flushed_db_message_session_id=None,
        _last_flushed_db_idx=0, _persist_user_message_idx=None, _persist_user_message_override=None,
        _persist_user_message_timestamp=None, _pending_cli_user_message=None,
        context_compressor=SimpleNamespace(compression_count=0))
    agent._ensure_db_session = lambda: None
    agent._flush_messages_to_session_db = AIAgent._flush_messages_to_session_db.__get__(agent, AIAgent)
    agent._flush_messages_to_session_db_unlocked = AIAgent._flush_messages_to_session_db_unlocked.__get__(agent, AIAgent)
    return agent


@pytest.mark.parametrize('kind', sorted(PRODUCER_NOTICE_DISPLAY_KINDS))
def test_persisted_producer_notice_row_matches_the_start_payload(tmp_path, kind):
    db = storage_handle(tmp_path)
    seed_session(db, 's', 'background notice')
    segments = TurnSegments()
    payload = _start_payload(segments)
    agent = _flushing_agent(db, 's')

    user = _stage(agent, payload['turn_id'], kind)
    agent._persist_user_message_idx = 0
    agent._flush_messages_to_session_db([user], [])

    [row] = transcript_rows(db, 's')
    assert row['role'] == 'user'
    assert row['message_uid'] == payload['turn_id']
    assert row['display_kind'] == kind
