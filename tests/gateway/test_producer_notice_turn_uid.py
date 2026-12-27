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
from gateway.session_authority import SessionAuthority
from gateway.session_events import SessionEvents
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


def _claimed_authority(generation=7, *, runtime_generation=None):
    """A real authority whose claim already minted this turn's ``message.start`` (``_stamp_claim``)."""
    starts = []
    stream = SessionEvents()
    stream.observers.add(lambda frame: starts.append(frame['params']['payload']))
    live = SimpleNamespace(event_stream=stream)
    authority = object.__new__(SessionAuthority)
    authority.epoch = 1
    authority.profile_id = 'p'
    authority.sessions = {'s': live}
    authority.executing = {}
    authority._publish_pending = lambda ref: None
    authority.logical_owner = lambda session_id: session_id
    authority.persistence = SimpleNamespace(sessions=SimpleNamespace(get=lambda _sid: SimpleNamespace(
        runtime_generation=generation if runtime_generation is None else runtime_generation)))
    authority._stamp_claim(SimpleNamespace(session_id='s'), live,
                           {'generation': generation, 'admission_id': 'adm', 'payload': {}})
    return authority, starts[0]['turn_id']


def _runner_for(authority, kind):
    ctx = TurnContext(session_id='s', session_key='key')
    ctx.persist_user_display_kind = kind
    return TurnRunner(SimpleNamespace(session_authority=authority), ctx)


def test_turn_runner_carries_the_claim_wire_identity_for_producer_notices():
    for kind in PRODUCER_NOTICE_DISPLAY_KINDS:
        authority, turn_id = _claimed_authority()
        runner = _runner_for(authority, kind)
        assert runner._approval_owner == (authority, 's', 7)
        assert runner._ctx.wire_turn_id == turn_id


def test_human_turn_carries_no_wire_identity():
    authority, _turn_id = _claimed_authority()
    assert _runner_for(authority, None)._ctx.wire_turn_id is None


def test_a_stale_claim_hands_over_no_wire_identity():
    authority, _turn_id = _claimed_authority(generation=8, runtime_generation=7)
    runner = _runner_for(authority, min(PRODUCER_NOTICE_DISPLAY_KINDS))
    assert runner._approval_owner[2] == 7
    assert runner._ctx.wire_turn_id is None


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
