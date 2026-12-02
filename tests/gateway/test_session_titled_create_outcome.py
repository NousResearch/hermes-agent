"""A titled ``session.create`` says whether it minted the session or reused one (#185).

``chat -c <title> --create-if-missing`` resolves-or-creates through the owner. The caller must know
which happened to decide whether the policy it sent is the session's own (created) or must match
the frozen one (reused). The answer is an explicit field, never inferred from the transcript: a
reused session can have no messages yet.

Real: SessionStore/SessionAuthority/AuthorityConnection and the owner's ``session.create``.
"""
import asyncio
import json

import pytest

from gateway.session_persistence import authority_persistence
from persistence.conversation.sessions import SessionQuery, SessionWindow
from tests.gateway.test_follow_profile_followups import _profile
from tests.gateway.test_session_follow_profile_config import _owner


pytestmark = pytest.mark.usefixtures('authority_cwd_in_tmp')  # symbolic profile ids are relative homes


def titled_ids(authority, title):
    """Ids of every session (hidden ones too) carrying ``title``."""
    rows = authority_persistence(authority).sessions.list_sessions(
        SessionQuery(include_hidden=True), SessionWindow(limit=50))
    return [entry.session.session_id for entry in rows if entry.session.title == title]


@pytest.fixture
def home():
    from hermes_constants import get_hermes_home
    profile = get_hermes_home()
    profile.mkdir(parents=True, exist_ok=True)
    _profile(profile, 'a-model', 1, 'a-key')
    return profile


async def _titled(owner, home, request_id, title, **policy):
    response = await owner.dispatch({'id': request_id, 'method': 'session.create', 'params': dict(
        request_id=request_id, source='cli', cwd=str(home), title=title, **policy)})
    assert 'result' in response, response
    return response['result']


@pytest.mark.asyncio
async def test_titled_create_reports_created_then_reused_with_an_empty_transcript(home):
    store, _runner, _authority, owner = _owner(home)
    try:
        first = await _titled(owner, home, 'r1', 'Thread', max_turns=7)
        again = await _titled(owner, home, 'r2', 'Thread', max_turns=7)
        assert first['created'] is True
        assert again['created'] is False
        assert again['session_id'] == first['session_id']
        assert first['messages'] == again['messages'] == []  # created is never read off the transcript
        assert again['info']['launch_request']['max_turns'] == 7  # the reuse answers the frozen policy
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_reuse_keeps_the_frozen_policy_and_writes_no_second_session(home):
    store, _runner, authority, owner = _owner(home)
    try:
        first = await _titled(owner, home, 'r1', 'Thread', max_turns=7)
        again = await _titled(owner, home, 'r2', 'Thread', max_turns=9)
        assert again['created'] is False
        assert again['info']['launch_request']['max_turns'] == 7
        assert titled_ids(authority, 'Thread') == [first['session_id']]
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_concurrent_creators_of_one_title_converge_on_one_created(home):
    store, _runner, _authority, owner = _owner(home)
    try:
        a, b = await asyncio.gather(_titled(owner, home, 'ra', 'Race', max_turns=3),
                                    _titled(owner, home, 'rb', 'Race', max_turns=3))
        assert a['session_id'] == b['session_id']
        assert sorted([a['created'], b['created']]) == [False, True]
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_bot_chat_and_other_titles_never_cross(home):
    """Bot Chat is the one title with special handling (hidden, follows the profile). A create under
    another title never lands on it, and a titled create of "Bot Chat" resolves to the same session."""
    store, _runner, authority, owner = _owner(home)
    try:
        bot = await _titled(owner, home, 'b1', 'Bot Chat', hidden=True)
        notes = await _titled(owner, home, 'b2', 'Notes')
        again = await _titled(owner, home, 'b3', 'Bot Chat', hidden=True)
        assert notes['created'] is True and notes['session_id'] != bot['session_id']
        assert (again['created'], again['session_id']) == (False, bot['session_id'])
        assert titled_ids(authority, 'Notes') == [notes['session_id']]
        assert titled_ids(authority, 'Bot Chat') == [bot['session_id']]
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_the_gateway_advertises_the_titled_outcome_capability(home):
    store, _runner, _authority, owner = _owner(home)
    try:
        response = await owner.dispatch({'id': 'd', 'method': 'runtime.describe', 'params': {}})
        assert 'titled-create-outcome-v1' in response['result']['capabilities']
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_launch_api_key_reaches_no_snapshot_and_no_file(home):
    """The key rides the create so the launch can use it, and is never durable: not in the created
    snapshot, not in the reused one, not in any file under the profile home."""
    secret = 'sk-titled-create-FAKE-7f3a9c1e'
    store, _runner, _authority, owner = _owner(home)
    try:
        first = await _titled(owner, home, 'k1', 'Secret', api_key=secret, max_turns=2)
        again = await _titled(owner, home, 'k2', 'Secret', api_key='sk-other-FAKE-1', max_turns=2)
        assert (first['created'], again['created']) == (True, False)
        assert secret not in json.dumps([first, again], default=str)
        assert 'api_key' not in first['info']['launch_request']
    finally:
        await owner.close()
        store.close_all_db_handles()
    leaks = [str(path) for path in home.rglob('*') if path.is_file() and secret.encode() in path.read_bytes()]
    assert leaks == []
