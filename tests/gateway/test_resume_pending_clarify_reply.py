"""A waiting clarify reaches legacy clients through ``session.resume``'s ``pending_clarify`` key.

Hermes Mobile restores a question card from a top-level ``pending_clarify`` map and takes the id
from ``clarify_id`` / ``request_id``. The canonical ``prompts`` array is not read by it, so a
clarify asked while the app was detached (or before the chat was opened) was a question the app
never showed: the turn then waited out ``clarify_timeout`` unanswered. This file drives the real
``AuthorityConnection.resume`` reply, so the red run fails on the missing key, not on an import.
Regression for #139189.
"""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.session_contract import SessionRef
from gateway.session_events import SessionEvents
from gateway.session_controls import AuthorityConnection

SID = 's1'
CLARIFY = {'kind': 'clarify', 'prompt_id': 'q-17', 'execution_generation': 3,
           'question': 'Run on the fork or upstream?', 'choices': ['fork', 'upstream'],
           'multi_select': False, 'timeout_s': 600.0}


def _snapshot(prompts=()):
    ref = SessionRef('fixture', SID)
    return SimpleNamespace(
        subscription_id='sub', history=(), pending=(), prompts=tuple(prompts),
        replay_epoch='e', last_sequence=0,
        handle=SimpleNamespace(ref=ref, execution_state='running', authority_epoch=1, revision=1,
                               execution_generation=3))


def _connection(snapshot):
    authority = SimpleNamespace(
        profile_id='fixture', instance_id='one', events={},
        persistence=SimpleNamespace(
            sessions=SimpleNamespace(get=lambda sid: None),
            lineage=SimpleNamespace(tip=lambda sid: sid),
        ),
        sessions={SID: SimpleNamespace(source=SimpleNamespace(platform=None),
                                       route=f'agent:main:matrix:dm:{SID}',
                                       event_stream=SessionEvents())},
        authorize=lambda *a, **k: None,
        attach=AsyncMock(return_value=snapshot),
    )
    return AuthorityConnection(authority, object(),
                               {'user_id': 'owner', 'capabilities': [
                                   'session:create', 'session:read', 'session:control',
                                   'session:respond']})


@pytest.mark.asyncio
async def test_resume_republishes_a_waiting_clarify_in_the_legacy_map():
    result = await _connection(_snapshot([CLARIFY])).resume(SessionRef('fixture', SID), {})
    card = result.get('pending_clarify')
    assert card == {'clarify_id': 'q-17', 'request_id': 'q-17', 'session_id': SID,
                    'question': 'Run on the fork or upstream?', 'choices': ['fork', 'upstream'],
                    'multi_select': False, 'execution_generation': 3, 'timeout_s': 600.0}, result.keys()


@pytest.mark.asyncio
async def test_the_canonical_prompts_array_is_still_published():
    result = await _connection(_snapshot([CLARIFY])).resume(SessionRef('fixture', SID), {})
    assert [p['prompt_id'] for p in result['prompts']] == ['q-17']


@pytest.mark.asyncio
async def test_an_approval_is_never_folded_into_the_question_map():
    approval = {'kind': 'approval', 'prompt_id': 'a-1', 'execution_generation': 3,
                'command': 'rm -rf build'}
    result = await _connection(_snapshot([approval])).resume(SessionRef('fixture', SID), {})
    assert 'pending_clarify' not in result


@pytest.mark.asyncio
async def test_an_idle_resume_carries_no_pending_clarify_key():
    result = await _connection(_snapshot()).resume(SessionRef('fixture', SID), {})
    assert 'pending_clarify' not in result
