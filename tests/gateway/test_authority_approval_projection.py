"""The authority answers the Desktop's approval replay reads for its own sessions.

The Desktop replays ``approval.pending`` on every ``session.info`` of the routed session and acks
each card with ``approval.received``. Unanswered by the authority, both fell through to the legacy
sidecar, which holds no authority session and answered ``4001 session not found``; the renderer
reads that as a reaped runtime and re-resumes the chat mid-turn, racing a stored-page read against
the live reply (core e2e behind-window-send: the reply painted twice in the sending window).

A replay is also the only account some clients ever get of a card that opened while they were away,
so it has to be sufficient on its own: ``approval.respond`` is a closed frame of
``{session_id, execution_generation, prompt_id, choice}``, and a projection that carries only the ack
handle leaves the card on screen and unanswerable (the prompt then dies of its timeout).
"""
from types import SimpleNamespace

import pytest

from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_controls import AuthorityConnection
from tui_gateway.contracts.registry import CANONICAL_METHODS, canonical_param_problems
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

PROMPT = {'kind': 'approval', 'prompt_id': 'p1', 'execution_generation': 1,
          'command': 'rm -rf build', 'description': 'recursive delete',
          'choices': ['once', 'deny', 'always']}


def _authority(tmp_path, db):
    seed_session(db, 's', 'test')
    epoch = db.runtime.begin_epoch(instance_id='current')
    authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id='owned',
                                 instance_id='current', persistence=db, epoch=epoch)
    live = authority.sessions['s'] = LiveSession(None, 'route')
    return authority, live


@pytest.mark.asyncio
async def test_approval_replay_reads_are_served_from_the_owner_projection(tmp_path):
    with storage_handle(tmp_path) as db:
        authority, live = _authority(tmp_path, db)
        live.controls.pending['p1'] = ('route', dict(PROMPT))
        live.controls.pending['c1'] = (object(), {'kind': 'clarify', 'prompt_id': 'c1', 'execution_generation': 1,
                                                  'question': 'which?', 'choices': [], 'multi_select': False})
        viewer = AuthorityConnection(authority, object(), {'user_id': 'owner'})
        try:
            pending = await viewer.dispatch({'id': 1, 'method': 'approval.pending', 'params': {'session_id': 's'}})
            assert pending.get('result') == {'approvals': [{
                'request_id': 'p1', 'prompt_id': 'p1', 'execution_generation': 1,
                'command': 'rm -rf build', 'description': 'recursive delete',
                'choices': ['once', 'deny', 'always'], 'allow_permanent': True}]}, pending
            received = await viewer.dispatch({'id': 2, 'method': 'approval.received',
                                              'params': {'session_id': 's', 'request_id': 'p1'}})
            assert received.get('result') == {'acknowledged': False}, received
        finally:
            await viewer.close()


@pytest.mark.asyncio
async def test_the_answer_frame_is_built_from_the_replay_alone(tmp_path):
    """A client that only ever saw the replay can send the exact canonical answer."""
    with storage_handle(tmp_path) as db:
        authority, live = _authority(tmp_path, db)
        live.controls.pending['p1'] = ('route', dict(PROMPT))
        viewer = AuthorityConnection(authority, object(), {'user_id': 'owner'})
        live.subscribers['owner'] = viewer.actor
        try:
            pending = await viewer.dispatch({'id': 1, 'method': 'approval.pending', 'params': {'session_id': 's'}})
            [card] = pending['result']['approvals']
            assert (card['prompt_id'], card['execution_generation']) == ('p1', 1), card
            frame = {'session_id': 's', 'prompt_id': card['prompt_id'],
                     'execution_generation': card['execution_generation'], 'choice': 'once'}
            assert canonical_param_problems(CANONICAL_METHODS['approval.respond'], frame) == [], frame
            # The frame the replay supplies is not the refusal: with the turn idle the only thing
            # left to refuse it is the generation gate, which is another card's problem.
            answered = await viewer.dispatch({'id': 2, 'method': 'approval.respond', 'params': frame})
            assert answered['error']['data']['reason'] == 'stale_generation', answered
        finally:
            await viewer.close()
