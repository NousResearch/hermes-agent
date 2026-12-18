"""A project-scope approval offer (EDGE-022) reaches only the local user's own native client.

The session authority's shared prompt reaches every viewer of a session: live frames, the replay
ring a reconnect reads, attach/resume snapshots and the Desktop's ``approval.pending`` replay. Only
an operator socket opened with this host's native ticket may see the folder or the ``project``
choice; every other viewer gets the same prompt without them. Synthetic prompts only: no command
is classified or run.
"""
import threading
from types import SimpleNamespace

import pytest

from gateway.session_authority import LiveSession, SessionAuthority
from gateway.session_contract import SessionActor, SessionRef
from gateway.session_controls import AuthorityConnection
from persistence.core.errors import AuthorityRefusal
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle

NATIVE = {'native_bootstrap': True}
OFFER = {'request_id': 'r1', 'command': 'rm -rf .git', 'description': 'd',
         'allow_project': True, 'project_root': '/work/proj'}


class _Socket:
    def __init__(self, identity):
        self.auth_identity = identity
        self.frames = []
        self.got = threading.Event()

    def write(self, obj):
        self.frames.append(obj)
        self.got.set()
        return True


def _viewers():
    """(viewer name, capabilities, socket identity, sees the offer)."""
    return [
        ('native operator', {'session:operator'}, NATIVE, True),
        ('dashboard-relayed login', {'session:operator'}, {**NATIVE, 'relayed_login': True}, False),
        ('browser operator', {'session:operator'}, {'provider': 'webapp'}, False),
        ('native without operator', set(), NATIVE, False),
        ('shared viewer', set(), {}, False),
    ]


def _authority(db):
    seed_session(db, 's', 'test')
    epoch = db.runtime.begin_epoch(instance_id='current')
    authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id='owned',
                                 instance_id='current', persistence=db, epoch=epoch)
    live = authority.sessions['s'] = LiveSession(None, 'route')
    return authority, live


def _join(authority, live, name, caps, identity):
    sock = _Socket(identity)
    actor = SessionActor('owner', 'owned', frozenset({'session:read', 'session:approve'} | caps), name)
    authority.events[actor.transport_id] = sock
    handle = SimpleNamespace(execution_generation=1, execution_state='running')
    snapshot = authority._join_viewer(actor, SessionRef('owned', 's'), live, None, handle, (), (), None)
    return actor, sock, snapshot


def _offered(prompt):
    return 'project_root' in prompt or 'allow_project' in prompt or 'project' in prompt.get('choices', ())


def test_live_frames_replay_and_snapshots_show_the_offer_to_the_native_operator_only(tmp_path):
    with storage_handle(tmp_path) as db:
        authority, live = _authority(db)
        joined = [(name, sees, *_join(authority, live, name, caps, identity))
                  for name, caps, identity, sees in _viewers()]
        live.controls.register('s', object(), 1, OFFER)
        live.controls.remote_responders['r1'] = lambda *a: None  # keeps the prompt open for snapshots
        for name, sees, actor, sock, _ in joined:
            assert sock.got.wait(5), name
            payload = sock.frames[-1]['params']['payload']
            assert _offered(payload) is sees, (name, payload)
            if sees:
                assert payload['project_root'] == '/work/proj' and 'project' in payload['choices']
            assert {'once', 'deny', 'session', 'always'} <= set(payload['choices']), name
            # Reconnect: a fresh attach snapshot is projected the same way.
            _, _, again = _join(authority, live, name + ' again', set(actor.capabilities) - {
                'session:read', 'session:approve'}, sock.auth_identity)
            assert [_offered(p) for p in again.prompts] == [sees], name
        # The replay ring a reconnect reads (``session.events.since``) holds only the shared view.
        replay = live.event_stream.since(*live.event_stream.watermark()[:1], 0)['events']
        assert [f for f in replay if f['type'] == 'approval.request']
        assert not any(_offered(f['payload']) for f in replay if f['type'] == 'approval.request')
        # Observers (API run projections) get the shared view too; the default snapshot is shared.
        assert not any(_offered(p) for p in live.controls.snapshot('s', 1))


@pytest.mark.asyncio
@pytest.mark.parametrize('name,caps,identity,sees', _viewers())
async def test_desktop_approval_replay_and_answer_follow_the_same_eligibility(tmp_path, name, caps, identity, sees):
    with storage_handle(tmp_path) as db:
        authority, live = _authority(db)
        live.controls.pending['r1'] = ('route', {
            'kind': 'approval', 'prompt_id': 'r1', 'execution_generation': 1, 'command': 'rm -rf .git',
            'description': 'd', 'choices': ['once', 'deny', 'session', 'project', 'always'],
            'project_root': '/work/proj'})
        viewer = AuthorityConnection(authority, _Socket(identity), {'user_id': 'owner', **identity},
                                     operator='session:operator' in caps)
        try:
            pending = await viewer.dispatch({'id': 1, 'method': 'approval.pending', 'params': {'session_id': 's'}})
            [entry] = pending['result']['approvals']
            assert _offered(entry) is sees, (name, entry)
            assert entry['allow_permanent'] is True
            # A "project" answer is refused before it reaches the queue for every ineligible viewer.
            live.subscribers['sub'] = viewer.actor  # subscribed, so only eligibility can refuse it
            refused = None
            try:
                await authority.respond(viewer.actor, SessionRef('owned', 's'), 1, 'r1', {'choice': 'project'})
            except AuthorityRefusal as exc:  # an eligible answer may still stop later (no running turn here)
                refused = exc.reason
            assert (refused == 'permission_denied') is not sees, (name, refused)
        finally:
            await viewer.close()
