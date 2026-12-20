"""The canonical Bot Chat runs on the Desktop surface, whoever creates it.

The Bot Chat is the chat the Desktop shows. Its delivery door minted it on the ``cli`` surface,
adoption kept a pre-upgrade row's ``cli``/``tui`` label, and a chat already committed that way had
no way off it: every reply there got the terminal's formatting guidance, no Desktop toolsets and
the terminal's display settings. It is now minted and adopted on the Desktop surface, and a chat
committed on a terminal one moves when a client opens it. The same session keeps its id, its
creation request and its transcript. Any other chat, a bypass launch and a non-terminal surface
keep the surface they have.

Real: SessionStore/SessionAuthority/AuthorityConnection, ``session_bot._target`` (the delivery
door), ``resolve_local_target`` -> ``adopt_legacy_session``, ``session.resume`` (the policy refresh
on open), a real config.yaml. Seam: a SimpleNamespace runner. No endpoint is contacted.
"""
import json
from pathlib import Path

import pytest

from tests.gateway.test_bot_chat_follows_profile import _frozen_bot_chat, _legacy, _open
from tests.gateway.test_follow_profile_followups import _profile
from tests.gateway.test_session_follow_profile_config import _owner

pytestmark = pytest.mark.usefixtures('authority_cwd_in_tmp')  # symbolic profile_id: a relative home

DESKTOP_TOOLSETS = {'project', 'desktop_ui', 'catalog'}


@pytest.fixture
def home(monkeypatch):
    """The profile home the tests write ``config.yaml`` into."""
    from gateway import run
    from hermes_constants import get_hermes_home
    profile = get_hermes_home()
    profile.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(run, '_hermes_home', profile)
    return profile


def _policy(runner, live):
    from gateway.session_policy import policy_for_source
    return policy_for_source(runner, live.source)


def _surface(runner, live):
    policy = _policy(runner, live)
    return policy.source, policy.platform


def _stored(authority, session_id):
    """The surface a fresh owner restores from the stored receipt (a gateway restart)."""
    from gateway.session_policy import restore_policy
    policy = restore_policy(authority.persistence.bindings.receipt(session_id).policy)
    return policy.source, policy.platform


@pytest.mark.asyncio
async def test_a_delivery_mints_the_bot_chat_on_the_desktop_surface(home):
    from gateway.session_bot import _target
    _profile(home, 'old-model', 1, 'old-key')
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    try:
        ref, live, _entry = await _target(authority, owner.actor)
        assert _surface(runner, live) == ('gui', 'desktop')
        assert _stored(authority, ref.session_id) == ('gui', 'desktop')
        assert DESKTOP_TOOLSETS <= set(_policy(runner, live).toolsets)
        assert _policy(runner, live).follows_profile
        # The next delivery lands in the same chat.
        again, _live, _entry = await _target(authority, owner.actor)
        assert again.session_id == ref.session_id
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_delivery_resumes_a_creation_staged_on_the_terminal_surface(home):
    """An older build staged the delivery's Bot Chat on ``cli`` and stopped before its title. The
    next delivery reuses that creation identity under the staged label instead of being refused
    for a different request; the first open then moves the chat to the Desktop surface."""
    from gateway.session_bot import _bot_chat_creation_id, _target
    from gateway.session_local import commit_local_session, stage_local_session
    _profile(home, 'old-model', 1, 'old-key')
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    try:
        request_id = _bot_chat_creation_id(authority, owner.actor)
        receipt = stage_local_session(authority, owner.actor, {
            'request_id': request_id, 'source': 'cli', 'cwd': str(Path.home()), 'follow_profile_config': True})
        commit_local_session(authority.persistence, epoch=authority.epoch, receipt=receipt)
        ref, live, _entry = await _target(authority, owner.actor)
        assert ref.session_id == receipt['session_id']
        assert authority.persistence.sessions.get_by_title('Bot Chat').session_id == receipt['session_id']
        await _open(authority, ref)
        assert _surface(runner, live) == ('gui', 'desktop')
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('source', ['cli', 'tui'])
async def test_an_adopted_terminal_bot_chat_runs_on_the_desktop_surface(home, source):
    from gateway.session_local_migration import resolve_local_target
    _profile(home, 'profile-model', 2, 'k2')
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    _legacy(authority.persistence, home, 'old-bot', source=source, model='saved-model', title='Bot Chat')
    authority._native_legacy_transports = {owner.actor.transport_id: owner.actor}
    try:
        ref = resolve_local_target(authority, owner.actor, 'old-bot')
        live = authority.sessions[ref.session_id]
        assert ref.session_id == 'old-bot'  # the same chat, adopted in place
        assert _surface(runner, live) == ('gui', 'desktop')
        assert _stored(authority, ref.session_id) == ('gui', 'desktop')
        assert DESKTOP_TOOLSETS <= set(_policy(runner, live).toolsets)
        assert _policy(runner, live).follows_profile
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('row', [
    {'title': 'Notes'},
    {'title': 'Renamed later', 'model_config': {'follow_profile_config': True}},
    {},
], ids=['other-title', 'follow-marker-only', 'untitled'])
async def test_an_adopted_terminal_chat_that_is_not_the_bot_chat_keeps_its_surface(home, row):
    """Control: the follow marker alone is on other profile-following chats too."""
    from gateway.session_local_migration import resolve_local_target
    _profile(home, 'profile-model', 2, 'k2')
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    _legacy(authority.persistence, home, 'old-tui', source='tui', model='saved-model', **row)
    authority._native_legacy_transports = {owner.actor.transport_id: owner.actor}
    try:
        ref = resolve_local_target(authority, owner.actor, 'old-tui')
        live = authority.sessions[ref.session_id]
        assert _surface(runner, live) == ('tui', 'tui')
        assert 'desktop_ui' not in _policy(runner, live).toolsets
        await _open(authority, ref)
        assert _surface(runner, live) == ('tui', 'tui')
    finally:
        await owner.close()
        store.close_all_db_handles()


def _relabel_local(authority, session_id):
    """The stored receipt as a peer refresh leaves it: ``source='local'``, its platform kept."""
    db = authority.persistence
    stored = db.bindings.receipt(session_id).policy
    generation = db.sessions.get(session_id).runtime_generation
    db.runtime.commit_refreshed_policy(authority.epoch, session_id=session_id, old=stored,
                                       new={**stored, 'source': 'local'}, generation=generation)
    assert db.bindings.receipt(session_id).policy['source'] == 'local'


@pytest.mark.asyncio
@pytest.mark.parametrize('surface,relabelled', [('cli', False), ('tui', False), ('cli', True), ('tui', True)],
                         ids=['cli', 'tui', 'local-cli', 'local-tui'])
async def test_opening_a_bound_terminal_bot_chat_moves_it_to_the_desktop_surface(home, surface, relabelled):
    """The same session, its creation request and its transcript; only the surface moves, once."""
    from gateway.session_local import stage_local_session
    _profile(home, 'old-model', 1, 'old-key')
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    db = authority.persistence
    try:
        ref, params = _frozen_bot_chat(authority, owner.actor, home, source=surface)
        live = authority.sessions[ref.session_id]
        assert _surface(runner, live) == (surface, surface)
        assert 'desktop_ui' not in _policy(runner, live).toolsets
        if relabelled:
            _relabel_local(authority, ref.session_id)
        request = db.bindings.receipt(ref.session_id).policy['request_json']
        target = db.bindings.receipt(ref.session_id).current_target
        await _open(authority, ref)
        assert _surface(runner, live) == ('gui', 'desktop')
        assert _stored(authority, ref.session_id) == ('gui', 'desktop')
        assert DESKTOP_TOOLSETS <= set(_policy(runner, live).toolsets)
        receipt = db.bindings.receipt(ref.session_id)
        assert receipt.policy['request_json'] == request  # the exact-retry identity
        assert receipt.current_target == target and authority.sessions[ref.session_id] is live
        assert db.sessions.get_by_title('Bot Chat').session_id == ref.session_id
        # Durable: a second open commits nothing, and the creation request still resolves to this chat.
        generation = db.sessions.get(ref.session_id).runtime_generation
        await _open(authority, ref)
        assert db.sessions.get(ref.session_id).runtime_generation == generation
        assert stage_local_session(authority, owner.actor, params).session_id == ref.session_id
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_moved_bot_chat_keeps_an_explicit_toolset_pick(home):
    _profile(home, 'old-model', 1, 'old-key')
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    try:
        ref, _params = _frozen_bot_chat(authority, owner.actor, home, toolsets=['web'])
        live = authority.sessions[ref.session_id]
        picked = _policy(runner, live).toolsets
        await _open(authority, ref)
        assert _surface(runner, live) == ('gui', 'desktop')
        assert _policy(runner, live).toolsets == picked and 'desktop_ui' not in picked
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['other-title', 'follow-marker-only', 'safe-mode', 'ignore-user-config'])
async def test_opening_leaves_other_terminal_chats_and_bypass_launches_on_their_surface(home, kind):
    """Controls: only the canonical Bot Chat moves, and a bypass launch stays as launched."""
    route = {'model': 'old-model', 'provider': 'custom', 'base_url': 'http://127.0.0.1:1/v1'}
    extra = {'other-title': {'title': 'Notes'},
             'follow-marker-only': {'title': 'Notes', 'follow_profile_config': True},
             'safe-mode': {'safe_mode': True, **route},
             'ignore-user-config': {'ignore_user_config': True, **route}}[kind]
    _profile(home, 'old-model', 1, 'old-key')
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    try:
        ref, _params = _frozen_bot_chat(authority, owner.actor, home, **extra)
        live = authority.sessions[ref.session_id]
        toolsets = _policy(runner, live).toolsets
        await _open(authority, ref)
        assert _surface(runner, live) == ('cli', 'cli')
        assert _stored(authority, ref.session_id) == ('cli', 'cli')
        assert _policy(runner, live).toolsets == toolsets and 'desktop_ui' not in toolsets
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_busy_first_open_leaves_the_move_to_the_next_open_on_that_connection(home, monkeypatch):
    """Desktop keeps its connection: a warm reopen must still move a chat whose first open found a
    turn running. This chat already follows its profile, so only the surface is pending."""
    from tests.fixtures.storage_holder import idle_guard
    from gateway.session_controls import AuthorityConnection
    from persistence.core.errors import AuthorityRefusal
    _profile(home, 'old-model', 1, 'old-key')
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    real, refused = idle_guard(), []

    def busy_once(holder, conn, ids):
        if not refused:
            refused.append(ids)
            raise AuthorityRefusal('session_busy')
        return real(holder, conn, ids)
    desktop = AuthorityConnection(authority, object(), {'user_id': 'human'})
    try:
        ref, _params = _frozen_bot_chat(authority, owner.actor, home, follow_profile_config=True)
        live = authority.sessions[ref.session_id]
        monkeypatch.setattr('persistence.sqlite.authority._runtime_guards.require_idle', busy_once)
        for attempt in ('busy', 'idle'):
            response = await desktop.dispatch({'id': attempt, 'method': 'session.resume',
                                               'params': {'session_id': ref.session_id}})
            assert 'result' in response, response
            assert _surface(runner, live) == (('cli', 'cli') if attempt == 'busy' else ('gui', 'desktop'))
        assert refused and DESKTOP_TOOLSETS <= set(_policy(runner, live).toolsets)
    finally:
        await desktop.close()
        await owner.close()
        store.close_all_db_handles()


def _compressed_bot_chat(db, home, titled):
    """A pre-upgrade Bot Chat that compressed once: ``root`` -> ``tip``, no receipt for either."""
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from tests.fixtures.storage_seed import seed_session
    seed_session(db, 'root', 'cli', title='Bot Chat', cwd=str(home))
    db.lineage.publish_compression_child('root', CompressionChild('tip', 'cli'),
                                         [NewMessage(role='user', content='history')],
                                         require_compression_lease=False)
    if titled == 'tip':
        db.sessions.set_title('root', None)
        db.sessions.set_title('tip', 'Bot Chat')


@pytest.mark.asyncio
@pytest.mark.parametrize('titled', ['root', 'tip'])
async def test_an_adopted_compressed_bot_chat_runs_on_the_desktop_surface(home, titled):
    """The title can stay on the segment that was compressed away. Opening by title adopts the
    live tip, which no receipt links to the title holder yet."""
    _profile(home, 'profile-model', 2, 'k2')
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    _compressed_bot_chat(authority.persistence, home, titled)
    authority._native_legacy_transports = {owner.actor.transport_id: owner.actor}
    try:
        reply = await owner.dispatch({'id': 'open', 'method': 'session.resume', 'params': {'title': 'Bot Chat'}})
        assert 'result' in reply, reply
        assert reply['result']['session_id'] == 'tip'
        live = authority.sessions['tip']
        assert _surface(runner, live) == ('gui', 'desktop')
        assert _stored(authority, 'tip') == ('gui', 'desktop')
        assert DESKTOP_TOOLSETS <= set(_policy(runner, live).toolsets)
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('kind', ['BRANCH', 'RESET'])
async def test_an_adopted_fork_of_the_bot_chat_keeps_its_surface(home, kind):
    """Control: a branch or reset child of the Bot Chat is its own conversation, also when the
    Bot Chat it left was compressed."""
    from gateway.session_local_migration import resolve_local_target
    from persistence.conversation.sessions import SessionLineageKind
    _profile(home, 'profile-model', 2, 'k2')
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    db = authority.persistence
    _compressed_bot_chat(db, home, 'root')
    _legacy(db, home, 'fork', source='cli', model='saved-model', parent_session_id='root',
            lineage_kind=getattr(SessionLineageKind, kind))
    authority._native_legacy_transports = {owner.actor.transport_id: owner.actor}
    try:
        ref = resolve_local_target(authority, owner.actor, 'fork')
        live = authority.sessions[ref.session_id]
        assert ref.session_id == 'fork'
        assert _surface(runner, live) == ('cli', 'cli')
        await _open(authority, ref)
        assert _surface(runner, live) == ('cli', 'cli')
        assert 'desktop_ui' not in _policy(runner, live).toolsets
    finally:
        await owner.close()
        store.close_all_db_handles()


MANAGED_ROUTE = {'provider': 'custom', 'base_url': 'http://127.0.0.1:1/v1'}


@pytest.mark.asyncio
async def test_a_managed_worker_bot_chat_keeps_the_surface_its_worker_runs(home, monkeypatch):
    """A managed worker serves the ``cli`` surface only. Moved to the Desktop's, every turn of the
    chat was refused ``unsupported_managed_policy``; it stays, and its turn still goes to the worker."""
    from unittest.mock import AsyncMock
    from gateway import session_managed_worker
    from gateway.session_ingress import execute_admission
    _profile(home, 'm', 1, 'fixture', gateway={'managed_workers': True})
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    try:
        ref, _params = _frozen_bot_chat(authority, owner.actor, home, follow_profile_config=True, **MANAGED_ROUTE)
        live = authority.sessions[ref.session_id]
        await _open(authority, ref)
        assert _surface(runner, live) == ('cli', 'cli')
        assert _stored(authority, ref.session_id) == ('cli', 'cli')
        policy = _policy(runner, live)
        assert session_managed_worker.policy_if_managed(policy) is policy
        # Out of process, through the worker: never refused, never a silent in-process turn.
        admit = AsyncMock(return_value='dispatched to managed worker')
        monkeypatch.setattr(session_managed_worker, 'admit_managed', admit)
        row = {'admission_id': 'turn', 'payload': {'text': 'hello'}}
        assert await execute_admission(authority, ref, row) == 'dispatched to managed worker'
        admit.assert_awaited_once()
        assert admit.await_args.args[3] is policy
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_an_adopted_bot_chat_under_managed_workers_keeps_its_terminal_surface(home):
    """Adoption obeys the same rule: on the Desktop surface the worker opt-in refuses the chat."""
    from gateway.session_local_migration import resolve_local_target
    _profile(home, 'profile-model', 2, 'k2', gateway={'managed_workers': True})
    store, runner, authority, owner = _owner(home)
    runner._peek_session_state = lambda key: None
    _legacy(authority.persistence, home, 'old-bot', source='cli', model='saved-model', title='Bot Chat')
    authority._native_legacy_transports = {owner.actor.transport_id: owner.actor}
    try:
        ref = resolve_local_target(authority, owner.actor, 'old-bot')
        live = authority.sessions[ref.session_id]
        assert _surface(runner, live) == ('cli', 'cli')
        await _open(authority, ref)
        assert _surface(runner, live) == ('cli', 'cli')
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.parametrize('source,platform', [
    ('gui', 'desktop'), ('tool', 'cli'), ('oneshot', 'cli'), ('acp', 'acp'), ('cron', 'cron'),
    ('kanban', 'cli'), ('bot_room', 'bot_room'), ('telegram', 'telegram')])
def test_only_a_terminal_surface_pair_is_ever_moved(source, platform):
    """Control: every other creation label keeps its surface before the store is even read
    (``authority=None``), so a run, a room or a messaging lane titled ``Bot Chat`` is left alone."""
    from types import SimpleNamespace
    from gateway.session_local_migration import desktop_bot_chat
    policy = SimpleNamespace(source=source, platform=platform, ignore_user_config=False)
    assert desktop_bot_chat(None, 'any', policy) is policy


def test_a_bypass_launch_is_never_moved():
    from types import SimpleNamespace
    from gateway.session_local_migration import desktop_bot_chat
    policy = SimpleNamespace(source='cli', platform='cli', ignore_user_config=True)
    assert desktop_bot_chat(None, 'any', policy) is policy


def test_a_move_changes_only_the_surface_and_the_unpicked_toolsets(monkeypatch):
    """The frozen blobs are the same strings: the creation request, config and terminal scope."""
    from types import SimpleNamespace
    from gateway import session_local_migration
    from gateway.session_policy import LocalSessionPolicy
    row = SimpleNamespace(title='Bot Chat', session_id='sid')
    store = SimpleNamespace(sessions=SimpleNamespace(get=lambda sid: row, get_by_title=lambda title: row))
    monkeypatch.setattr(session_local_migration, 'authority_persistence', lambda authority: store)
    policy = LocalSessionPolicy('tui', 'tui', '/', 'm', ('web',),
                                json.dumps({'agent': {'disabled_toolsets': ['catalog', 'desktop_ui']}}),
                                json.dumps({'source': 'tui'}), '{}')
    moved = session_local_migration.desktop_bot_chat(None, 'sid', policy)
    assert (moved.source, moved.platform) == ('gui', 'desktop')
    assert (moved.request_json, moved.config_json, moved.terminal_json) == (
        policy.request_json, policy.config_json, policy.terminal_json)
    # ``agent.disabled_toolsets`` still applies; desktop_ui is the client's own control surface.
    assert set(moved.toolsets) == {'web', 'project', 'desktop_ui'}
