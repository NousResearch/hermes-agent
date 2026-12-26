"""A cold messaging-platform session mounts for a local viewer (TUI-8, NousResearch/hermes-agent#134889).

Before its first post-restart inbound nothing publishes a messaging-platform lane (Telegram, Weixin,
Discord, ...) into the authority, so ``session.resume`` of its row answered ``not_found`` until
someone wrote to the lane again. Before the canonical authority (#106742) a viewer opened any such
row straight from ``state.db``; this restores that for every cold row of the profile that carries a
``session_key`` and a messaging-platform source. The routing entry is the preferred, highest-fidelity
source; a row the route no longer names (``/new``, a pruned entry) is rebuilt from its own
``origin_json``, else its columns. Each fence has its own test: no key, a local/API/unknown source,
a foreign profile, an origin that contradicts the row, a draining gateway.
"""
import json
from datetime import datetime
from types import SimpleNamespace

import threading

import pytest

from gateway.authz_mixin import GatewayAuthorizationMixin
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import session_row
from tests.fixtures.storage_seed import seed_messages, seed_session


class _Runner(GatewayAuthorizationMixin):
    def __init__(self, tmp_path, multiplex=None):
        from gateway.config import GatewayConfig
        from gateway.session import SessionStore
        self.config = GatewayConfig(multiplex_profiles=multiplex)
        self.session_store = SessionStore(tmp_path / 'sessions', self.config)
        self._session_db = self.session_store.persistence
        self.adapters = {}
        self._draining = False

    def _cached_agent_for(self, route):
        """A chat's route holds the agent of the conversation it names (a stand-in: no turn ran), so
        ``agent(ref) is None`` proves a conversation the chat moved past never reaches it."""
        from gateway.session import parse_session_key
        platform = (parse_session_key(route) or {}).get('platform')
        if platform in (None, 'local'):
            return None
        return self.__dict__.setdefault('_lane_agents', {}).setdefault(route, SimpleNamespace(route=route))


def _source(platform='telegram', chat_id='4242', profile=None, chat_name=None):
    from gateway.config import Platform
    from gateway.session import SessionSource
    source = SessionSource(platform=Platform(platform), chat_id=chat_id, user_id='u-' + chat_id, chat_type='dm',
                           chat_name=chat_name)
    if profile is not None:
        source.profile = profile
    return source


_ROUTE = object()  # the key the store derives for the source


def _seed(tmp_path, sid, source, *, routed=True, row_origin=_ROUTE, row_source=None, row_key=_ROUTE,
          entry_key=None, entry_source=None, transport_profile=None, multiplex=None, end_reason=None):
    """The durable state a previous process left: a session row, and (``routed``) the routing entry
    naming it. ``row_origin`` is the row's ``origin_json`` (default: *source*; None: absent).
    ``end_reason`` ends the row (the conversation is over)."""
    from gateway.session import SessionEntry
    runner = _Runner(tmp_path, multiplex)
    store = runner.session_store
    route = store._generate_session_key(source)
    if row_origin is _ROUTE:
        row_origin = json.dumps(source.to_dict())
    seed_session(
        runner._session_db, sid, row_source or source.platform.value, session_key=route if row_key is _ROUTE else row_key,
        chat_id=source.chat_id, user_id=source.user_id, chat_type=source.chat_type,
        display_name=source.chat_name, transport_profile=transport_profile, end_reason=end_reason)
    if row_origin is not None:  # the stored text as written, an undecodable one included
        raw_holder(runner._session_db)._execute_write(
            lambda conn: conn.execute('UPDATE sessions SET origin_json = ? WHERE id = ?', (row_origin, sid)))
    if routed:
        now = datetime.now()
        entry_source = source if entry_source is None else entry_source
        entry = SessionEntry(entry_key or route, sid, now, now, origin=entry_source or None,
                             platform=source.platform, transport_profile=transport_profile)
        # The routing index lives in the store's routing home, which is cached per process: write where
        # the cold store will read, not where this test's HERMES_HOME happens to point.
        store._routing_persistence.routing.upsert_routing_entry(
            route, json.dumps(entry.to_dict()), routing_scope=store._routing_scope())
    return route


async def _cold(tmp_path, multiplex=None, profile_name=None):
    """A fresh process: new store, new authority, nothing published."""
    from gateway.session_authorities import SessionAuthorities
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    runner = _Runner(tmp_path, multiplex)
    authority = await initialize_session_authority(runner, profile_id='fixture', instance_id='cold')
    if profile_name is not None:
        runner.session_authorities = SessionAuthorities(tmp_path / 'launch', multiplexed=True)
        runner.session_authorities.add('fixture', authority, name=profile_name)
    actor = SessionActor('viewer', 'fixture', frozenset({'session:read'}), 'socket')
    return SimpleNamespace(authority=authority, actor=actor, store=runner.session_store)


def _ref(sid, profile_id='fixture'):
    from gateway.session_contract import SessionRef
    return SessionRef(profile_id, sid)


async def _refused(tmp_path, sid, reason='not_found', **cold_args):
    from persistence.core.errors import AuthorityRefusal
    cold = await _cold(tmp_path, **cold_args)
    with pytest.raises(AuthorityRefusal, match=reason):
        cold.authority.authorize(cold.actor, _ref(sid), 'session:read')
    assert sid not in cold.authority.sessions


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))


@pytest.mark.asyncio
async def test_a_routed_messaging_session_mounts_on_a_cold_authority(tmp_path):
    """The lane is registered by the pre-restart process through the real write path."""
    from gateway.config import Platform
    from gateway.session_authority import initialize_session_authority
    warm = await initialize_session_authority(_Runner(tmp_path), profile_id='fixture', instance_id='warm')
    ref = warm.register(_source())
    cold = await _cold(tmp_path)
    assert ref.session_id not in cold.authority.sessions
    assert session_row(cold.authority.persistence, ref.session_id)['source'] == 'telegram'

    cold.authority.authorize(cold.actor, ref, 'session:read')

    live = cold.authority.sessions[ref.session_id]
    assert (live.route, live.source.platform, live.source.chat_id) == (
        cold.store._generate_session_key(_source()), Platform.TELEGRAM, '4242')


@pytest.mark.asyncio
async def test_the_routing_entry_is_preferred_over_the_row(tmp_path):
    _seed(tmp_path, 'lane-a', _source(chat_name='row'), entry_source=_source(chat_name='entry'))
    cold = await _cold(tmp_path)
    cold.authority.authorize(cold.actor, _ref('lane-a'), 'session:read')
    assert cold.authority.sessions['lane-a'].source.chat_name == 'entry'


@pytest.mark.asyncio
async def test_a_row_its_route_moved_past_mounts_from_its_own_origin(tmp_path):
    """Design reversal, not a new finding: before #106742 a viewer opened any messaging row, however
    old. The lane's route names a successor after ``/new``; the historic row still mounts, rebuilt
    from its own ``origin_json`` (never the successor's entry)."""
    from gateway.config import Platform
    _seed(tmp_path, 'old', _source(chat_name='from-row'))
    cold = await _cold(tmp_path)
    successor = cold.store.get_or_create_session(_source(), force_new=True)
    assert successor.session_id != 'old'

    cold.authority.authorize(cold.actor, _ref('old'), 'session:read')

    live = cold.authority.sessions['old']
    # Teknium's ruling: off the chat's route, on a key of its own (gateway/session_detached.py).
    assert (live.route, live.source.platform, live.source.chat_id, live.source.chat_name) == (
        'agent:main:detached:old', Platform.TELEGRAM, '4242', 'from-row')


@pytest.mark.asyncio
async def test_an_entry_that_names_another_key_does_not_stand_for_the_row(tmp_path):
    _seed(tmp_path, 'lane-key', _source(chat_name='row'), entry_source=_source(chat_name='entry'),
          entry_key='agent:main:telegram:dm:elsewhere')
    cold = await _cold(tmp_path)
    cold.authority.authorize(cold.actor, _ref('lane-key'), 'session:read')
    assert cold.authority.sessions['lane-key'].source.chat_name == 'row'


@pytest.mark.asyncio
@pytest.mark.parametrize('row_origin', [None, 'not json', '{"chat_type": "dm"}'])
async def test_a_row_without_a_usable_origin_is_rebuilt_from_its_columns(tmp_path, row_origin):
    from gateway.config import Platform
    _seed(tmp_path, 'cols', _source(chat_name='Family chat'), routed=False, row_origin=row_origin)
    cold = await _cold(tmp_path)
    cold.authority.authorize(cold.actor, _ref('cols'), 'session:read')
    source = cold.authority.sessions['cols'].source
    assert (source.platform, source.chat_id, source.user_id, source.chat_type, source.chat_name) == (
        Platform.TELEGRAM, '4242', 'u-4242', 'dm', 'Family chat')


@pytest.mark.asyncio
async def test_an_entry_without_an_origin_falls_back_to_the_row(tmp_path):
    _seed(tmp_path, 'lane-bare', _source(chat_name='row'), entry_source=False)
    cold = await _cold(tmp_path)
    cold.authority.authorize(cold.actor, _ref('lane-bare'), 'session:read')
    assert cold.authority.sessions['lane-bare'].source.chat_name == 'row'


@pytest.mark.asyncio
async def test_a_row_with_neither_origin_nor_chat_id_cannot_be_rebuilt(tmp_path):
    cold = await _cold(tmp_path)
    seed_session(cold.authority.persistence, 'hollow', 'telegram', session_key='agent:main:telegram:dm:x')
    from persistence.core.errors import AuthorityRefusal
    with pytest.raises(AuthorityRefusal, match='not_found'):
        cold.authority.authorize(cold.actor, _ref('hollow'), 'session:read')
    assert 'hollow' not in cold.authority.sessions


@pytest.mark.asyncio
async def test_a_row_without_a_session_key_stays_not_found(tmp_path):
    """A subagent row has no lane to rebuild."""
    _seed(tmp_path, 'child', _source(), routed=False, row_key=None)
    await _refused(tmp_path, 'child')


@pytest.mark.asyncio
@pytest.mark.parametrize('label', ['tui', 'cli', 'api_server', 'cron', 'unregistered_platform'])
async def test_local_api_and_unknown_sources_are_never_mounted_by_route(tmp_path, label):
    """Local rows restore from their private receipt, API rows from their binding; a route or a row
    is not either."""
    _seed(tmp_path, 'other-' + label, _source(), row_source=label)
    await _refused(tmp_path, 'other-' + label)


@pytest.mark.asyncio
async def test_an_origin_that_contradicts_the_row_is_not_trusted(tmp_path):
    _seed(tmp_path, 'mixed', _source(), routed=False, row_origin=json.dumps(_source('discord').to_dict()))
    await _refused(tmp_path, 'mixed')


@pytest.mark.asyncio
async def test_a_foreign_profile_ref_is_still_refused(tmp_path):
    from persistence.core.errors import AuthorityRefusal
    _seed(tmp_path, 'lane-foreign', _source())
    cold = await _cold(tmp_path)
    with pytest.raises(AuthorityRefusal, match='profile_mismatch'):
        cold.authority.authorize(cold.actor, _ref('lane-foreign', 'other'), 'session:read')
    assert 'lane-foreign' not in cold.authority.sessions


@pytest.mark.asyncio
async def test_a_served_profile_mounts_its_own_lane_with_the_persisted_bot(tmp_path):
    """Under multiplex the receiving bot persisted on the entry is re-pinned, not guessed."""
    from gateway.session_identity import identity_of
    route = _seed(tmp_path, 'lane-alpha', _source(profile='alpha'), transport_profile='alpha', multiplex=True)
    cold = await _cold(tmp_path, multiplex=True, profile_name='alpha')
    assert cold.store._named_profile_for_key(route) == 'alpha'

    cold.authority.authorize(cold.actor, _ref('lane-alpha'), 'session:read')

    live = cold.authority.sessions['lane-alpha']
    assert (live.route, identity_of(live.source).transport_profile) == (route, 'alpha')


@pytest.mark.asyncio
async def test_a_row_rebuilt_from_columns_keeps_its_profile_and_persisted_bot(tmp_path):
    from gateway.session_identity import identity_of
    _seed(tmp_path, 'cols-alpha', _source(profile='alpha'), routed=False, row_origin=None,
          transport_profile='alpha', multiplex=True)
    cold = await _cold(tmp_path, multiplex=True, profile_name='alpha')

    cold.authority.authorize(cold.actor, _ref('cols-alpha'), 'session:read')

    source = cold.authority.sessions['cols-alpha'].source
    assert (source.profile, identity_of(source).transport_profile) == ('alpha', 'alpha')


@pytest.mark.asyncio
async def test_a_lane_of_another_profile_is_not_mounted_by_this_authority(tmp_path):
    _seed(tmp_path, 'lane-beta', _source(profile='alpha'), transport_profile='alpha', multiplex=True)
    await _refused(tmp_path, 'lane-beta', multiplex=True, profile_name='beta')


@pytest.mark.asyncio
async def test_a_draining_gateway_mounts_nothing(tmp_path):
    from persistence.core.errors import AuthorityRefusal
    _seed(tmp_path, 'lane-drain', _source())
    cold = await _cold(tmp_path)
    cold.authority.runner._draining = True
    with pytest.raises(AuthorityRefusal, match='runtime_draining'):
        cold.authority.authorize(cold.actor, _ref('lane-drain'), 'session:read')
    assert 'lane-drain' not in cold.authority.sessions


async def _superseded(tmp_path):
    """``old`` was the lane's conversation; ``/new`` moved the lane on to a successor."""
    _seed(tmp_path, 'old', _source(chat_name='from-row'))
    cold = await _cold(tmp_path)
    successor = cold.store.get_or_create_session(_source(), force_new=True)
    assert successor.session_id != 'old'
    return cold, successor


@pytest.mark.asyncio
async def test_a_row_its_route_moved_past_stays_writable_on_its_own_key(tmp_path):
    """#140183 review F2: the old row's only route was the lane's CURRENT key, so a Stop, an agent
    lookup or a turn on it reached the successor conversation. Teknium's ruling reverses the
    read-only answer: the row detaches onto a key of its own, so every write is accepted and acts on
    it alone; the successor's agent is never resolved through it."""
    from gateway.session_contract import SessionActor
    cold, _successor = await _superseded(tmp_path)
    cold.authority.authorize(cold.actor, _ref('old'), 'session:read')
    caps = frozenset({'session:read', 'session:submit', 'session:control', 'session:approve',
                      'session:respond'})
    writer = SessionActor('viewer', 'fixture', caps, 'socket')
    for capability in sorted(caps - {'session:read'}):
        cold.authority.authorize(writer, _ref('old'), capability)
    # The successor's running agent sits under the lane's route; the old row never resolves it.
    lane = cold.store._generate_session_key(_source())
    assert cold.authority.sessions['old'].route == 'agent:main:detached:old'
    cold.authority.runner._running_agents = {lane: object()}
    cold.authority.runner._cached_agent_for = lambda key: cold.authority.runner._running_agents.get(key)
    assert cold.authority.agent(_ref('old')) is None
    assert cold.authority._runs_own_agent(_ref('old')) is False
    await cold.authority.interrupt(writer, _ref('old'), 0)


@pytest.mark.asyncio
async def test_closing_or_deleting_a_superseded_row_leaves_the_successor_route_alone(tmp_path, monkeypatch):
    """Viewer close interrupts/refuses delegations and evicts by route; delete evicts by route. On a
    superseded mount that route is the successor's, so neither touches it."""
    import agent.subagents.background as delegation
    from gateway.session_mutations import retire_live_sessions
    from gateway.session_viewer_close import close_viewer_session
    cold, _successor = await _superseded(tmp_path)
    cold.authority.authorize(cold.actor, _ref('old'), 'session:read')
    touched = []
    monkeypatch.setattr(delegation, 'interrupt_for_session', lambda **kw: touched.append(('interrupt', kw)))
    monkeypatch.setattr(delegation, 'refuse_for_session', lambda *a, **kw: touched.append(('refuse', kw)))
    cold.authority.runner._evict_cached_agent = lambda key, **kw: touched.append(('evict', key))
    await close_viewer_session(cold.authority, 'old', 'tui_close')
    retire_live_sessions(cold.authority, ['old'])
    # Teknium's ruling: the row acts on its own detached key, never the successor's route.
    keys = {kw.get('session_key') if kind != 'evict' else kw for kind, kw in touched}
    assert keys == {'agent:main:detached:old'}, touched
    assert 'old' not in cold.authority.sessions


@pytest.mark.asyncio
async def test_the_lane_reopening_the_row_makes_it_live_again(tmp_path):
    """A read-only mount is only about the lane naming another conversation: once the lane's own
    inbound publishes this row again (recovery reopened it), it is the live conversation."""
    cold, _successor = await _superseded(tmp_path)
    cold.authority.authorize(cold.actor, _ref('old'), 'session:read')
    live = cold.authority.sessions['old']
    lane = cold.store._generate_session_key(_source())
    cold.authority._publish_route(_source(), 'old', lane)
    assert cold.authority.sessions['old'] is live and (live.route, live.detached) == (lane, False)


@pytest.mark.asyncio
async def test_a_row_whose_lane_has_no_entry_mounts_live(tmp_path):
    """Nothing names another conversation: the row is what the lane's next inbound publishes."""
    from gateway.session_contract import SessionActor
    _seed(tmp_path, 'unrouted', _source(), routed=False)
    cold = await _cold(tmp_path)
    writer = SessionActor('viewer', 'fixture', frozenset({'session:read', 'session:submit'}), 'socket')
    cold.authority.authorize(writer, _ref('unrouted'), 'session:submit')
    assert cold.authority.sessions['unrouted'].detached is False


def _compressed_lane(tmp_path):
    """A messaging conversation compressed once: root ``lane-root`` ended ``compression``, its
    continuation ``lane-tip`` copies the route columns; the lane's entry names the tip."""
    route = _seed(tmp_path, 'lane-root', _source(), routed=False)
    runner = _Runner(tmp_path)
    db = runner._session_db
    source = _source()
    seed_session(db, 'lane-tip', 'telegram', session_key=route, chat_id=source.chat_id,
                 user_id=source.user_id, chat_type='dm', origin_json=json.dumps(source.to_dict()),
                 parent_session_id='lane-root')
    db.sessions.end('lane-root', 'compression')
    from gateway.session import SessionEntry
    now = datetime.now()
    entry = SessionEntry(route, 'lane-tip', now, now, origin=source, platform=source.platform)
    runner.session_store._routing_persistence.routing.upsert_routing_entry(
        route, json.dumps(entry.to_dict()), routing_scope=runner.session_store._routing_scope())
    return route


@pytest.mark.asyncio
async def test_a_compression_child_is_never_mounted_under_its_physical_id(tmp_path):
    """Greptile on #140183: the lane's turns publish to the lineage root (``logical_owner``), so a
    viewer mounted on the child missed every event. The physical id is not a mount of its own."""
    _compressed_lane(tmp_path)
    await _refused(tmp_path, 'lane-tip')


@pytest.mark.asyncio
async def test_resume_of_a_compression_child_attaches_to_its_logical_owner(tmp_path):
    from gateway.session_controls import AuthorityConnection
    _compressed_lane(tmp_path)
    cold = await _cold(tmp_path)
    connection = AuthorityConnection(cold.authority, object(), {
        'provider': 'local', 'user_id': 'viewer', 'profile_id': 'fixture', 'instance_id': 'cold',
        'capabilities': ['session:read']})
    resumed = await connection.dispatch({'id': 1, 'method': 'session.resume',
                                         'params': {'session_id': 'lane-tip'}})
    assert resumed.get('result', {}).get('session_id') == 'lane-root', resumed
    assert 'lane-tip' not in cold.authority.sessions
    assert cold.authority.sessions['lane-root'].detached is False


@pytest.mark.asyncio
async def test_resume_by_a_messaging_segment_shares_the_lanes_next_inbound_mount(tmp_path):
    """@unsupportedpastels on #140183: a viewer resuming a compressed Telegram lane by its segment id
    (what history pickers hand out after compression) must attach to the session the lane's next
    inbound registers, never a second LiveSession on the same route. Real authority, real SQLite
    store, real compression publish, routing peer re-stamped as the turn path does."""
    import json as _json
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection
    warm_runner = _Runner(tmp_path)
    warm = await initialize_session_authority(warm_runner, profile_id='fixture', instance_id='warm')
    source = _source()
    root = warm.register(source).session_id
    route = warm_runner.session_store._generate_session_key(source)
    db = warm.persistence
    seed_messages(db, root, {'role': 'user', 'content': 'first'}, {'role': 'assistant', 'content': 'ok'})
    db.lineage.publish_compression_child(root, CompressionChild(session_id='seg-1', source='telegram'),
                                         [NewMessage.from_live({'role': 'user', 'content': 'summary'})],
                                         require_compression_lease=False)
    assert warm_runner.session_store.advance_compression_session(route, root, 'seg-1') is not None
    db.routing.record_session_peer('seg-1', source='telegram', user_id=source.user_id, session_key=route,
                                   chat_id=source.chat_id, chat_type=source.chat_type,
                                   origin_json=_json.dumps(source.to_dict()))
    cold = await _cold(tmp_path)
    connection = AuthorityConnection(cold.authority, object(), {
        'provider': 'local', 'user_id': 'viewer', 'profile_id': 'fixture', 'instance_id': 'cold',
        'capabilities': ['session:read']})
    resumed = await connection.dispatch({'id': 1, 'method': 'session.resume',
                                         'params': {'session_id': 'seg-1'}})
    inbound = cold.authority.register(_source()).session_id
    mounted = sorted(sid for sid, live in cold.authority.sessions.items() if live.route == route)
    assert resumed.get('result', {}).get('session_id') == inbound == root, (resumed, inbound, mounted)
    assert mounted == [root]
    assert cold.authority.sessions[root].detached is False


@pytest.mark.asyncio
async def test_a_live_mount_detaches_when_its_lane_publishes_another_conversation(tmp_path):
    """Mounted while nothing named another conversation, then the lane's next inbound starts a fresh
    session on the same route: from then on the old mount runs on a key of its own."""
    from gateway.session_contract import SessionActor
    _seed(tmp_path, 'unrouted', _source(), routed=False)
    cold = await _cold(tmp_path)
    writer = SessionActor('viewer', 'fixture', frozenset({'session:read', 'session:submit'}), 'socket')
    cold.authority.authorize(writer, _ref('unrouted'), 'session:submit')
    fresh = cold.store.get_or_create_session(_source(), force_new=True)
    cold.authority._publish_route(_source(), fresh.session_id, fresh.session_key)
    # Teknium's ruling: it stays writable, detached onto its own key.
    cold.authority.authorize(writer, _ref('unrouted'), 'session:submit')
    assert cold.authority.sessions['unrouted'].route == 'agent:main:detached:unrouted'
    cold.authority.authorize(writer, _ref(fresh.session_id), 'session:submit')


# ══════════════════════════════════════════════════════════════════════════
# ★ #171456 · an ENDED row is never mounted
# ══════════════════════════════════════════════════════════════════════════
#
# ★ The mount plan refuses a row whose conversation is over (gateway/session_route_recovery
#   ._mount_plan). Mounting it would give a dead session a live entry, and a turn claimed on
#   that entry would stamp it as in-flight work with nothing able to finish it.


@pytest.mark.asyncio
async def test_an_ended_row_stays_in_the_mount_set(tmp_path):
    """★ An ended conversation is still MOUNTABLE — and must stay LISTED.

    The mount plan answers "what route would this row stand for", and the stored picker asks
    the same question so it can list a conversation the user may still open. Excluding ended
    rows there made live conversations vanish from the picker (#171456's first attempt, which
    broke 30 existing tests).

    What ends the conversation is not the mount — it is that the conversation is OVER, and an
    over conversation is not live work (see the drain-report test).
    """
    from gateway.session_route_recovery import mountable
    _seed(tmp_path, 'lane-live', _source(chat_id='live'))
    _seed(tmp_path, 'lane-ended', _source(chat_id='ended'), end_reason='session_reset')
    cold = await _cold(tmp_path)

    mount_set = {sid for sid in ('lane-live', 'lane-ended') if mountable(cold.authority, sid)}

    # ★ Both are mountable: the picker lists both, and a /resume reopens the ended one.
    assert mount_set == {'lane-live', 'lane-ended'}


@pytest.mark.asyncio
async def test_an_over_conversation_is_not_live_work(tmp_path, monkeypatch):
    """★ ★ An OVER conversation is not live work: its stale execution stamp is not counted.

    A turn claimed and lost inside one epoch keeps its execution stamp forever (the stamp
    clears when execution returns; a gateway that died mid-turn never got there). The leaked
    stamp then named a dead session as in-flight work on every drain report, so a NORMAL
    restart waited for it indefinitely.

    ★ The end REASON decides: a row ended for a deliberate boundary is over; one ended for an
    accidental reason (agent_close) is still resumable, and a compression root is the lineage
    root every turn's admission binds to — both keep counting as live work.
    """
    from gateway.session_runtime_workers import executing_sessions
    from tests.gateway.test_authority_cold_route_recovery import _cold, _seed, _source

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _seed(tmp_path, 'over', _source(chat_id='over'), end_reason='session_reset')
    _seed(tmp_path, 'alive', _source(chat_id='alive'))
    _seed(tmp_path, 'resumable', _source(chat_id='resumable'), end_reason='agent_close')
    _seed(tmp_path, 'compressed', _source(chat_id='compressed'), end_reason='compression')

    cold = await _cold(tmp_path)
    authority = cold.authority

    class _Task:
        def done(self):
            return False

    for sid in ('over', 'alive', 'resumable', 'compressed'):
        live = SimpleNamespace(
            route=f'agent:mei:telegram:dm:{sid}',
            event_stream=SimpleNamespace(execution={'execution_generation': 7},
                                        turn_segments=None,
                                        lock=threading.RLock()),
            source=None,
            detached=False,
        )
        live.task = _Task()
        authority.sessions[sid] = live

    counted = {sid for sid, _live, _gen in executing_sessions(authority)}

    # ★ The over conversation is not live work; the other three are.
    assert 'over' not in counted
    assert 'alive' in counted
    assert 'resumable' in counted
    assert 'compressed' in counted
