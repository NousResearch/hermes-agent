"""A local chat handed off to a messaging lane keeps opening there (#143286).

``/handoff`` repoints the platform's route at the local session (``SessionStore.switch_session``),
which rewrites the row's routing identity. Its local receipt must go with that write, or the row
matches neither lane: every open, pin or rename refused ``storage_unavailable`` (``stored identity
mismatch``) and its title (a Bot Chat's registry lookup) answered ``not_found``. A store an older
build left that way heals when the gateway starts.
"""
import json
from types import SimpleNamespace

import pytest

from tests.gateway.test_authority_cold_route_recovery import _Runner, _source
from tests.fixtures.storage_read import session_row

pytestmark = pytest.mark.usefixtures("authority_cwd_in_tmp")  # symbolic profile ids are relative homes


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    from gateway import run
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config', lambda *_path: {'platform_toolsets': {'cli': []}, 'model': {'default': 'fixture'}})


def _compress(authority, sid):
    """Two real compression splits of the local chat, as its turns publish them."""
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    db, live = authority.persistence, authority.sessions[sid]
    store = authority.runner.session_store
    for parent, child in ((sid, sid + '-c1'), (sid + '-c1', sid + '-c2')):
        store._record_gateway_session_peer(parent, live.route, live.source)
        assert db.coordination.try_acquire_compression_lock(session_id=parent, holder='fixture')
        db.lineage.publish_compression_child(parent, CompressionChild(child, 'local'),
                                             [NewMessage.from_live({'role': 'user', 'content': 'kept'})],
                                             compression_lock_holder='fixture')
        db.coordination.release_compression_lock(session_id=parent, holder='fixture')
        store._record_gateway_session_peer(child, live.route, live.source)


async def _handoff(runner, authority, sid, source):
    """The handoff watcher's repoint (``GatewayStartupMixin._handoff_repoint``) on the real store."""
    from gateway.run_startup import GatewayStartupMixin
    from gateway.session import AsyncSessionStore
    route = runner.session_store._generate_session_key(source)
    gateway = SimpleNamespace(_session_db=authority.persistence, session_authority=authority,
                              async_session_store=AsyncSessionStore(runner.session_store))
    await GatewayStartupMixin._handoff_repoint(gateway, SimpleNamespace(source=source), route, sid)
    return route


def _as_an_older_build(monkeypatch):
    """An older build's repoint: the row's routing identity moves, its local receipt stays."""
    monkeypatch.setattr('persistence.sqlite.gateway.routing.hand_off_conversations', lambda *_args: None, raising=False)


def _receipt_held(authority, sid):
    """Whether *sid* holds a local creation receipt or a legacy binding."""
    marks = authority.persistence.bindings.binding_marks(sid)
    return marks.policy or marks.legacy


@pytest.mark.asyncio
@pytest.mark.parametrize('history', ['plain', 'compressed', 'reset'])
@pytest.mark.parametrize('handed_off_by', ['this build', 'an older build'])
async def test_a_handed_off_bot_chat_opens_on_its_lane_after_a_restart(tmp_path, monkeypatch, handed_off_by, history):
    """``reset``: a local ``/new`` moved the chat to a new segment and its receipt names that one. A
    handoff carries the conversation the user is looking at: the lane continues the post-``/new``
    segment (the title follows it), and the earlier segment is that lane's (detached) history, never a
    local row no receipt restores."""
    from gateway.config import Platform
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor, SessionRef
    from gateway.session_local import create_local_session
    from gateway.session_local_recovery import transcript_target
    from gateway.session_local_title import resolve_titled_session
    from persistence.conversation.sessions import TitleSource

    runner = _Runner(tmp_path)
    warm = await initialize_session_authority(runner, profile_id='fixture', instance_id='warm')
    owner = SessionActor('owner', 'fixture', frozenset({'session:create', 'session:read', 'session:control'}), 'socket')
    ref = create_local_session(warm, owner, {'request_id': 'bot-chat', 'source': 'gui', 'cwd': str(tmp_path),
                                             'model': 'frozen', 'toolsets': []})
    warm.persistence.sessions.set_title(ref.session_id, 'Bot Chat')
    if history == 'reset':
        runner.session_store.reset_session(warm.sessions[ref.session_id].route)
        # Its first turn there gets the segment a generated title of its own.
        warm.persistence.sessions.set_auto_title(warm.persistence.bindings.receipt(ref.session_id).entry['session_id'], 'Generated', source=TitleSource.LLM)
    if history == 'compressed':
        _compress(warm, ref.session_id)
        runner = _Runner(tmp_path)  # a restart records the steps on the receipt (#140060)
        warm = await initialize_session_authority(runner, profile_id='fixture', instance_id='adopted')
        warm.authorize(owner, ref, 'session:read')  # the receipt now names the tip
    assert _receipt_held(warm, ref.session_id)
    # The lane's conversation: the reset segment the receipt now names, else the chat itself.
    head = SessionRef('fixture', warm.persistence.bindings.receipt(ref.session_id).entry['session_id']
                      if history == 'reset' else ref.session_id)

    telegram = _source()
    with monkeypatch.context() as patch:
        if handed_off_by == 'an older build':
            _as_an_older_build(patch)
        route = await _handoff(runner, warm, ref.session_id, telegram)
    assert warm.logical_owner(runner.session_store.lookup_by_session_key(route).session_id) == head.session_id
    if handed_off_by == 'this build':
        # The Desktop that ran /handoff still holds the chat open.
        warm.authorize(owner, ref, 'session:read')
        if history == 'reset':  # its pre-/new segment is the lane's history now
            warm.authorize(owner, ref, 'session:control')  # Teknium's ruling: writable, detached off the lane
        else:
            warm.authorize(owner, ref, 'session:control')
            assert transcript_target(warm, ref) == warm.physical_target(ref)

    cold = await initialize_session_authority(_Runner(tmp_path), profile_id='fixture', instance_id='cold')
    # A browser Webapp viewer: never a native legacy transport, so legacy adoption is not its way in.
    webapp = SessionActor('webapp', 'fixture', frozenset({'session:read', 'session:control'}), 'browser')
    assert resolve_titled_session(cold, webapp, 'Bot Chat') == head
    cold.authorize(webapp, head, 'session:control')  # pin, rename, archive

    live = cold.sessions[head.session_id]
    assert (live.source.platform, live.route) == (Platform.TELEGRAM, route)
    assert not _receipt_held(cold, ref.session_id)
    tip = session_row(cold.persistence, cold.physical_target(head))
    assert json.loads(tip['origin_json'])['platform'] == 'telegram'
    if history == 'reset':  # the earlier segment opens off that lane
        cold.authorize(webapp, ref, 'session:read')
        assert cold.sessions[ref.session_id].detached  # Teknium's ruling: off that lane, on its own key
        cold.authorize(webapp, ref, 'session:control')  # Teknium's ruling: writable, detached off the lane


@pytest.mark.asyncio
async def test_a_receipt_whose_current_segment_is_still_local_is_never_released(tmp_path, monkeypatch):
    """An older build handed off a chat's FIRST segment after a local ``/new``: that row moved, but
    the receipt names the post-``/new`` segment, still local. Releasing it would leave that
    transcript reachable from nowhere, so the boot heal keeps it and the conversation still opens."""
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    runner = _Runner(tmp_path)
    warm = await initialize_session_authority(runner, profile_id='fixture', instance_id='warm')
    owner = SessionActor('owner', 'fixture', frozenset({'session:create', 'session:read', 'session:control'}), 'socket')
    ref = create_local_session(warm, owner, {'request_id': 'chat', 'source': 'gui', 'cwd': str(tmp_path),
                                             'model': 'frozen', 'toolsets': []})
    runner.session_store.reset_session(warm.sessions[ref.session_id].route)
    head = warm.persistence.bindings.receipt(ref.session_id).entry['session_id']
    store, telegram = runner.session_store, _source()
    with monkeypatch.context() as patch:  # the older build's watcher: switch_session(route, <the id>)
        _as_an_older_build(patch)
        store.get_or_create_session(telegram)
        store.switch_session(store._generate_session_key(telegram), ref.session_id, preserve_prompt_pin=False)

    cold = await initialize_session_authority(_Runner(tmp_path), profile_id='fixture', instance_id='cold')
    assert cold.persistence.bindings.receipt(ref.session_id).entry['session_id'] == head
    assert session_row(cold.persistence, head)['source'] == 'gui'


@pytest.mark.asyncio
async def test_acp_stop_preserves_a_chat_handed_off_during_the_sweep(tmp_path, monkeypatch):
    """The stop reads every pair before its first write, so a ``/handoff`` can retire a receipt in
    between: the end it had already queued for that chat stamps nothing, and the lane keeps it."""
    from gateway.session_acp_lifecycle import end_idle_acp_sessions
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    from persistence.sqlite.authority import _local

    runner = _Runner(tmp_path)
    authority = await initialize_session_authority(runner, profile_id='fixture', instance_id='warm')
    owner = SessionActor('owner', 'fixture', frozenset({'session:create', 'session:read', 'session:control'}), 'socket')
    refs = [create_local_session(authority, owner, {'request_id': f'acp-{n}', 'source': 'acp', 'cwd': str(tmp_path),
                                                    'model': 'frozen', 'toolsets': []}) for n in range(2)]
    rows = {str(ref.session_id): authority.persistence.bindings.receipt(ref.session_id).entry['session_id'] for ref in refs}
    store, telegram, real_end = runner.session_store, _source(), _local.end_idle_local_session
    order, moved = [], []

    def end_then_hand_off(holder, **kwargs):
        ended = real_end(holder, **kwargs)
        order.append(str(kwargs['session_id']))
        if not moved:
            # The first end committed; the in-flight /handoff of the chat the sweep has not reached yet
            # lands now, and its receipt is retired with the conversation.
            other = next(ref for ref in refs if str(ref.session_id) != order[0])
            moved.append(other)
            store.get_or_create_session(telegram)
            store.switch_session(store._generate_session_key(telegram), other.session_id, preserve_prompt_pin=False)
        return ended

    monkeypatch.setattr(_local, 'end_idle_local_session', end_then_hand_off)
    assert end_idle_acp_sessions(authority) == 1
    kept = moved[0]
    ended = next(ref for ref in refs if ref is not kept)
    assert session_row(authority.persistence, rows[str(ended.session_id)])['end_reason'] == 'acp_disconnect'
    assert not _receipt_held(authority, kept.session_id), 'the hand-off retired the local receipt'
    row = session_row(authority.persistence, rows[str(kept.session_id)])
    assert (row['ended_at'], row['end_reason']) == (None, None), 'the lane keeps the chat it was handed'
    assert str(store.get_or_create_session(telegram).session_id) == str(kept.session_id)


async def _handed_off_bot_chat(tmp_path):
    """A Bot Chat the Desktop minted and a ``/handoff`` moved to Telegram, still open in that Desktop."""
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    runner = _Runner(tmp_path)
    warm = await initialize_session_authority(runner, profile_id='fixture', instance_id='warm')
    owner = SessionActor('owner', 'fixture', frozenset({'session:create', 'session:read', 'session:control',
                                                     'session:submit'}), 'socket')
    ref = create_local_session(warm, owner, {'request_id': 'bot-chat', 'source': 'gui', 'cwd': str(tmp_path),
                                             'model': 'frozen', 'toolsets': []})
    warm.persistence.sessions.set_title(ref.session_id, 'Bot Chat')
    telegram = _source()
    route = await _handoff(runner, warm, ref.session_id, telegram)
    warm.authorize(owner, ref, 'session:control')
    return runner, warm, owner, ref, telegram, route


@pytest.mark.asyncio
async def test_a_handed_off_bot_chat_stays_the_bots_chat_while_its_lane_holds_it(tmp_path):
    """Bot Mode's one canonical chat per profile: a Bot or cron delivery after the restart goes to
    the handed-off Bot Chat on its lane; it is never renamed aside for a freshly minted one."""
    from gateway.session_authority import initialize_session_authority
    from gateway.session_bot import _target, displaceable_bot_chat
    from gateway.session_local_title import resolve_titled_session
    _runner, _warm, owner, ref, _telegram, route = await _handed_off_bot_chat(tmp_path)
    cold = await initialize_session_authority(_Runner(tmp_path), profile_id='fixture', instance_id='cold')
    assert displaceable_bot_chat(cold, cold.persistence.sessions.get_by_title('Bot Chat')) is None
    target, live, entry = await _target(cold, owner)
    assert target == ref and live.route == route == entry.session_key
    assert resolve_titled_session(cold, owner, 'Bot Chat') == ref
    assert session_row(cold.persistence, ref.session_id)['title'] == 'Bot Chat'


async def _bot_row(authority, actor):
    """What the Desktop Bots row reads for the profile: the roster's ``canonical_session`` (the
    ``profiles.list`` reader of that profile's store) and the registry lookup ``session.list
    title="Bot Chat"`` its click runs. ``canonical-chat.ts`` refuses to mint when the lookup is
    empty but the roster names a chat, so the two must agree."""
    from pathlib import Path
    from gateway.session_controls import AuthorityConnection
    from tui_gateway.server import _profile_session_fields
    from tui_gateway.profile_roster_cache import invalidate
    from persistence_assembly import store_location
    invalidate()
    roster = {}
    _profile_session_fields(roster, Path(store_location(authority.persistence.scope)).parent)
    canonical = roster['canonical_session']
    listed = await AuthorityConnection(authority, object(), {'user_id': actor.subject}).list_sessions(
        None, {'title': 'Bot Chat', 'include_hidden': True, 'limit': 50})
    found = [row['id'] for row in listed['sessions']]
    assert (canonical and canonical['id']) == (found[0] if found else None), (canonical, found)
    return found[0] if found else None


@pytest.mark.asyncio
@pytest.mark.parametrize('door', ['Desktop create', 'Bot delivery'])
async def test_a_handed_off_bot_chat_whose_lane_moved_on_is_moved_aside(tmp_path, door):
    """After the platform's own ``/new`` the handed-off chat is that lane's history: the canonical
    title moves aside at once, so the Bots row's roster and its registry lookup agree at every step
    (warm, cold) and its click mints a fresh Bot Chat; the Desktop still viewing the old one is
    detached onto its own key (Teknium's ruling: still writable, never reaching the chat)."""
    from gateway.session_authority import initialize_session_authority
    from gateway.session_bot import _target
    from gateway.session_controls import AuthorityConnection
    runner, warm, owner, ref, telegram, route = await _handed_off_bot_chat(tmp_path)
    assert await _bot_row(warm, owner) == ref.session_id
    runner.session_store.reset_session(route)  # Telegram's /new
    assert await _bot_row(warm, owner) is None
    newer = warm.register(telegram)
    assert newer != ref and warm.sessions[newer.session_id].route == route
    assert warm.sessions[ref.session_id].detached and warm.agent(ref) is None
    warm.authorize(owner, ref, 'session:control')  # Teknium's ruling: writable, detached off the lane

    cold_runner = _Runner(tmp_path)
    cold = await initialize_session_authority(cold_runner, profile_id='fixture', instance_id='cold')
    cold_runner._adapter_for_source = lambda source: cold_runner.adapters.get(source.platform)
    cold_runner._cached_agent_for = lambda route: None
    assert await _bot_row(cold, owner) is None
    if door == 'Desktop create':  # the click: nothing found, so it mints
        opened = await AuthorityConnection(cold, object(), {'user_id': owner.subject}).create(
            None, {'title': 'Bot Chat', 'request_id': 'bot-chat-2', 'source': 'gui', 'cwd': str(tmp_path),
                   'model': 'frozen', 'toolsets': [], 'hidden': True})
        fresh = opened['session_id']
    else:  # the bot's own delivery, as the Desktop's principal (whose roster reads it)
        from gateway.session_contract import SessionActor
        desktop = AuthorityConnection(cold, object(), {'user_id': owner.subject}).actor
        fresh = (await _target(cold, SessionActor(desktop.subject, 'fixture', owner.capabilities, 'socket')))[0].session_id
    assert fresh not in (ref.session_id, newer.session_id)
    assert await _bot_row(cold, owner) == fresh
    moved = session_row(cold.persistence, ref.session_id)
    assert moved['title'] == f'Bot Chat (telegram {ref.session_id})' and not moved['hidden']


@pytest.mark.asyncio
async def test_a_second_chat_handed_off_to_the_same_home_chat_supersedes_the_first(tmp_path):
    """Desktop A handed off its Bot Chat H to the Telegram home chat; Desktop B then hands off its
    own open chat Y there. The lane names Y now: H is history, detached for the Desktop still
    viewing it (a Stop or turn through it would act on Y), and its canonical title moves aside."""
    from gateway.session_authority import initialize_session_authority
    from gateway.session_local import create_local_session
    runner, warm, owner, ref, telegram, route = await _handed_off_bot_chat(tmp_path)
    other = create_local_session(warm, owner, {'request_id': 'other-chat', 'source': 'gui', 'cwd': str(tmp_path),
                                               'model': 'frozen', 'toolsets': []})
    warm.authorize(owner, other, 'session:control')
    assert await _handoff(runner, warm, other.session_id, telegram) == route
    assert warm.logical_owner(runner.session_store.lookup_by_session_key(route).session_id) == other.session_id
    warm.authorize(owner, other, 'session:submit')
    warm.authorize(owner, ref, 'session:submit')  # Teknium's ruling: writable, detached off the lane
    assert warm.agent(ref) is None
    assert await _bot_row(warm, owner) is None

    # H handed off there again: the lane names H once more, and Y is the one that is history now.
    await _handoff(runner, warm, ref.session_id, telegram)
    warm.authorize(owner, ref, 'session:submit')
    warm.authorize(owner, other, 'session:submit')  # Teknium's ruling: writable, detached off the lane

    cold = await initialize_session_authority(_Runner(tmp_path), profile_id='fixture', instance_id='cold')
    cold.authorize(owner, ref, 'session:control')
    cold.authorize(owner, other, 'session:read')
    cold.authorize(owner, other, 'session:control')  # Teknium's ruling: writable, detached off the lane


@pytest.mark.asyncio
async def test_the_bots_own_bot_chat_after_a_reset_handoff_and_the_lanes_new_is_replaced(tmp_path):
    """The Bot Chat a delivery minted (its automatic creation id), reset locally, handed off, then the
    platform's ``/new``: the next delivery mints the next generation. The handed-off creation row
    (its name went to the head) is spent, never reused as an unfinished creation."""
    from gateway.session_authority import initialize_session_authority
    from gateway.session_bot import _target
    from gateway.session_contract import SessionActor
    runner = _Runner(tmp_path)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    runner._cached_agent_for = lambda route: None
    warm = await initialize_session_authority(runner, profile_id='fixture', instance_id='warm')
    owner = SessionActor('owner', 'fixture', frozenset({'session:create', 'session:read', 'session:control',
                                                     'session:submit'}), 'socket')
    first = (await _target(warm, owner))[0]
    runner.session_store.reset_session(warm.sessions[first.session_id].route)
    telegram = _source()
    route = await _handoff(runner, warm, first.session_id, telegram)
    head = runner.session_store.lookup_by_session_key(route).session_id
    assert warm.persistence.sessions.get_by_title('Bot Chat').session_id == head
    runner.session_store.reset_session(route)  # Telegram's /new
    fresh = (await _target(warm, owner))[0].session_id
    assert fresh not in (first.session_id, head)
    assert warm.persistence.sessions.get_by_title('Bot Chat').session_id == fresh


@pytest.mark.asyncio
@pytest.mark.parametrize('lands', ['after the title read', 'before the displace write'])
async def test_a_delivery_racing_the_lanes_new_mints_the_fresh_bot_chat(tmp_path, monkeypatch, lands):
    """The lane's ``/new`` frees the handed-off Bot Chat's title from the store's worker thread,
    outside the titled-create lock. A delivery it lands in the middle of still lands in exactly one
    canonical Bot Chat, a fresh one, instead of failing on the title that vanished under it."""
    from gateway import session_bot
    from gateway.session_persistence import authority_persistence
    runner, warm, owner, ref, _telegram, route = await _handed_off_bot_chat(tmp_path)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    runner._cached_agent_for = lambda route: None
    release, displaceable = session_bot.release_superseded_bot_chat, session_bot.displaceable_bot_chat
    if lands == 'before the displace write':  # the /new switched the lane; its rename is still pending
        monkeypatch.setattr(session_bot, 'release_superseded_bot_chat', lambda *_args: None)
        runner.session_store.reset_session(route)
    seen = []

    def racing(authority, row, subject=None):
        found = displaceable(authority, row, subject)
        seen.append(found)
        if lands == 'after the title read' and len(seen) == 1:
            runner.session_store.reset_session(route)  # the lane held it when the delivery read it
        elif lands == 'before the displace write' and len(seen) == 2:  # under the lock
            release(authority_persistence(warm), runner.session_store, route, ref.session_id)
        return found
    monkeypatch.setattr(session_bot, 'displaceable_bot_chat', racing)
    fresh = (await session_bot._target(warm, owner))[0].session_id
    assert fresh != ref.session_id
    assert warm.persistence.sessions.get_by_title('Bot Chat').session_id == fresh
    assert session_row(warm.persistence, ref.session_id)['title'] == f'Bot Chat (telegram {ref.session_id})'


def _resume_gateway(runner, authority):
    """The platform's ``/resume`` handler (``GatewayRunner._handle_resume_command``) on the real store,
    run by an admin (``--all`` widens it to other conversations on the same platform)."""
    from gateway.run import GatewayRunner
    from gateway.session_persistence import authority_persistence

    class _Gateway(GatewayRunner):
        persistence = None  # the authority's storage interface handle, set below

    gateway = object.__new__(_Gateway)
    gateway.adapters, gateway.config, gateway._voice_mode, gateway._running_agents = {}, runner.config, {}, {}
    gateway._session_db, gateway.session_store = authority_persistence(authority), runner.session_store
    gateway.persistence = authority_persistence(authority)
    gateway.session_authority = authority
    gateway._is_user_authorized = gateway._resume_caller_is_admin = lambda _source: True
    return gateway


@pytest.mark.asyncio
async def test_a_platform_resume_of_a_local_conversation_continues_its_current_head(tmp_path):
    """Only an explicit handoff can move a local chat to Telegram. After a local ``/new``,
    the handoff carries the receipt's current segment, which a later platform resume by title
    must continue, still writable after a restart."""
    from gateway.platforms.event import MessageEvent
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor, SessionRef
    from gateway.session_local import create_local_session
    from gateway.session_local_title import resolve_titled_session
    runner = _Runner(tmp_path)
    warm = await initialize_session_authority(runner, profile_id='fixture', instance_id='warm')
    owner = SessionActor('owner', 'fixture', frozenset({'session:create', 'session:read', 'session:control'}), 'socket')
    ref = create_local_session(warm, owner, {'request_id': 'bot-chat', 'source': 'gui', 'cwd': str(tmp_path),
                                             'model': 'frozen', 'toolsets': []})
    warm.persistence.sessions.set_title(ref.session_id, 'Bot Chat')
    runner.session_store.reset_session(warm.sessions[ref.session_id].route)
    head = SessionRef('fixture', warm.persistence.bindings.receipt(ref.session_id).entry['session_id'])
    telegram = _source()
    route = runner.session_store._generate_session_key(telegram)
    gateway = _resume_gateway(runner, warm)
    await gateway._handle_resume_command(MessageEvent(text='/resume --all Bot Chat', source=telegram))
    assert runner.session_store.lookup_by_session_key(route) is None
    assert warm.persistence.bindings.receipt(ref.session_id).entry['session_id'] == head.session_id
    await _handoff(runner, warm, ref.session_id, telegram)
    runner.session_store.reset_session(route)
    assert runner.session_store.peek_session_id(route) != head.session_id
    # The lane's /new moves the canonical title aside for the next Bot Chat.
    title = f'Bot Chat (telegram {head.session_id})'
    assert warm.persistence.sessions.get_title(head.session_id) == title
    reply = await gateway._handle_resume_command(MessageEvent(text=f'/resume --all {title}', source=telegram))
    assert runner.session_store.lookup_by_session_key(route).session_id == head.session_id, reply

    cold = await initialize_session_authority(_Runner(tmp_path), profile_id='fixture', instance_id='cold')
    cold.authorize(owner, head, 'session:control')
    assert resolve_titled_session(cold, owner, title) == head
    assert cold.sessions[head.session_id].route == route


@pytest.mark.asyncio
@pytest.mark.parametrize('opened', ['followed by the Desktop', 'a viewer after a restart', 'the lane after a restart'])
@pytest.mark.parametrize('takeover', ['another chat handed off', "the platform's /new"])
@pytest.mark.parametrize('door', ['/handoff', 'platform /resume'])
@pytest.mark.parametrize('history', ['plain', 'reset'])
async def test_a_moved_conversation_stays_writable_once_its_lane_is_taken_over(tmp_path, history, door, takeover,
                                                                             opened):
    """Bot Chat X (``reset``: a local ``/new`` moved it to X2) moves onto a Telegram lane, which
    continues its head, writable there. Once that lane is taken over (another chat handed off to
    it, or the platform's ``/new`` and its next inbound) the head is the lane's history, however it
    was mounted: the Desktop that followed it, a viewer or the lane's inbound after a restart. Its
    route was the lane's, so it detaches onto its own key (Teknium's ruling): read, submit and control
    stay open and act on it alone, warm and after a restart."""
    from gateway.platforms.event import MessageEvent
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor, SessionRef
    from gateway.session_local import create_local_session
    runner = _Runner(tmp_path)
    warm = await initialize_session_authority(runner, profile_id='fixture', instance_id='warm')
    owner = SessionActor('owner', 'fixture', frozenset({'session:create', 'session:read', 'session:control',
                                                     'session:submit'}), 'socket')
    ref = create_local_session(warm, owner, {'request_id': 'bot-chat', 'source': 'gui', 'cwd': str(tmp_path),
                                             'model': 'frozen', 'toolsets': []})
    warm.persistence.sessions.set_title(ref.session_id, 'Bot Chat')
    if history == 'reset':
        runner.session_store.reset_session(warm.sessions[ref.session_id].route)
    head = SessionRef('fixture', warm.persistence.bindings.receipt(ref.session_id).entry['session_id'])
    telegram = _source()
    if door == '/handoff':
        route = await _handoff(runner, warm, ref.session_id, telegram)
    else:
        # Release the local receipt via /handoff first: a platform admin can only resume
        # sessions already on that platform. Move on so /resume must actually repoint it.
        route = await _handoff(runner, warm, ref.session_id, telegram)
        runner.session_store.reset_session(route)
        assert runner.session_store.peek_session_id(route) != head.session_id
        await _resume_gateway(runner, warm)._handle_resume_command(
            MessageEvent(text=f'/resume --all Bot Chat (telegram {head.session_id})', source=telegram))
    assert runner.session_store.lookup_by_session_key(route).session_id == head.session_id
    if opened != 'followed by the Desktop':
        runner = _Runner(tmp_path)
        warm = await initialize_session_authority(runner, profile_id='fixture', instance_id='restarted')
    if opened == 'a viewer after a restart':
        warm.authorize(owner, head, 'session:read')
    warm.register(telegram)  # the lane's next inbound
    warm.authorize(owner, head, 'session:submit')  # the lane's conversation: writable there

    if takeover == 'another chat handed off':
        other = create_local_session(warm, owner, {'request_id': 'other-chat', 'source': 'gui',
                                                   'cwd': str(tmp_path), 'model': 'frozen', 'toolsets': []})
        await _handoff(runner, warm, other.session_id, telegram)
    else:
        runner.session_store.reset_session(route)
        warm.register(telegram)
    assert warm.logical_owner(runner.session_store.lookup_by_session_key(route).session_id) != head.session_id

    cold = await initialize_session_authority(_Runner(tmp_path), profile_id='fixture', instance_id='cold')
    for authority in (warm, cold):
        authority.authorize(owner, head, 'session:read')
        for capability in ('session:submit', 'session:control'):
            authority.authorize(owner, head, capability)  # Teknium's ruling: writable, detached off the lane
        assert authority.agent(head) is None  # never the lane's running agent


@pytest.mark.asyncio
async def test_a_moved_conversation_mounted_by_startup_recovery_stays_writable_once_its_lane_is_taken_over(
        tmp_path, monkeypatch):
    """Bot Chat A moves onto a Telegram chat and stays there for months: its idle local routing entry
    is pruned (``session_store_max_age_days``). A restart finds the lane's input still queued, so
    startup recovery is what mounts A, and the lane's next inbound reuses that mount. Once another
    chat is handed off to the lane, A is its history, detached: a viewer's turn runs on A alone."""
    from datetime import datetime, timedelta
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.event import MessageEvent
    from gateway.run import GatewayRunner
    from gateway.run_runtime import recover_profile_native_sessions
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_ingress_context import native_callback, register_transport_home
    from gateway.session_local import create_local_session
    from tests.gateway.test_command_bypass_active_session import _StubAdapter
    monkeypatch.setenv('TELEGRAM_ALLOWED_USERS', '42')
    monkeypatch.setattr('gateway.run._hermes_home', tmp_path)

    def boot():
        runner = GatewayRunner(GatewayConfig(multiplex_profiles=False, sessions_dir=tmp_path / 'sessions'))
        adapter = _StubAdapter(PlatformConfig(enabled=True, token='fixture'), Platform.TELEGRAM)
        adapter.gateway_runner, runner.adapters = runner, {Platform.TELEGRAM: adapter}
        register_transport_home(runner, None, tmp_path)
        return runner, adapter.build_source(chat_id='42', chat_type='dm', user_id='42')

    def chat(authority, title):
        ref = create_local_session(authority, owner, {'request_id': title, 'source': 'gui', 'cwd': str(tmp_path),
                                                      'model': 'frozen', 'toolsets': []})
        authority.persistence.sessions.set_title(ref.session_id, title)
        return ref

    runner, telegram = boot()
    warm = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='warm')
    warm._schedule = lambda ref: None
    owner = SessionActor('owner', warm.profile_id, frozenset({'session:create', 'session:read', 'session:control',
                                                           'session:submit'}), 'socket')
    a = chat(warm, 'Chat A')
    route = await _handoff(runner, warm, a.session_id, telegram)
    queued = MessageEvent(text='still queued at the restart', source=telegram, message_id='queued')
    with native_callback(runner, queued, tmp_path):
        assert (await warm.admit_native(queued)).ref == a
    store = runner.session_store
    for entry in store._entries.values():
        if entry.session_key != route:
            entry.updated_at = datetime.now() - timedelta(days=120)
    assert store.prune_old_entries(90) == 1
    store.close_all_db_handles()

    runner, telegram = boot()
    try:
        cold = await initialize_session_authority(runner, profile_id=warm.profile_id, instance_id='restarted')
        cold._schedule = lambda ref: None
        assert await recover_profile_native_sessions(runner, cold) == {a.session_id: 'ready'}
        cold.register(telegram)
        cold.authorize(owner, a, 'session:submit')  # the lane's conversation: writable there
        await _handoff(runner, cold, chat(cold, 'Chat B').session_id, telegram)
        cold.authorize(owner, a, 'session:read')
        for capability in ('session:submit', 'session:control'):
            cold.authorize(owner, a, capability)  # Teknium's ruling: writable, detached off the lane
        assert cold.sessions[a.session_id].detached and cold.agent(a) is None  # never the lane's
    finally:
        runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_moved_conversation_resumed_on_another_chat_moves_there(tmp_path):
    """Bot Chat A moves onto Telegram chat 4242, chat B is handed off there in turn (A is that chat's
    history now), then an admin's ``/resume --all Chat A`` brings A to chat 77. Its mount follows it:
    a turn or a Stop through it acts on chat 77, never on B, which holds 4242; and once chat 77 moves
    on (its ``/new``) A is that chat's history, detached again."""
    from gateway.platforms.event import MessageEvent
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    runner = _Runner(tmp_path)
    warm = await initialize_session_authority(runner, profile_id='fixture', instance_id='warm')
    owner = SessionActor('owner', 'fixture', frozenset({'session:create', 'session:read', 'session:control',
                                                     'session:submit'}), 'socket')

    def chat(title):
        ref = create_local_session(warm, owner, {'request_id': title, 'source': 'gui', 'cwd': str(tmp_path),
                                                 'model': 'frozen', 'toolsets': []})
        warm.persistence.sessions.set_title(ref.session_id, title)
        return ref

    first, second = _source(), _source(chat_id='77')
    a = chat('Chat A')
    await _handoff(runner, warm, a.session_id, first)
    await _handoff(runner, warm, chat('Chat B').session_id, first)
    warm.authorize(owner, a, 'session:submit')  # Teknium's ruling: writable, detached off the lane
    assert warm.sessions[a.session_id].detached and warm.agent(a) is None  # never chat 4242's
    await _resume_gateway(runner, warm)._handle_resume_command(
        MessageEvent(text='/resume --all Chat A', source=second))
    route = runner.session_store._generate_session_key(second)
    assert runner.session_store.lookup_by_session_key(route).session_id == a.session_id
    warm.register(second)  # that chat's next inbound
    warm.authorize(owner, a, 'session:submit')
    live = warm.sessions[a.session_id]
    assert (live.source.chat_id, live.route) == ('77', route)

    runner.session_store.reset_session(route)
    warm.register(second)
    for capability in ('session:submit', 'session:control'):
        warm.authorize(owner, a, capability)  # Teknium's ruling: writable, detached off the lane
    assert warm.sessions[a.session_id].route != route and warm.agent(a) is None  # never chat 77's


@pytest.mark.asyncio
async def test_a_moved_receipt_with_a_malformed_lineage_never_stops_the_boot(tmp_path, monkeypatch):
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    from tests.fixtures.storage_holder import policy_key, raw_holder
    runner = _Runner(tmp_path)
    warm = await initialize_session_authority(runner, profile_id='fixture', instance_id='warm')
    owner = SessionActor('owner', 'fixture', frozenset({'session:create', 'session:read', 'session:control'}), 'socket')
    ref = create_local_session(warm, owner, {'request_id': 'chat', 'source': 'gui', 'cwd': str(tmp_path),
                                             'model': 'frozen', 'toolsets': []})
    with monkeypatch.context() as patch:
        _as_an_older_build(patch)
        await _handoff(runner, warm, ref.session_id, _source())
    key = policy_key(ref.session_id)
    raw_holder(warm.persistence)._execute_write(lambda conn: conn.execute(
        "UPDATE state_meta SET value=json_set(value, '$.lineage', json(?)) WHERE key=?",
        (json.dumps([ref.session_id, {}]), key)))
    cold = await initialize_session_authority(_Runner(tmp_path), profile_id='fixture', instance_id='cold')
    assert cold.persistence.bindings.binding_marks(ref.session_id).policy


def _serve(tmp_path, monkeypatch):
    """A multiplexed gateway's homes: the default profile and a named ``bot`` profile, each with its
    own ``state.db``; ``bot`` delivers to a Telegram home channel."""
    from pathlib import Path
    root = tmp_path / '.hermes'
    bot = root / 'profiles' / 'bot'
    bot.mkdir(parents=True, mode=0o700)
    (bot / 'config.yaml').write_text(
        'platforms:\n  telegram:\n    enabled: true\n    token: fixture\n'
        '    home_channel: {platform: telegram, chat_id: "-1001", name: Bot Home}\n')
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)  # the profiles root is HOME-anchored
    monkeypatch.setenv('HERMES_HOME', str(root))
    return root, bot


async def _boot(root, bot, policy):
    """One gateway process: a real runner whose runtime builds one authority per served home."""
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.run_runtime import initialize_gateway_runtime
    config = GatewayConfig(**policy)
    config.multiplex_profiles = True
    config._runtime_profile_homes = (('default', root), ('bot', bot))
    runner = GatewayRunner(config)
    await initialize_gateway_runtime(runner)
    return runner


def _shutdown(runner):
    for authority in list(runner.session_authorities):
        authority.persistence.close()
    runner.session_store.close_all_db_handles()
    runner.close_all_session_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('policy, thread_id, suffix', [
    ({}, None, ':system:handoff'),
    ({'group_sessions_per_user': False}, None, ''),
    ({'thread_sessions_per_user': True}, '42', ':42:system:handoff'),
])
@pytest.mark.parametrize('handed_off_by', ['this build', 'an older build'])
async def test_a_named_profiles_handed_off_bot_chat_opens_on_its_lane_after_a_restart(
        tmp_path, monkeypatch, handed_off_by, policy, thread_id, suffix):
    """The reporter's topology: a named bot profile under a multiplexed gateway. The chat lives in
    that profile's own store, the handoff watcher's ``_process_handoff`` runs in its scope and keys
    the lane ``agent:bot:...``; after a restart the Webapp still finds and opens it there."""
    import sqlite3
    from unittest.mock import AsyncMock
    from gateway.config import Platform
    from gateway.run import _async_profile_runtime_scope
    from gateway.runtime_ownership import process_ownership
    from gateway.session_authorities import active_authority
    from gateway.session_contract import SessionActor
    from gateway.session_local import create_local_session
    from gateway.session_local_recovery import transcript_target
    from gateway.session_local_title import resolve_titled_session
    from persistence.sqlite.conversation._store.local_migration import LEGACY_PREFIX
    from tests.fixtures.storage_holder import policy_key, raw_holder

    root, bot = _serve(tmp_path, monkeypatch)
    process_ownership.reserve([root, bot])
    try:
        runner = await _boot(root, bot, policy)
        runner._profile_adapters = {'bot': {Platform.TELEGRAM: SimpleNamespace(
            create_handoff_thread=AsyncMock(return_value=thread_id))}}
        runner._handle_message = AsyncMock(return_value='')  # the synthetic handoff turn itself
        async with _async_profile_runtime_scope(bot):
            warm = active_authority(runner)
            caps = frozenset({'session:create', 'session:read', 'session:control'})
            owner = SessionActor('owner', warm.profile_id, caps, 'socket')
            ref = create_local_session(warm, owner, {'request_id': 'bot-chat', 'source': 'gui', 'cwd': str(tmp_path),
                                                     'model': 'frozen', 'toolsets': []})
            warm.persistence.sessions.set_title(ref.session_id, 'Bot Chat')
            keys = (policy_key(ref.session_id), LEGACY_PREFIX + ref.session_id)
            with raw_holder(warm.persistence)._read_ctx() as conn:
                receipt = conn.execute('SELECT key, value FROM state_meta WHERE key IN (?,?)', keys).fetchall()
            assert receipt
            await runner._process_handoff({'id': ref.session_id, 'title': 'Bot Chat', 'handoff_platform': 'telegram'},
                                          'bot')
            if handed_off_by == 'an older build':
                raw_holder(warm.persistence)._execute_write(lambda conn: conn.executemany(
                    'INSERT OR REPLACE INTO state_meta(key, value) VALUES(?,?)', [tuple(row) for row in receipt]))
            else:
                warm.authorize(owner, ref, 'session:control')  # the Desktop that ran /handoff
                assert transcript_target(warm, ref) == warm.physical_target(ref)
        _shutdown(runner)

        runner = await _boot(root, bot, policy)
        async with _async_profile_runtime_scope(bot):
            cold = active_authority(runner)
            webapp = SessionActor('webapp', cold.profile_id, frozenset({'session:read', 'session:control'}), 'browser')
            assert resolve_titled_session(cold, webapp, 'Bot Chat') == ref
            cold.authorize(webapp, ref, 'session:control')  # pin, rename, archive
            live = cold.sessions[ref.session_id]
            assert live.source.platform == Platform.TELEGRAM
            assert live.route == 'agent:bot:telegram:group:-1001' + suffix
            assert not _receipt_held(cold, ref.session_id)
        _shutdown(runner)
        with sqlite3.connect(root / 'state.db') as conn:  # never the default profile's store
            assert conn.execute('SELECT 1 FROM sessions WHERE id=?', (ref.session_id,)).fetchone() is None
    finally:
        for home in (root, bot):
            process_ownership.release(home)
