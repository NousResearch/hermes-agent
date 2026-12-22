"""A Bot Chat the awareness path mints opens like one New Agent creation mints: born hidden in the
creating write, titled ``Bot Chat``, and its first admitted input is the bot's intro prompt, so the
alert queued behind it lands after the bot introduced itself (never a bare chat without its intro)."""
from types import SimpleNamespace

import pytest
import pytest_asyncio

from tests.fixtures.storage_read import session_row


async def _start_authority(tmp_path, instance_id='fixture'):
    from gateway.config import GatewayConfig
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority

    store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    runner = SimpleNamespace(session_store=store, _session_db=store.persistence, adapters={}, _draining=False,
                             _evict_cached_agent=lambda route: None)
    runner._adapter_for_source = lambda source: runner.adapters.get(source.platform)
    return await initialize_session_authority(runner, profile_id='default', instance_id=instance_id)


@pytest_asyncio.fixture
async def authority(tmp_path, monkeypatch):
    from gateway import run

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr(run, '_load_gateway_config',
                        lambda *_path: {'platform_toolsets': {'cli': []}, 'model': {'default': 'fixture'}})
    authority = await _start_authority(tmp_path)
    try:
        yield authority
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_a_minted_bot_chat_is_born_hidden_and_opens_with_the_intro(authority, monkeypatch):
    from bots.roster_probe import BOT_INTRO_PROMPT
    from gateway.session_cron import _canonical_bot_chat_tip

    hidden_writes = []
    sessions = authority.persistence.sessions
    original = sessions.set_hidden
    monkeypatch.setattr(sessions, 'set_hidden', lambda sid, value: hidden_writes.append(sid) or original(sid, value))
    submitted = []
    real_submit = authority.submit

    async def submit(actor, request, **kw):
        submitted.append(request)
        return await real_submit(actor, request, **kw)

    monkeypatch.setattr(authority, 'submit', submit)

    chat = await _canonical_bot_chat_tip(authority)
    row = session_row(authority.persistence, chat)
    assert row['title'] == 'Bot Chat' and row['hidden']
    assert hidden_writes == [chat]
    assert [(r.ref.session_id, r.payload['text']) for r in submitted] == [(chat, BOT_INTRO_PROMPT)]

    # The next post finds the chat by its name: no second chat, no second intro.
    assert await _canonical_bot_chat_tip(authority) == chat
    assert len(submitted) == 1


@pytest.mark.asyncio
async def test_automatic_bot_chat_does_not_divert_alerts_from_a_later_home(authority, monkeypatch):
    from awareness.session import resolve_target
    from gateway.session_cron import _canonical_bot_chat_tip
    from persistence.conversation.sessions import NewSession
    from persistence.core.identity import SessionId

    store = authority.persistence
    assert await _canonical_bot_chat_tip(authority)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:abc")
    monkeypatch.setenv("TELEGRAM_HOME_CHANNEL", "4242")
    assert resolve_target(store).platform == "telegram"
    store.sessions.create(NewSession(session_id=SessionId("real-desktop"), source="gui"))
    assert resolve_target(store).chat


@pytest.mark.asyncio
async def test_a_bot_chat_title_held_by_an_unadoptable_api_row_is_moved_aside(authority):
    """An ``api_`` row an older gateway minted holds the title: like the Bot Chat door
    (``session_bot._target``), the awareness path moves it aside and mints a fresh hidden chat
    instead of returning that row, which every delivery would be refused by for good."""
    from gateway.session_cron import _canonical_bot_chat_tip
    from tests.fixtures.storage_read import session_row as row_of
    from tests.fixtures.storage_seed import seed_session

    db = authority.persistence
    seed_session(db, 'api_legacy_123', 'api_server')
    db.sessions.set_title('api_legacy_123', 'Bot Chat')
    chat = await _canonical_bot_chat_tip(authority)
    assert chat and chat != 'api_legacy_123'
    assert row_of(db, chat)['title'] == 'Bot Chat' and row_of(db, chat)['hidden']
    assert row_of(db, 'api_legacy_123')['title'] != 'Bot Chat'
    assert await _canonical_bot_chat_tip(authority) == chat


def _intro_admissions(authority, chat):
    from gateway.session_intro import is_intro_admission
    return [a.request_id for a in authority.persistence.admissions.list(session_id=chat, pending_only=False)
            if is_intro_admission({'request_id': a.request_id})]


@pytest.mark.asyncio
async def test_an_intro_refused_after_the_chat_is_titled_is_admitted_on_the_next_attempt(authority, monkeypatch):
    """A draining gateway refuses the intro after the chat is titled: the next lookup finds the chat by its
    title and still admits the intro first, under the same stable id, and only once."""
    from gateway.session_cron import _canonical_bot_chat_tip
    from gateway.session_intro import BOT_CHAT_INTRO_PENDING, intro_request_id
    from persistence.core.errors import AuthorityRefusal

    real_submit = authority.submit
    refusals = [AuthorityRefusal('runtime_draining')]

    async def submit(actor, request, **kw):
        if refusals:
            raise refusals.pop()
        return await real_submit(actor, request, **kw)

    monkeypatch.setattr(authority, 'submit', submit)
    with pytest.raises(AuthorityRefusal):
        await _canonical_bot_chat_tip(authority)  # the caller posts nothing and keeps its alert
    chat = authority.persistence.sessions.get_by_title('Bot Chat').session_id
    assert _intro_admissions(authority, chat) == []

    assert await _canonical_bot_chat_tip(authority) == chat
    assert _intro_admissions(authority, chat) == [intro_request_id(chat)]
    assert BOT_CHAT_INTRO_PENDING not in (session_row(authority.persistence, chat)['model_config'] or '')
    assert await _canonical_bot_chat_tip(authority) == chat
    assert _intro_admissions(authority, chat) == [intro_request_id(chat)]


@pytest.mark.asyncio
async def test_a_restart_between_titling_and_the_intro_still_admits_it(authority):
    """The process stopped after the chat was titled and before its intro was admitted: the titled chat
    still owes it, and the next lookup admits it before any alert."""
    from gateway.session_bot import _create_bot_chat
    from gateway.session_cron import _actor, _canonical_bot_chat_tip
    from gateway.session_intro import intro_request_id

    ref = await _create_bot_chat(authority, _actor(authority, None), hidden=True, intro=True)  # no submit: stopped
    assert await _canonical_bot_chat_tip(authority) == ref.session_id
    assert _intro_admissions(authority, ref.session_id) == [intro_request_id(ref.session_id)]


@pytest.mark.asyncio
async def test_an_existing_bot_chat_that_owes_no_intro_gets_none(authority):
    """A Bot Chat minted before the mark existed, or by Desktop (which admits its own intro), is never
    given a second introduction."""
    from gateway.session_bot import _create_bot_chat
    from gateway.session_cron import _actor, _canonical_bot_chat_tip

    ref = await _create_bot_chat(authority, _actor(authority, None), hidden=True)
    assert await _canonical_bot_chat_tip(authority) == ref.session_id
    assert _intro_admissions(authority, ref.session_id) == []


@pytest.mark.asyncio
async def test_an_owed_intro_is_dropped_once_the_conversation_started_without_it(authority):
    """The owner wrote in the chat before the intro could be admitted: their conversation stands, and
    no late intro is pushed into it."""
    from gateway.session_bot import _create_bot_chat
    from gateway.session_contract import Submission
    from gateway.session_cron import _actor, _canonical_bot_chat_tip
    from gateway.session_intro import BOT_CHAT_INTRO_PENDING

    actor = _actor(authority, None)
    ref = await _create_bot_chat(authority, actor, hidden=True, intro=True)
    await authority.submit(actor, Submission(request_id='owner-first', ref=ref, payload={'text': 'hi'}, intent='queue'))
    assert await _canonical_bot_chat_tip(authority) == ref.session_id
    assert _intro_admissions(authority, ref.session_id) == []
    assert BOT_CHAT_INTRO_PENDING not in (session_row(authority.persistence, ref.session_id)['model_config'] or '')


@pytest.mark.asyncio
async def test_an_existing_chat_owing_its_intro_is_resolved_without_storage_reads_on_the_owner_loop(
        authority, monkeypatch):
    """A restart between titling and the intro: the chat is found by its title and restored for the intro
    with every storage read in a worker, never on the owner loop that serves every session."""
    import threading

    from gateway import session_local_recovery
    from gateway.session_bot import _create_bot_chat
    from gateway.session_cron import _actor, _canonical_bot_chat_tip
    from gateway.session_intro import intro_request_id

    ref = await _create_bot_chat(authority, _actor(authority, None), hidden=True, intro=True)  # no submit: stopped
    authority.sessions.pop(ref.session_id)  # the restart: not mounted until something opens it
    loop_thread, on_loop, resolving = threading.get_ident(), [], [True]
    bindings, receipt = authority.persistence.bindings, session_local_recovery.owned_receipt

    def watched(name, read):
        def call(*args, **kw):
            if resolving[0] and threading.get_ident() == loop_thread:
                on_loop.append(name)
            return read(*args, **kw)
        return call

    monkeypatch.setattr(bindings, 'binding_marks', watched('binding_marks', bindings.binding_marks))
    monkeypatch.setattr(session_local_recovery, 'owned_receipt', watched('owned_receipt', receipt))
    real_submit = authority.submit

    async def submit(actor, request, **kw):
        resolving[0] = False
        return await real_submit(actor, request, **kw)

    monkeypatch.setattr(authority, 'submit', submit)
    assert await _canonical_bot_chat_tip(authority) == ref.session_id
    assert on_loop == []
    assert _intro_admissions(authority, ref.session_id) == [intro_request_id(ref.session_id)]


@pytest.mark.asyncio
async def test_a_storage_failure_opening_the_bot_chat_is_a_retryable_error_not_a_crash(authority, monkeypatch):
    """The store fails while the Bot Chat is looked up: the post returns an error (the producer keeps its
    text), and the next attempt posts it."""
    import asyncio

    from gateway import session_cron
    from gateway.session_cron import bind_owner, post_to_bot_chat, unbind_owner
    from gateway.session_persistence import authority_persistence
    from persistence.core.errors import StoreContention

    sessions = authority.persistence.sessions
    failures, real = [StoreContention('database is locked')], sessions.get_by_title

    def get_by_title(title):
        if failures:
            raise failures.pop()
        return real(title)

    monkeypatch.setattr(sessions, 'get_by_title', get_by_title)
    posted = []  # the fixture runner has no delivery route: the admission itself is deliver_to_local_chat's
    monkeypatch.setattr(session_cron, 'deliver_to_local_chat', lambda home, chat, text, **kw: posted.append(chat))
    bind_owner(authority)
    try:
        home = authority_persistence(authority).scope.profile_dir
        error, chat = await asyncio.to_thread(post_to_bot_chat, home, 'alert', 'awareness-post:1')
        assert error and 'could not be opened' in error and chat == '' and posted == []
        error, chat = await asyncio.to_thread(post_to_bot_chat, home, 'alert', 'awareness-post:1')
        assert error is None and posted == [chat]
    finally:
        unbind_owner(authority)


@pytest.mark.asyncio
@pytest.mark.parametrize('mounted', [True, False], ids=['mounted', 'after-restart'])
async def test_a_compressed_bot_chat_is_posted_to_through_its_logical_chat(authority, tmp_path, monkeypatch, mounted):
    """Once the Bot Chat compressed, its tip is a continuation with no creation receipt of its own: the
    post is admitted on the logical chat (the receipt's), mounted or restored after a restart, while the
    producer still marks and indexes the live tip."""
    import asyncio

    from gateway import session_automation
    from gateway.session_cron import bind_owner, post_to_bot_chat, unbind_owner
    from gateway.session_persistence import authority_persistence
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage

    admitted = []

    async def admit_route_wake(runner, adapter, source, text, kind, metadata, request_id=None):
        admitted.append((source.chat_id, text, request_id))
        return True

    monkeypatch.setattr(session_automation, 'admit_route_wake', admit_route_wake)
    home = authority_persistence(authority).scope.profile_dir
    bind_owner(authority)
    try:
        error, chat = await asyncio.to_thread(post_to_bot_chat, home, 'first', 'awareness-post:1')
        assert error is None and chat
        # The gateway turn path's compression split: the routing peer re-stamped on parent and child.
        db, live, store = authority.persistence, authority.sessions[chat], authority.runner.session_store
        store._record_gateway_session_peer(chat, live.route, live.source)
        assert db.coordination.try_acquire_compression_lock(session_id=chat, holder='fixture')
        try:
            db.lineage.publish_compression_child(
                chat, CompressionChild(session_id='bot-chat-child', source=session_row(db, chat)['source']),
                [NewMessage.from_live({'role': 'assistant', 'content': 'kept'})], compression_lock_holder='fixture')
        finally:
            db.coordination.release_compression_lock(session_id=chat, holder='fixture')
        store._record_gateway_session_peer('bot-chat-child', live.route, live.source)
    finally:
        unbind_owner(authority)
    owner = authority if mounted else await _start_authority(tmp_path, 'restarted')  # nothing mounted yet
    bind_owner(owner)
    try:
        marked = []
        error, tip = await asyncio.to_thread(post_to_bot_chat, home, 'second', 'awareness-post:2',
                                             before_post=marked.append)
        assert error is None, error
        assert tip == marked[0] == 'bot-chat-child'  # the producer's mark and Inbox row follow the tip
        assert admitted[-1][1:] == ('second', 'awareness-post:2')
        assert admitted[-1][0] == admitted[0][0]  # the same chat's FIFO, not a second conversation
        assert 'bot-chat-child' not in owner.sessions and chat in owner.sessions
    finally:
        unbind_owner(owner)
        if owner is not authority:
            owner.runner.session_store.close_all_db_handles()



def _waiting_post(text):
    from awareness import posts, queue

    posts.enqueue([posts.Post(text, text, 'From Gmail')])
    with queue.transaction() as conn:
        return conn.execute('SELECT post_id FROM awareness_posts WHERE text = ?', (text,)).fetchone()[0]


def _admitting(authority, monkeypatch, gate=None, refuse=(), held=None, landed=None):
    """The owner's admission (``route_wake_identity`` replay dedupe) on the fixture runner, which has no
    delivery route: ``created`` gets ``(chat, created)`` per commit. The first one sets *held* and waits
    for *gate*, then sets *landed* once it committed; the calls numbered in *refuse* (from 1) are
    refused, admitting nothing."""
    import json

    from gateway import session_automation
    from persistence.core.errors import AuthorityRefusal

    store, created, calls = authority.persistence, [], []

    async def admit_route_wake(runner, adapter, source, text, kind, metadata, request_id=None):
        calls.append(source.chat_id)
        if len(calls) in refuse:
            raise AuthorityRefusal('admission_conflict')
        first = len(calls) == 1 and gate is not None
        if first:
            held.set()
            await gate.wait()
        _row, fresh = store.admissions.admit(epoch=authority.epoch, principal_id='cron', session_id=source.chat_id,
                                             request_id=json.dumps([kind, 'route', request_id]), payload={'text': text})
        created.append((source.chat_id, fresh))
        if first:
            landed.set()
        return True

    monkeypatch.setattr(session_automation, 'admit_route_wake', admit_route_wake)
    return created


@pytest.mark.asyncio
@pytest.mark.parametrize('refused_between', [False, True], ids=['retry', 'refused-retry-then-retry'])
async def test_a_late_admission_and_its_retry_stay_on_one_chat_when_the_title_moves(authority, monkeypatch,
                                                                                     refused_between):
    """The owner's answer times out while the post's admission is still pending (not cancelled, nothing
    visible yet), then the canonical title moves off that chat. The retry goes to the chat the post was
    bound to just before submitting; the late commit there replays it: one message, no new Bot Chat,
    one Inbox row on the original chat. A retry refused in between (before the title moved) inherited
    that binding, so its refusal never releases it: the earlier attempt's outcome is still unknown."""
    import asyncio

    from cron.inbox_messages import list_messages
    from gateway import session_cron
    from gateway.session_cron import bind_owner, unbind_owner
    from gateway.session_persistence import authority_persistence

    from awareness import queue
    from awareness.session import post_to_main_chat

    gate, held, landed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    created = _admitting(authority, monkeypatch, gate, refuse={2} if refused_between else (), held=held, landed=landed)
    normal = session_cron.DELIVERY_ANSWER_SECONDS
    store = authority.persistence
    home = authority_persistence(authority).scope.profile_dir
    pid = _waiting_post('alert')

    def post():
        return post_to_main_chat(store, 'alert', headline='alert', source='From Gmail', post_id=pid)

    bind_owner(authority)
    try:
        # Only the first attempt runs out of time (2 s, while its admission is held at the gate); every
        # other attempt has the normal deadline and is answered at once.
        monkeypatch.setattr(session_cron, 'DELIVERY_ANSWER_SECONDS', 2.0)
        error = await asyncio.to_thread(post)
        monkeypatch.setattr(session_cron, 'DELIVERY_ANSWER_SECONDS', normal)
        chat = queue.post_target(pid)
        assert held.is_set() and not landed.is_set()  # the answer timed out while the admission was pending
        assert error and 'not confirmed' in error and chat and created == []  # pending, not visible
        if refused_between:
            assert 'not confirmed' in await asyncio.to_thread(post)
            assert queue.post_target(pid) == chat and created == []  # inherited: still bound
        assert store.sessions.retitle_canonical_bot_chat(chat, f'Bot Chat (telegram {chat})')
        assert await asyncio.to_thread(post) is None
        gate.set()
        await asyncio.wait_for(landed.wait(), timeout=10)
        assert created == [(chat, True), (chat, False)]  # the late commit replays the retry's admission
        assert store.sessions.get_by_title('Bot Chat') is None  # no new title holder took a copy
        assert [r.session_id for r in list_messages(home)] == [chat]
    finally:
        unbind_owner(authority)


async def _refusing(*args, **kw):
    from persistence.core.errors import AuthorityRefusal

    raise AuthorityRefusal('admission_conflict')


def _bound(pid):
    from awareness import queue

    with queue.transaction() as conn:
        return conn.execute('SELECT chat_id FROM awareness_posts WHERE post_id = ?', (pid,)).fetchone()[0]


# Each case sets the post up and returns True when its retry must then land in the Bot Chat as it is now
# (bound to it afresh); False when the case already asserted its outcome.

async def _refused_first_attempt(authority, monkeypatch, pid, post, created):
    """The first attempt (which acquired the binding) refused outright: it releases it."""
    import asyncio

    from gateway import session_automation
    from awareness import queue

    real = session_automation.admit_route_wake

    async def refuse_once(*args, **kw):
        monkeypatch.setattr(session_automation, 'admit_route_wake', real)
        await _refusing()

    monkeypatch.setattr(session_automation, 'admit_route_wake', refuse_once)
    assert await asyncio.to_thread(post)
    old = authority.persistence.sessions.get_by_title('Bot Chat').session_id
    assert queue.post_target(pid) == '' and created == []
    assert authority.persistence.sessions.retitle_canonical_bot_chat(old, f'Bot Chat (telegram {old})')
    return True


async def _deleted_chat(authority, monkeypatch, pid, post, created):
    from awareness import queue

    assert queue.bind_post_target(pid, 'a-deleted-chat', expected='', attempt='earlier') == 'acquired'
    return True


async def _failed_before_submit(authority, monkeypatch, pid, post, created):
    import asyncio

    from awareness import queue, session

    def refuse_mark(store, chat):
        raise OSError('disk full')

    monkeypatch.setattr(session, 'mark_awareness_chat', refuse_mark)
    assert 'could not be prepared' in await asyncio.to_thread(post)
    assert queue.post_target(pid) == '' and created == []
    return False


async def _bound_elsewhere_concurrently(authority, monkeypatch, pid, post, created):
    import asyncio

    from awareness import queue

    monkeypatch.setattr(queue, 'post_target', lambda post_id: '')  # read before the other's binding
    assert queue.bind_post_target(pid, 'another-attempts-chat', expected='', attempt='other') == 'acquired'
    assert 'bound to another chat' in await asyncio.to_thread(post)
    assert _bound(pid) == 'another-attempts-chat' and created == []
    return False


async def _bound_to_the_same_chat_concurrently(authority, monkeypatch, pid, post, created):
    """Found already bound to its own chat by a concurrent attempt: shared, not owned. Its refusal
    releases nothing, and the other attempt can no longer release it either."""
    import asyncio

    from gateway import session_automation
    from gateway.session_cron import _canonical_bot_chat_tip
    from awareness import queue

    chat = await _canonical_bot_chat_tip(authority)
    assert queue.bind_post_target(pid, chat, expected='', attempt='other') == 'acquired'
    monkeypatch.setattr(queue, 'post_target', lambda post_id: '')  # read before the other's binding
    monkeypatch.setattr(session_automation, 'admit_route_wake', _refusing)
    assert 'not confirmed' in await asyncio.to_thread(post)
    queue.unbind_post_target(pid, chat, 'other')  # the other attempt's own refusal, afterwards
    assert _bound(pid) == chat and created == []
    return False


_BINDING_CASES = {'refused': _refused_first_attempt, 'deleted': _deleted_chat, 'before-submit': _failed_before_submit,
                  'concurrent': _bound_elsewhere_concurrently, 'same-target': _bound_to_the_same_chat_concurrently}


@pytest.mark.asyncio
@pytest.mark.parametrize('case', list(_BINDING_CASES))
async def test_only_a_known_outcome_lets_a_post_leave_its_bound_chat(authority, monkeypatch, case):
    """A definitive refusal of the attempt that bound the post unbinds it, so after the title moved its
    retry lands in the Bot Chat as it is now; a bound chat that was deleted is resolved afresh and the
    post bound again; a failure before submitting never binds; another attempt's binding is never
    overwritten (nothing is posted), and one found on the same chat is shared, never released."""
    import asyncio

    from gateway.session_cron import bind_owner, unbind_owner

    from awareness import queue
    from awareness.session import post_to_main_chat

    created = _admitting(authority, monkeypatch)
    store = authority.persistence
    pid = _waiting_post('alert')

    def post():
        return post_to_main_chat(store, 'alert', headline='alert', source='From Gmail', post_id=pid)

    bind_owner(authority)
    try:
        if await _BINDING_CASES[case](authority, monkeypatch, pid, post, created):
            assert await asyncio.to_thread(post) is None
            fresh = store.sessions.get_by_title('Bot Chat').session_id
            assert queue.post_target(pid) == fresh and created == [(fresh, True)]
    finally:
        unbind_owner(authority)


@pytest.mark.asyncio
@pytest.mark.parametrize('earlier', ['landed', 'never-admitted', 'still-running'])
async def test_a_post_held_by_a_handed_off_chat_is_settled_and_holds_back_nothing(authority, monkeypatch, earlier):
    """A post's first answer timed out, so it stays bound to its chat; that chat is then handed off to a
    messaging platform (it refuses every delivery) and a new Bot Chat takes the title. Its retry is settled
    from what is known: admitted there late is delivered (one message, nothing re-posted); never admitted
    there, with nothing still running, it is posted once to the new Bot Chat; while the earlier attempt may
    still commit it stays bound (no second copy anywhere) and later posts go to the new Bot Chat meanwhile."""
    import asyncio
    import json

    from gateway import session_automation, session_cron
    from gateway.session_cron import bind_owner, unbind_owner

    from awareness import queue
    from awareness.pipeline import flush_posts
    from awareness.session import post_to_main_chat

    store, created, handed = authority.persistence, [], set()
    gate, held, answered = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def admit_route_wake(runner, adapter, source, text, kind, metadata, request_id=None):
        if source.chat_id in handed:
            return False  # handed off: the chat has no committed route
        first = not held.is_set()
        if first:
            held.set()
            await gate.wait()
            if earlier == 'never-admitted':
                answered.set()
                return False
        store.admissions.admit(epoch=authority.epoch, principal_id='cron', session_id=source.chat_id,
                               request_id=json.dumps([kind, 'route', request_id]), payload={'text': text})
        created.append((source.chat_id, text))
        if first:
            answered.set()
        return True

    monkeypatch.setattr(session_automation, 'admit_route_wake', admit_route_wake)
    pid = _waiting_post('alert')
    rid = f'awareness-post:{pid}'

    def post():
        return post_to_main_chat(store, 'alert', headline='alert', source='From Gmail', post_id=pid)

    async def settled():  # the earlier attempt's coroutine finished (its done callback ran)
        may_commit = getattr(session_cron, '_attempt_may_commit', lambda request_id: False)
        for _ in range(200):
            if not may_commit(rid):
                return
            await asyncio.sleep(0.01)
        raise AssertionError('the earlier attempt never finished')

    bind_owner(authority)
    try:
        normal = session_cron.DELIVERY_ANSWER_SECONDS
        monkeypatch.setattr(session_cron, 'DELIVERY_ANSWER_SECONDS', 2.0)
        assert 'not confirmed' in await asyncio.to_thread(post)
        monkeypatch.setattr(session_cron, 'DELIVERY_ANSWER_SECONDS', normal)
        old = queue.post_target(pid)
        assert old and held.is_set() and created == []
        assert store.sessions.retitle_canonical_bot_chat(old, f'Bot Chat (telegram {old})')
        handed.add(old)
        if earlier == 'still-running':
            error = await asyncio.to_thread(post)
            assert getattr(error, 'deferred', False) and queue.post_target(pid) == old
            _waiting_post('later')
            await asyncio.to_thread(flush_posts, store)  # the held post does not hold this one back
            fresh = store.sessions.get_by_title('Bot Chat').session_id
            assert created == [(fresh, 'later')] and queue.post_target(pid) == old
            with queue.transaction() as conn:
                assert [r[0] for r in conn.execute('SELECT post_id FROM awareness_posts')] == [pid]
            gate.set()
            await asyncio.wait_for(answered.wait(), timeout=10)
            await settled()
            assert await asyncio.to_thread(post) is None  # it landed on its chat after all: delivered there
            assert created == [(fresh, 'later'), (old, 'alert')]
            return
        gate.set()
        await asyncio.wait_for(answered.wait(), timeout=10)
        await settled()
        assert await asyncio.to_thread(post) is None
        if earlier == 'landed':
            assert created == [(old, 'alert')]  # delivered by the late admission, never posted again
            assert queue.post_target(pid) == old
            return
        fresh = store.sessions.get_by_title('Bot Chat').session_id
        assert fresh != old and created == [(fresh, 'alert')] and queue.post_target(pid) == fresh
    finally:
        gate.set()
        unbind_owner(authority)
