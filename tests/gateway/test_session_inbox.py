"""The Inbox: a finished cron run filed by ``deliver=inbox`` is listed, marked read, and continued once
as the continuing client's own interactive chat (gateway/session_inbox.py, cron/inbox.py)."""
import itertools
import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

# Import-time update recovery stats the checkout's git dir; collection runs before the home I/O guard.
import gateway.session_managed_worker
from gateway.session_contract import SessionActor


def _connection(owner, *, desktop_local=True, capabilities=('session:read', 'session:control', 'session:submit')):
    actor = SessionActor('desktop-user', owner.profile_id, frozenset(capabilities), 't1')
    return SimpleNamespace(authority=owner, actor=actor, transport=SimpleNamespace(desktop_local=desktop_local))


_FIRES = itertools.count()


def _filed_run(owner, tmp_path, *, ended=True, fire='fire-1', delivered_at=1.0):
    """A cron run session committed exactly as ``session_cron._create`` freezes it, then filed; each run
    starts a second after the previous one, as successive fires do."""
    from cron.inbox import INBOX_MARKER
    from gateway.session_local import commit_local_session
    from gateway.session_policy import build_policy
    from persistence.authority.bindings import local_session_id
    request_id = f'cron:job-1:{fire}'
    sid = local_session_id(owner.profile_id, 'cron-owner', request_id)
    policy = build_policy({'source': 'cli', 'request_id': request_id, 'toolsets': [], 'cwd': str(tmp_path)},
                          {})
    policy = replace(policy, source='cron', platform='cron', request_json=json.dumps(
        {'cron_job': {'id': 'job-1'}, 'extra_prompt': None, 'request_id': request_id}))
    route = f'agent:main:local:dm:{sid}'
    origin = {'platform': 'local', 'chat_id': sid, 'user_id': 'cron-owner', 'chat_type': 'dm', 'profile': None}
    minute, second = divmod(next(_FIRES), 60)
    entry = {'session_key': route, 'session_id': sid, 'created_at': f'2026-01-01T00:{minute:02d}:{second:02d}',
             'updated_at': '2026-01-01T00:00:00', 'origin': origin, 'platform': 'local'}
    commit_local_session(owner.persistence, epoch=owner.epoch, receipt={
        'profile_id': owner.profile_id, 'principal_id': 'cron-owner', 'request_id': request_id,
        'session_id': sid, 'route': route, 'entry': entry, 'policy': asdict(policy)})
    owner.persistence.sessions.update_system_prompt(sid, 'You are a cron job.\n\nPlatform: cron')
    owner.persistence.sessions.patch_model_config(sid, {INBOX_MARKER: {
        'job_id': 'job-1', 'job_name': 'standup', 'delivered_at': delivered_at, 'preview': 'Remember standup'}})
    owner.persistence.sessions.set_read(sid, False)
    if ended:
        owner.persistence.sessions.end(sid, 'cron_complete')
    return sid


@pytest.mark.asyncio
async def test_inbox_lists_a_filed_run_unread_and_marks_it_read(owner, tmp_path):
    from gateway.session_inbox import list_items, mark_read
    sid = _filed_run(owner, tmp_path)
    connection = _connection(owner)

    listed = await list_items(connection, None, {})
    assert listed['unread_count'] == 1
    assert listed['items'] == [{'session_id': sid, 'job_id': 'job-1', 'job_name': 'standup', 'delivered_at': 1.0,
                                'preview': 'Remember standup', 'unread': True, 'running': False, 'archived': False,
                                'reviewed': False, 'review_revision': 0, 'needs_review': True, 'read_revision': 1}]

    assert await mark_read(connection, None, {'session_id': sid}) == {
        'session_id': sid, 'unread': False, 'read_revision': 2, 'applied': True}
    assert (await list_items(connection, None, {}))['unread_count'] == 0


@pytest.mark.asyncio
async def test_continuing_a_finished_item_rebuilds_it_once_as_the_desktop_chat(owner, tmp_path, monkeypatch):
    """The first continuation re-resolves the cron policy as a fresh Desktop chat's (desktop platform, the
    Desktop's own toolsets incl. desktop_ui) and clears the cron prompt snapshot; a second is a no-op."""
    from gateway.session_contract import SessionRef
    from gateway.session_inbox import continue_if_inbox
    from gateway.session_policy import restore_policy
    import gateway.session_policy_refresh as refresh
    published = []
    monkeypatch.setattr(refresh, '_publish', lambda authority, ref, moved=False: published.append(ref.session_id))
    sid = _filed_run(owner, tmp_path)
    ref = SessionRef(owner.profile_id, sid)

    await continue_if_inbox(_connection(owner), ref)
    policy = restore_policy(owner.persistence.bindings.receipt(sid).policy)
    assert (policy.source, policy.platform) == ('gui', 'desktop')
    assert 'desktop_ui' in policy.toolsets
    assert 'cron_job' not in json.loads(policy.request_json)
    assert owner.persistence.sessions.get(sid).system_prompt is None  # the one cache break
    assert published == [sid]

    stored = owner.persistence.bindings.receipt(sid).policy
    await continue_if_inbox(_connection(owner), ref)
    assert owner.persistence.bindings.receipt(sid).policy == stored and published == [sid]


@pytest.mark.asyncio
async def test_a_running_item_stays_on_its_cron_policy(owner, tmp_path):
    from gateway.session_contract import SessionRef
    from gateway.session_inbox import continue_if_inbox
    sid = _filed_run(owner, tmp_path, ended=False)
    await continue_if_inbox(_connection(owner), SessionRef(owner.profile_id, sid))
    assert owner.persistence.bindings.receipt(sid).policy['source'] == 'cron'


@pytest.mark.asyncio
async def test_a_listing_page_is_one_store_read_however_many_results_are_kept(owner, tmp_path, monkeypatch):
    """The listing cost is one bounded page read whatever the kept count: the store pages, filters and
    counts; no per-item follow-up reads and no materialised window."""
    from gateway import session_inbox
    for n in range(3):
        _filed_run(owner, tmp_path, fire=f'fire-{n}')
    sessions, reads = owner.persistence.sessions, []
    real_listing = sessions.marker_listing
    monkeypatch.setattr(sessions, 'marker_listing', lambda query: reads.append(query.limit) or real_listing(query))
    for per_item in ('get', 'summary'):
        monkeypatch.setattr(sessions, per_item, lambda *a, **k: pytest.fail('per-item read'))
    listed = await session_inbox.list_items(_connection(owner), None, {'limit': 1})
    assert reads == [2]  # the page plus one row to know whether an older page exists
    assert (len(listed['items']), listed['retained_count']) == (1, 3)


@pytest.mark.parametrize('narrow', [{}, {'filter': 'unread', 'before': (9e9, 'z')}])
def test_the_inbox_page_walks_the_delivery_index_without_sorting(owner, tmp_path, narrow):
    """The page (cursor and unread filter included) is a walk of the delivery index that stops at LIMIT,
    not a scan and sort of every filed row."""
    import sqlite3
    from cron.inbox import INBOX_MARKER
    from gateway.session_inbox import CONTINUED, REVIEW
    from persistence.conversation.sessions import MarkerListingQuery
    from persistence.sqlite.conversation._store.model_config import marker_page_sql
    _filed_run(owner, tmp_path)
    sql, params = marker_page_sql(MarkerListingQuery(
        marker=INBOX_MARKER, order_field='delivered_at', continued_key=CONTINUED, review_key=REVIEW, limit=51,
        **narrow))
    conn = sqlite3.connect(f'file:{tmp_path / "state.db"}?mode=ro', uri=True)
    try:
        plan = [row[-1] for row in conn.execute('EXPLAIN QUERY PLAN ' + sql, params)]
    finally:
        conn.close()
    assert any('idx_sessions_inbox_delivery' in step for step in plan), plan
    assert not any('TEMP B-TREE' in step for step in plan), plan


@pytest.mark.asyncio
async def test_a_continued_item_never_badges_the_inbox_again(owner, tmp_path, monkeypatch):
    """Once the user replies in an item it is their chat: its own turns postdate the read watermark,
    which must not turn it back into an unread Inbox result."""
    from gateway.session_contract import SessionRef
    from gateway.session_inbox import continue_if_inbox, list_items, mark_read
    import gateway.session_policy_refresh as refresh
    monkeypatch.setattr(refresh, '_publish', lambda authority, ref, moved=False: None)
    sid = _filed_run(owner, tmp_path)
    await mark_read(_connection(owner), None, {'session_id': sid})
    await continue_if_inbox(_connection(owner), SessionRef(owner.profile_id, sid))
    from persistence.conversation.messages import NewMessage
    owner.persistence.messages.append(sid, NewMessage(role='user', content='thanks', timestamp=4e9))
    listed = await list_items(_connection(owner), None, {})
    assert listed['unread_count'] == 0 and listed['items'][0]['unread'] is False


@pytest.mark.asyncio
async def test_a_continued_item_keeps_an_explicit_mark_unread(owner, tmp_path, monkeypatch):
    from gateway.session_contract import SessionRef
    from gateway.session_inbox import continue_if_inbox, list_items, mark_read
    import gateway.session_policy_refresh as refresh
    monkeypatch.setattr(refresh, '_publish', lambda authority, ref, moved=False: None)
    sid = _filed_run(owner, tmp_path)
    await continue_if_inbox(_connection(owner), SessionRef(owner.profile_id, sid))
    await mark_read(_connection(owner), None, {'session_id': sid, 'read': False})
    assert (await list_items(_connection(owner), None, {}))['unread_count'] == 1


@pytest.mark.asyncio
async def test_a_conversion_stopped_before_its_policy_commit_finishes_on_the_next_reply(
        owner, tmp_path, monkeypatch):
    """A stop between the policy commit and the prompt/tool clear must not strand a half-converted chat
    (desktop policy, cron prompt): the clear lands first, so a stop there leaves the item on its cron
    policy and the next reply converts it fully."""
    from gateway.session_contract import SessionRef
    from gateway import session_inbox
    import gateway.session_policy_refresh as refresh
    monkeypatch.setattr(refresh, '_publish', lambda authority, ref, moved=False: None)
    sid = _filed_run(owner, tmp_path)
    ref = SessionRef(owner.profile_id, sid)
    real_clear = session_inbox._clear_prompt_snapshot

    def stopped(store, session_id):
        raise RuntimeError('gateway stopped')
    monkeypatch.setattr(session_inbox, '_clear_prompt_snapshot', stopped)
    with pytest.raises(RuntimeError):
        await session_inbox.continue_if_inbox(_connection(owner), ref)
    monkeypatch.setattr(session_inbox, '_clear_prompt_snapshot', real_clear)
    await session_inbox.continue_if_inbox(_connection(owner), ref)
    assert owner.persistence.bindings.receipt(sid).policy['source'] == 'gui'
    assert owner.persistence.sessions.get(sid).system_prompt is None


@pytest.mark.asyncio
async def test_two_first_replies_at_once_both_proceed(owner, tmp_path, monkeypatch):
    """The second first-reply loses the policy compare-and-swap to the first; the item is converted, so
    its message is admitted after the first instead of failing ``revision_conflict``."""
    import asyncio
    import threading
    from gateway.session_contract import SessionRef
    from gateway import session_inbox
    import gateway.session_policy_refresh as refresh
    monkeypatch.setattr(refresh, '_publish', lambda authority, ref, moved=False: None)
    sid = _filed_run(owner, tmp_path)
    ref = SessionRef(owner.profile_id, sid)
    both_read = threading.Barrier(2, timeout=20)  # both callers read the cron policy before either commits
    real_policy = session_inbox._interactive_policy

    def gated_policy(*args):
        both_read.wait()
        return real_policy(*args)
    monkeypatch.setattr(session_inbox, '_interactive_policy', gated_policy)
    await asyncio.wait_for(asyncio.gather(session_inbox.continue_if_inbox(_connection(owner), ref),
                                          session_inbox.continue_if_inbox(_connection(owner), ref)), 30)
    assert owner.persistence.bindings.receipt(sid).policy['source'] == 'gui'


@pytest.mark.asyncio
@pytest.mark.parametrize('identity,continues', [
    ({'provider': 'local', 'native_bootstrap': True}, False),  # CLI/TUI native ticket
    ({'user_id': 'server-internal', 'provider': 'server-internal'}, False),  # dashboard's embedded TUI
    ({'user_id': 'u1', 'provider': 'nous'}, True),  # Web app tab's socket ticket
])
async def test_only_a_desktop_renderer_continues_an_item_without_the_desktop_declaration(
        owner, tmp_path, monkeypatch, identity, continues):
    """A terminal client (native ticket without ``desktop_local``, or the embedded TUI's internal
    credential) holds the operator capability too: it must not turn the run into a Desktop chat. The
    same capability on a Web app socket does."""
    from gateway.session_contract import SessionRef
    from gateway.session_inbox import continue_if_inbox
    import gateway.session_policy_refresh as refresh
    monkeypatch.setattr(refresh, '_publish', lambda authority, ref, moved=False: None)
    sid = _filed_run(owner, tmp_path)
    connection = _connection(owner, desktop_local=False, capabilities=(
        'session:read', 'session:control', 'session:submit', 'session:operator'))
    connection.transport.auth_identity = identity
    await continue_if_inbox(connection, SessionRef(owner.profile_id, sid))
    assert owner.persistence.bindings.receipt(sid).policy['source'] == ('gui' if continues else 'cron')


@pytest.mark.parametrize('source,title,given,expected', [
    ('gui', 'standup chat', None, 'inbox'),
    ('gui', 'standup chat', 'origin', 'inbox'),
    ('gui', 'Bot Chat', None, None),
    ('tui', 'standup chat', None, None),
    ('gui', 'standup chat', 'telegram', 'telegram'),
])
def test_default_deliver_is_inbox_only_from_a_desktop_chat_that_is_not_bot_chat(
        source, title, given, expected, monkeypatch):
    from cron import inbox
    from gateway import session_policy
    monkeypatch.setattr(session_policy, 'active_policy', lambda: SimpleNamespace(source=source))
    monkeypatch.setattr(inbox, '_in_bot_chat', lambda: title == 'Bot Chat')
    assert inbox.default_deliver(given) == (expected if expected is not None else given)


def test_filing_writes_the_marker_at_the_live_tip(owner, tmp_path):
    """A run that compressed continues on a child. Filing at the id the run started with would put the
    scheduled output on the truncated parent; the write must land on the tip and say which row it used."""
    from cron.inbox import INBOX_MARKER
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import SessionId

    sid = _filed_run(owner, tmp_path, ended=False)
    child = f'{sid}-2'
    owner.persistence.messages.append(sid, NewMessage.from_live({'role': 'user', 'content': 'standup'}))
    owner.persistence.lineage.publish_compression_child(
        sid, CompressionChild(session_id=SessionId(child), source='cron'),
        [NewMessage.from_live({'role': 'user', 'content': 'standup'})], require_compression_lease=False)
    owner.persistence.sessions.patch_model_config(sid, {INBOX_MARKER: None})  # clear what _filed_run stamped
    tip = owner.persistence.sessions.patch_model_config_at_tip(
        sid, {INBOX_MARKER: {'job_id': 'job-1', 'job_name': 'standup', 'delivered_at': 2.0, 'preview': 'x'}})
    assert tip == child
    assert owner.persistence.sessions.get(child).model_config.get(INBOX_MARKER)['delivered_at'] == 2.0
    assert INBOX_MARKER not in (owner.persistence.sessions.get(sid).model_config or {})


@pytest.mark.asyncio
async def test_a_compressed_run_is_listed_once_at_its_live_tip(owner, tmp_path):
    """The rotation carries the marker to the continuation child; the ended root must not appear as a
    second, stale Inbox item."""
    from cron.inbox import INBOX_MARKER
    from gateway.session_inbox import list_items
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import SessionId

    sid = _filed_run(owner, tmp_path, ended=False)
    child = f'{sid}-2'
    owner.persistence.messages.append(sid, NewMessage.from_live({'role': 'user', 'content': 'standup'}))
    owner.persistence.lineage.publish_compression_child(
        sid, CompressionChild(session_id=SessionId(child), source='cron'),
        [NewMessage.from_live({'role': 'user', 'content': 'standup'})], require_compression_lease=False)
    assert INBOX_MARKER in owner.persistence.sessions.get(child).model_config
    listed = await list_items(_connection(owner), None, {})
    assert [item['session_id'] for item in listed['items']] == [child]


@pytest.mark.asyncio
async def test_a_lookup_by_id_answers_from_lineage_not_from_a_newest_page(owner, tmp_path):
    """An alert names one run. Its lookup follows the run's real compression to the live tip, never picks a
    sibling run carrying the same job and delivery stamp, and reads empty only once the run is deleted."""
    from gateway.session_inbox import list_items
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import SessionId

    sid = _filed_run(owner, tmp_path, ended=False, fire='fire-a', delivered_at=7.0)
    twin = _filed_run(owner, tmp_path, fire='fire-b', delivered_at=7.0)  # same job, same stamp
    before = (await list_items(_connection(owner), None, {'session_id': sid}))['items'][0]
    assert before['unread']
    child = f'{sid}-2'
    owner.persistence.messages.append(sid, NewMessage.from_live({'role': 'user', 'content': 'standup'}))
    owner.persistence.lineage.publish_compression_child(
        sid, CompressionChild(session_id=SessionId(child), source='cron'),
        [NewMessage.from_live({'role': 'user', 'content': 'standup'})], require_compression_lease=False)

    found = await list_items(_connection(owner), None, {'session_id': sid, 'limit': 1})
    assert (found['session_id'], [item['session_id'] for item in found['items']]) == (sid, [child])
    assert found['items'][0]['unread']
    assert found['items'][0]['read_revision'] == before['read_revision']
    assert [i['session_id'] for i in (await list_items(_connection(owner), None, {'session_id': twin}))['items']] \
        == [twin]

    owner.persistence.sessions.delete(SessionId(twin), media_root=str(tmp_path))
    gone = await list_items(_connection(owner), None, {'session_id': twin})
    assert (gone['session_id'], gone['items']) == (twin, [])


@pytest.mark.asyncio
async def test_a_row_listed_before_its_run_compressed_still_takes_read_and_review(owner, tmp_path):
    """A client still showing the root id (listed before the rotation) acts on the live tip, never
    ``not_found``: the write paths already resolve the tip, so the item lookup must too."""
    from gateway.session_inbox import mark_read, review
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import SessionId

    sid = _filed_run(owner, tmp_path, ended=False)
    child = f'{sid}-2'
    owner.persistence.messages.append(sid, NewMessage.from_live({'role': 'user', 'content': 'standup'}))
    owner.persistence.lineage.publish_compression_child(
        sid, CompressionChild(session_id=SessionId(child), source='cron'),
        [NewMessage.from_live({'role': 'user', 'content': 'standup'})], require_compression_lease=False)
    owner.persistence.sessions.end(child, 'cron_complete')
    read = await mark_read(_connection(owner), None, {'session_id': sid, 'read': True})
    assert (read['applied'], read['unread']) == (True, False)
    decided = await review(_connection(owner), None, {'session_id': sid, 'reviewed': True, 'revision': 0})
    assert (decided['applied'], decided['reviewed']) == (True, True)


@pytest.mark.asyncio
@pytest.mark.parametrize('opened', ['root', 'tip'])
async def test_a_compressed_run_continues_from_its_live_tip(owner, tmp_path, monkeypatch, opened):
    """The marker and the finished state live on the tip, the policy on the lineage root: a reply through
    either id converts the run once, and a still-running tip under an ended root stays read-only."""
    from cron.inbox import INBOX_MARKER
    from gateway.session_contract import SessionRef
    from gateway.session_inbox import CONTINUED, continue_if_inbox
    import gateway.session_policy_refresh as refresh
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import SessionId
    monkeypatch.setattr(refresh, '_publish', lambda authority, ref, moved=False: None)

    sid = _filed_run(owner, tmp_path, ended=False)
    child = f'{sid}-2'
    owner.persistence.messages.append(sid, NewMessage.from_live({'role': 'user', 'content': 'standup'}))
    owner.persistence.lineage.publish_compression_child(
        sid, CompressionChild(session_id=SessionId(child), source='cron'),
        [NewMessage.from_live({'role': 'user', 'content': 'standup'})], require_compression_lease=False)
    ref = SessionRef(owner.profile_id, sid if opened == 'root' else child)

    await continue_if_inbox(_connection(owner), ref)  # the tip still runs: the root's end is compression's
    assert owner.persistence.bindings.receipt(sid).policy['source'] == 'cron'

    owner.persistence.sessions.end(child, 'cron_complete')
    await continue_if_inbox(_connection(owner), ref)
    assert owner.persistence.bindings.receipt(sid).policy['source'] == 'gui'
    assert owner.persistence.sessions.get(child).model_config.get(CONTINUED) is True
    assert INBOX_MARKER in owner.persistence.sessions.get(child).model_config


def _ids(listed):
    return [item['session_id'] for item in listed['items']]


@pytest.mark.asyncio
async def test_an_unread_result_older_than_a_page_stays_counted_and_reachable(owner, tmp_path):
    """Counts cover every kept result, not a newest window; Unread reaches an old one directly, and a
    cursor walk is stable while a new result lands mid-walk (no duplicate, nothing skipped)."""
    from gateway.session_inbox import list_items, mark_read
    connection = _connection(owner)
    old = _filed_run(owner, tmp_path, fire='fire-0', delivered_at=0.0)
    for n in range(1, 4):
        await mark_read(connection, None, {'session_id': _filed_run(owner, tmp_path, fire=f'fire-{n}', delivered_at=n)})
    everything = _ids(await list_items(connection, None, {'limit': 200}))
    assert len(everything) == 4 and old in everything

    first = await list_items(connection, None, {'limit': 1})
    assert (first['unread_count'], first['retained_count']) == (1, 4)
    assert _ids(await list_items(connection, None, {'limit': 1, 'filter': 'unread'})) == [old]

    walked, cursor = _ids(first), first['next_cursor']
    newest = _filed_run(owner, tmp_path, fire='fire-9', delivered_at=9.0)
    while cursor:
        page = await list_items(connection, None, {'limit': 1, 'before': cursor})
        walked += _ids(page)
        cursor = page['next_cursor']
    assert walked == everything and newest not in walked


@pytest.mark.asyncio
async def test_results_are_listed_and_walked_newest_delivery_first(owner, tmp_path):
    """A long run that started first but finished last is the newest result; pages walk delivery time
    (ties by run id), so a result filed mid-walk lands above the cursor and a removed one leaves no gap."""
    from gateway.session_inbox import list_items
    connection = _connection(owner)
    slow = _filed_run(owner, tmp_path, fire='slow', delivered_at=50.0)
    early = _filed_run(owner, tmp_path, fire='early', delivered_at=10.0)
    middle = _filed_run(owner, tmp_path, fire='middle', delivered_at=30.0)
    gone = _filed_run(owner, tmp_path, fire='gone', delivered_at=20.0)
    assert _ids(await list_items(connection, None, {})) == [slow, middle, gone, early]

    first = await list_items(connection, None, {'limit': 1})
    walked, cursor = _ids(first), first['next_cursor']
    filed_mid_walk = _filed_run(owner, tmp_path, fire='late', delivered_at=60.0)
    assert owner.persistence.sessions.delete(gone, media_root=str(tmp_path / 'media'))
    while cursor:
        page = await list_items(connection, None, {'limit': 1, 'before': cursor})
        walked += _ids(page)
        cursor = page['next_cursor']
    assert walked == [slow, middle, early] and filed_mid_walk not in walked


@pytest.mark.asyncio
async def test_review_is_its_own_decision_and_a_stale_reopen_cannot_undo_it(owner, tmp_path):
    """Opening (read) is not reviewing; Reviewed and Reopen are revision-checked so a duplicate or stale
    write from another client is reported, not applied; a re-filed result keeps its decision."""
    from cron.inbox import INBOX_MARKER
    from gateway.session_inbox import list_items, mark_read, review
    from persistence.core.errors import AuthorityRefusal
    connection = _connection(owner)
    sid = _filed_run(owner, tmp_path)
    await mark_read(connection, None, {'session_id': sid})  # opened on the phone
    listed = await list_items(connection, None, {})
    assert listed['items'][0]['reviewed'] is False and listed['needs_review_count'] == 1

    assert await review(connection, None, {'session_id': sid, 'reviewed': True, 'revision': 0}) == {
        'session_id': sid, 'reviewed': True, 'revision': 1, 'applied': True}
    for duplicate in (True, False):  # the same tap again, or a reopen from a client that saw revision 0
        assert await review(connection, None, {'session_id': sid, 'reviewed': duplicate, 'revision': 0}) == {
            'session_id': sid, 'reviewed': True, 'revision': 1, 'applied': False}
    listed = await list_items(connection, None, {'filter': 'needs_review'})
    assert listed['items'] == [] and listed['needs_review_count'] == 0

    owner.persistence.sessions.patch_model_config_at_tip(sid, {INBOX_MARKER: {  # the result filed again
        'job_id': 'job-1', 'job_name': 'standup', 'delivered_at': 1.0, 'preview': 'Remember standup'}})
    owner.persistence.sessions.set_read(sid, False)
    assert (await list_items(connection, None, {}))['items'][0]['reviewed'] is True

    assert (await review(connection, None, {'session_id': sid, 'reviewed': False, 'revision': 1}))['applied']
    assert (await list_items(connection, None, {}))['needs_review_count'] == 1

    running = _filed_run(owner, tmp_path, ended=False, fire='fire-2')
    with pytest.raises(AuthorityRefusal):
        await review(connection, None, {'session_id': running, 'reviewed': True, 'revision': 0})


@pytest.mark.asyncio
async def test_an_archived_result_stays_listed_and_restoring_never_double_counts(owner, tmp_path):
    """Every counted item is a listed, addressable row: archiving keeps an unread result in the Inbox
    (labelled archived) and restoring it leaves exactly one item and one unread."""
    from gateway.session_inbox import list_items
    connection = _connection(owner)
    sid = _filed_run(owner, tmp_path)
    owner.persistence.sessions.set_archived(sid, True)
    listed = await list_items(connection, None, {})
    assert (_ids(listed), listed['unread_count'], listed['items'][0]['archived']) == ([sid], 1, True)
    owner.persistence.sessions.set_archived(sid, False)
    listed = await list_items(connection, None, {})
    assert (_ids(listed), listed['unread_count'], listed['items'][0]['archived']) == ([sid], 1, False)


@pytest.mark.asyncio
async def test_a_delayed_read_receipt_never_clears_a_newer_mark_unread(owner, tmp_path):
    """Two clients: the Desktop shows an unread result, the phone reads it and marks it unread again
    (the same visible state), then the Desktop's delayed receipt lands. It names the read revision it saw,
    so it is reported unapplied and the result stays unread; a receipt for the revision on screen applies,
    and a client that names no revision still marks it read."""
    from gateway.session_inbox import list_items, mark_read
    desktop, phone = _connection(owner), _connection(owner, desktop_local=False)
    sid = _filed_run(owner, tmp_path)
    seen = (await list_items(desktop, None, {}))['items'][0]
    assert seen['unread'] is True

    await mark_read(phone, None, {'session_id': sid})
    await mark_read(phone, None, {'session_id': sid, 'read': False})
    fresh = (await list_items(phone, None, {}))['items'][0]
    assert fresh['unread'] is True and fresh['read_revision'] > seen['read_revision']

    stale = await mark_read(desktop, None, {'session_id': sid, 'read_revision': seen['read_revision']})
    assert stale == {'session_id': sid, 'unread': True, 'read_revision': fresh['read_revision'], 'applied': False}
    assert (await list_items(phone, None, {}))['unread_count'] == 1

    current = await mark_read(desktop, None, {'session_id': sid, 'read_revision': fresh['read_revision']})
    assert current == {'session_id': sid, 'unread': False, 'read_revision': fresh['read_revision'] + 1,
                       'applied': True}
    await mark_read(phone, None, {'session_id': sid, 'read': False})
    assert (await mark_read(desktop, None, {'session_id': sid}))['applied'] is True  # an older client
    assert (await list_items(phone, None, {}))['unread_count'] == 0


@pytest.mark.asyncio
async def test_a_sidebar_mark_unread_is_a_read_revision_a_held_receipt_cannot_clear(owner, tmp_path):
    """The phone marks a result read, then unread from the session list (``session.mutate`` operation
    ``sidebar``, the Desktop sidebar's own write): that write advances the read revision in its own
    transaction, so the Desktop's receipt held from before is refused and the result stays unread. An
    ordinary chat's sidebar toggle still works and gains no read-state key."""
    from gateway.session_inbox import READ, list_items, mark_read
    from persistence.authority.runtime import parse_mutation
    from tests.fixtures.storage_seed import seed_session
    desktop, phone = _connection(owner), _connection(owner, desktop_local=False)
    sid = _filed_run(owner, tmp_path)
    seen = (await list_items(desktop, None, {}))['items'][0]

    def sidebar(session_id, request_id, unread):
        # The receipted write ``session.mutate`` commits (persistence/sqlite/authority/_mutation.py).
        revision = owner.persistence.sessions.get(session_id).runtime_revision
        owner.persistence.runtime.mutate(owner.epoch, principal_id='phone', session_id=session_id,
                                         request_id=request_id, expected_revision=revision,
                                         command=parse_mutation('sidebar', {'unread': unread}), owner=None)

    sidebar(sid, 'phone-read', False)
    sidebar(sid, 'phone-unread', True)
    fresh = (await list_items(phone, None, {}))['items'][0]
    assert fresh['unread'] is True and fresh['read_revision'] == seen['read_revision'] + 2

    stale = await mark_read(desktop, None, {'session_id': sid, 'read_revision': seen['read_revision']})
    assert stale['applied'] is False and stale['unread'] is True
    assert (await list_items(phone, None, {}))['unread_count'] == 1
    assert (await mark_read(desktop, None, {'session_id': sid, 'read_revision': fresh['read_revision']}))['applied']

    chat = 'plain-chat'
    seed_session(owner.persistence, chat, 'cli')
    sidebar(chat, 'chat-unread', True)
    row = owner.persistence.sessions.get(chat)
    assert row.last_read_at == 0 and READ not in (row.model_config or {})
