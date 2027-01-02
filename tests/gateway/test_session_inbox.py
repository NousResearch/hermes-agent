"""The Inbox: a finished cron run filed by ``deliver=inbox`` is listed, marked read, and continued once
as the continuing client's own interactive chat (gateway/session_inbox.py, cron/inbox.py)."""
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


def _filed_run(owner, tmp_path, *, ended=True):
    """A cron run session committed exactly as ``session_cron._create`` freezes it, then filed."""
    from cron.inbox import INBOX_MARKER
    from gateway.session_local import commit_local_session
    from gateway.session_policy import build_policy
    from persistence.authority.bindings import local_session_id
    sid = local_session_id(owner.profile_id, 'cron-owner', 'cron:job-1:fire-1')
    policy = build_policy({'source': 'cli', 'request_id': 'cron:job-1:fire-1', 'toolsets': [], 'cwd': str(tmp_path)},
                          {})
    policy = replace(policy, source='cron', platform='cron', request_json=json.dumps(
        {'cron_job': {'id': 'job-1'}, 'extra_prompt': None, 'request_id': 'cron:job-1:fire-1'}))
    route = f'agent:main:local:dm:{sid}'
    origin = {'platform': 'local', 'chat_id': sid, 'user_id': 'cron-owner', 'chat_type': 'dm', 'profile': None}
    entry = {'session_key': route, 'session_id': sid, 'created_at': '2026-01-01T00:00:00',
             'updated_at': '2026-01-01T00:00:00', 'origin': origin, 'platform': 'local'}
    commit_local_session(owner.persistence, epoch=owner.epoch, receipt={
        'profile_id': owner.profile_id, 'principal_id': 'cron-owner', 'request_id': 'cron:job-1:fire-1',
        'session_id': sid, 'route': route, 'entry': entry, 'policy': asdict(policy)})
    owner.persistence.sessions.update_system_prompt(sid, 'You are a cron job.\n\nPlatform: cron')
    owner.persistence.sessions.patch_model_config(sid, {INBOX_MARKER: {
        'job_id': 'job-1', 'job_name': 'standup', 'delivered_at': 1.0, 'preview': 'Remember standup'}})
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
                                'preview': 'Remember standup', 'unread': True, 'running': False}]

    assert await mark_read(connection, None, {'session_id': sid}) == {'session_id': sid, 'unread': False}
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
async def test_inbox_list_reads_only_the_newest_window_of_runs(owner, tmp_path, monkeypatch):
    """The listing cost is bounded: only the newest LIST_MAX marked runs are read, however many exist."""
    from gateway import session_inbox
    sid = _filed_run(owner, tmp_path)
    read = []
    real_batch = owner.persistence.sessions.summaries_by_ids
    monkeypatch.setattr(owner.persistence.sessions, 'summaries_by_ids',
                        lambda sids, **kw: read.extend(sids) or real_batch(sids, **kw))
    monkeypatch.setattr(session_inbox, 'LIST_MAX', 1)
    monkeypatch.setattr(owner.persistence.sessions, 'session_ids_with_model_config_key',
                        lambda key: (sid, 'older-1', 'older-2'))
    listed = await session_inbox.list_items(_connection(owner), None, {'limit': 1})
    assert read == [sid] and [item['session_id'] for item in listed['items']] == [sid]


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
async def test_a_continued_item_drops_its_stale_failure_notice(owner, tmp_path, monkeypatch):
    """The row's preview is frozen at delivery time. Once the user replies in the item it is their chat,
    so a failure notice must stop reporting that run as a live error."""
    from cron.inbox import INBOX_MARKER
    from cron.scheduler_failure_copy import generic_failure_notice
    from gateway.session_contract import SessionRef
    from gateway.session_inbox import continue_if_inbox, list_items
    import gateway.session_policy_refresh as refresh
    monkeypatch.setattr(refresh, '_publish', lambda authority, ref, moved=False: None)
    sid = _filed_run(owner, tmp_path)
    notice = generic_failure_notice('standup', 'job-1', 'Operation interrupted')
    owner.persistence.sessions.patch_model_config(sid, {INBOX_MARKER: {
        'job_id': 'job-1', 'job_name': 'standup', 'delivered_at': 1.0, 'preview': notice}})
    assert (await list_items(_connection(owner), None, {}))['items'][0]['preview'] == notice
    await continue_if_inbox(_connection(owner), SessionRef(owner.profile_id, sid))
    assert (await list_items(_connection(owner), None, {}))['items'][0]['preview'] == ''


@pytest.mark.asyncio
async def test_a_continued_failure_notice_yields_to_the_reply_the_thread_now_holds(owner, tmp_path, monkeypatch):
    """A run that failed filed its failure notice as the row's preview; a later delivery into the same
    thread put the real answer there. The row must show that answer, not the stale notice."""
    from cron.inbox import INBOX_MARKER
    from cron.scheduler_failure_copy import generic_failure_notice
    from gateway.session_contract import SessionRef
    from gateway.session_inbox import continue_if_inbox, list_items
    import gateway.session_policy_refresh as refresh
    from persistence.conversation.messages import NewMessage
    monkeypatch.setattr(refresh, '_publish', lambda authority, ref, moved=False: None)
    sid = _filed_run(owner, tmp_path)
    notice = generic_failure_notice('standup', 'job-1', 'Operation interrupted')
    owner.persistence.sessions.patch_model_config(sid, {INBOX_MARKER: {
        'job_id': 'job-1', 'job_name': 'standup', 'delivered_at': 1.0, 'preview': notice}})
    await continue_if_inbox(_connection(owner), SessionRef(owner.profile_id, sid))
    owner.persistence.messages.append(sid, NewMessage(
        role='assistant', content='On this day in 1707, Mount Fuji erupted.', timestamp=4e9))
    assert (await list_items(_connection(owner), None, {}))['items'][0]['preview'] == (
        'On this day in 1707, Mount Fuji erupted.')


@pytest.mark.asyncio
async def test_a_continued_failure_shows_how_its_newest_request_ended(owner, tmp_path, monkeypatch):
    """Answered, then failed, then answered again: a failure newer than a reply must not read as that reply,
    and shows the thread's own notice, never the error kept beside it."""
    from agent.turn_failure_copy import FAILED_TURN_NOTICE
    from cron.inbox import INBOX_MARKER
    from cron.scheduler_failure_copy import generic_failure_notice
    from gateway.session_contract import SessionRef
    from gateway.session_inbox import continue_if_inbox, list_items
    import gateway.session_policy_refresh as refresh
    from persistence.conversation.messages import CONTENT_REFUSED_NOTICE, NewMessage
    monkeypatch.setattr(refresh, '_publish', lambda authority, ref, moved=False: None)
    sid = _filed_run(owner, tmp_path)
    owner.persistence.sessions.patch_model_config(sid, {INBOX_MARKER: {
        'job_id': 'job-1', 'job_name': 'standup', 'delivered_at': 1.0,
        'preview': generic_failure_notice('standup', 'job-1', 'Operation interrupted')}})
    await continue_if_inbox(_connection(owner), SessionRef(owner.profile_id, sid))

    async def after(role, content, **fields):
        owner.persistence.messages.append(sid, NewMessage(role='user', content='please send it', timestamp=4e9))
        if role:
            owner.persistence.messages.append(sid, NewMessage(role=role, content=content, timestamp=4e9, **fields))
        else:
            assert owner.persistence.messages.retain_refused_turn_for_display(sid, notice=content)
        return (await list_items(_connection(owner), None, {}))['items'][0]['preview']

    assert await after('assistant', 'Report sent.') == 'Report sent.'
    failed = await after('assistant', FAILED_TURN_NOTICE, display_kind='failed_turn',
                         display_metadata={'error': 'HTTP 500: upstream exploded'})
    assert failed.startswith('Your request was not processed.')
    assert await after('assistant', "Tuesday's report sent.") == "Tuesday's report sent."
    refused = await after(None, CONTENT_REFUSED_NOTICE)
    assert refused.startswith("This message was refused by the model's safety")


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


@pytest.mark.asyncio
async def test_interrupted_cron_admission_settled_at_boot_ends_run_session_and_clears_inbox_running(owner, tmp_path, monkeypatch):
    """Boot recovery settling an interrupted cron admission must end the cron run session so
    Inbox does not keep it badged as running and allows continuing it (#171478)."""
    from gateway.config import GatewayConfig, Platform
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_contract import SessionRef
    from gateway.session_inbox import continue_if_inbox, list_items
    import gateway.session_policy_refresh as refresh
    from persistence.authority.vocabulary import CRON_PRINCIPAL_ID

    monkeypatch.setattr(refresh, '_publish', lambda authority, ref, moved=False: None)
    sid = _filed_run(owner, tmp_path, ended=False)
    owner.persistence.admissions.admit(
        epoch=owner.epoch, principal_id=CRON_PRINCIPAL_ID, session_id=sid,
        request_id='cron:job-1:fire-1', payload={'text': 'run'})
    claimed = owner.persistence.admissions.claim(epoch=owner.epoch, session_id=sid)
    assert claimed is not None

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    restarted_store = SessionStore(tmp_path / 'sessions', GatewayConfig())
    try:
        runner = SimpleNamespace(_session_db=restarted_store.persistence, session_store=restarted_store,
                                 _draining=False, _handle_message=lambda _e: None,
                                 _adapter_for_source=lambda _s: None, adapters={Platform.LOCAL: SimpleNamespace()})
        owner2 = await initialize_session_authority(runner, profile_id=owner.profile_id, instance_id='owner-2')
        row = restarted_store.persistence.sessions.get(sid)
        assert row is not None and row.ended_at is not None
        assert row.end_reason == 'cron_incomplete_no_output'

        listed = await list_items(_connection(owner2), None, {})
        assert len(listed['items']) == 1 and listed['items'][0]['running'] is False

        await continue_if_inbox(_connection(owner2), SessionRef(owner2.profile_id, sid))
        assert restarted_store.persistence.bindings.receipt(sid).policy['source'] == 'gui'
    finally:
        restarted_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_interrupted_cron_admission_settled_on_drain_ends_run_session(owner, tmp_path):
    """In-process unattended settlement (lost managed worker) also ends the cron run session (#171478)."""
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.session_authority import LiveSession
    from gateway.session_contract import SessionRef
    from gateway.session_inbox import list_items
    from gateway.session_unattended_unknown import settle_unattended_unknown
    from persistence.authority.vocabulary import CRON_PRINCIPAL_ID

    sid = _filed_run(owner, tmp_path, ended=False)
    owner.sessions[sid] = LiveSession(SessionSource(platform=Platform.LOCAL, chat_id=sid), sid)
    owner.persistence.admissions.admit(
        epoch=owner.epoch, principal_id=CRON_PRINCIPAL_ID, session_id=sid,
        request_id='cron:job-1:fire-1', payload={'text': 'run'})
    claimed = owner.persistence.admissions.claim(epoch=owner.epoch, session_id=sid)
    assert owner.persistence.admissions.mark_unknown(
        epoch=owner.epoch, admission_id=claimed.admission_id, generation=claimed.generation) == 'unknown'

    assert await settle_unattended_unknown(owner, SessionRef(owner.profile_id, sid)) is True
    row = owner.persistence.sessions.get(sid)
    assert row is not None and row.ended_at is not None
    assert row.end_reason == 'cron_incomplete_no_output'
    listed = await list_items(_connection(owner), None, {})
    assert listed['items'][0]['running'] is False


@pytest.mark.asyncio
async def test_inbox_treats_terminal_cron_admission_as_not_running_even_if_ended_at_is_null(owner, tmp_path, monkeypatch):
    """Orphaned rows with ended_at=NULL but a terminal cron admission still report running=False
    and allow continuation, while an active started admission stays running=True."""
    from gateway.session_contract import SessionRef
    from gateway.session_inbox import continue_if_inbox, list_items
    import gateway.session_policy_refresh as refresh
    from persistence.authority.vocabulary import CRON_PRINCIPAL_ID

    monkeypatch.setattr(refresh, '_publish', lambda authority, ref, moved=False: None)
    sid = _filed_run(owner, tmp_path, ended=False)
    owner.persistence.admissions.admit(
        epoch=owner.epoch, principal_id=CRON_PRINCIPAL_ID, session_id=sid,
        request_id='cron:job-1:fire-1', payload={'text': 'run'})
    claimed = owner.persistence.admissions.claim(epoch=owner.epoch, session_id=sid)

    listed_active = await list_items(_connection(owner), None, {})
    assert listed_active['items'][0]['running'] is True
    await continue_if_inbox(_connection(owner), SessionRef(owner.profile_id, sid))
    assert owner.persistence.bindings.receipt(sid).policy['source'] == 'cron'

    owner.persistence.admissions.settle(
        epoch=owner.epoch, admission_id=claimed.admission_id,
        generation=claimed.generation, outcome='interrupted')
    assert owner.persistence.sessions.get(sid).ended_at is None

    listed_settled = await list_items(_connection(owner), None, {})
    assert listed_settled['items'][0]['running'] is False
    await continue_if_inbox(_connection(owner), SessionRef(owner.profile_id, sid))
    assert owner.persistence.bindings.receipt(sid).policy['source'] == 'gui'


@pytest.mark.asyncio
async def test_a_run_not_proven_dead_stays_running(owner, tmp_path):
    """A run whose process could not be verified (admission ``unknown``, e.g. a held detached worker) may
    still be working: the Inbox keeps it running and view-only until the owner settles it."""
    from gateway.session_contract import SessionRef
    from gateway.session_inbox import continue_if_inbox, list_items
    from persistence.authority.vocabulary import CRON_PRINCIPAL_ID
    sid = _filed_run(owner, tmp_path, ended=False)
    owner.persistence.admissions.admit(epoch=owner.epoch, principal_id=CRON_PRINCIPAL_ID, session_id=sid,
                                       request_id='cron:job-1:fire-1', payload={'text': 'run'})
    claimed = owner.persistence.admissions.claim(epoch=owner.epoch, session_id=sid)
    assert owner.persistence.admissions.mark_unknown(
        epoch=owner.epoch, admission_id=claimed.admission_id, generation=claimed.generation) == 'unknown'
    assert (await list_items(_connection(owner), None, {}))['items'][0]['running'] is True
    await continue_if_inbox(_connection(owner), SessionRef(owner.profile_id, sid))
    assert owner.persistence.bindings.receipt(sid).policy['source'] == 'cron'


@pytest.mark.asyncio
async def test_a_continued_failure_previews_only_finished_outcomes_and_keeps_them_over_compression(
        owner, tmp_path, monkeypatch):
    """Text beside a tool call is a turn still at work, never the item's result; and compression, which moves
    the item to a new segment, must not blank the result until the next one."""
    from cron.inbox import INBOX_MARKER
    from cron.scheduler_failure_copy import generic_failure_notice
    from gateway.session_contract import SessionRef
    from gateway.session_inbox import continue_if_inbox, list_items
    import gateway.session_policy_refresh as refresh
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import SessionId
    monkeypatch.setattr(refresh, '_publish', lambda authority, ref, moved=False: None)
    sid = _filed_run(owner, tmp_path)
    owner.persistence.sessions.patch_model_config(sid, {INBOX_MARKER: {
        'job_id': 'job-1', 'job_name': 'standup', 'delivered_at': 1.0,
        'preview': generic_failure_notice('standup', 'job-1', 'Operation interrupted')}})
    await continue_if_inbox(_connection(owner), SessionRef(owner.profile_id, sid))

    async def after(target, content, **fields):
        owner.persistence.messages.append(target, NewMessage(role='assistant', content=content, timestamp=4e9, **fields))
        return [(item['session_id'], item['preview'])
                for item in (await list_items(_connection(owner), None, {}))['items']]

    owner.persistence.sessions.reopen(SessionId(sid))  # as the first reply's turn does
    call = {'id': 'c1', 'type': 'function', 'function': {'name': 'terminal', 'arguments': '{}'}}
    assert await after(sid, 'Let me fetch the data', tool_calls=[call]) == [(sid, '')]
    assert await after(sid, 'Report sent.') == [(sid, 'Report sent.')]
    child = f'{sid}-2'
    owner.persistence.lineage.publish_compression_child(
        sid, CompressionChild(session_id=SessionId(child), source='local'),
        [NewMessage(role='user', content="and Tuesday's", timestamp=4e9)], require_compression_lease=False)
    assert await after(child, 'Fetching Tuesday', tool_calls=[call]) == [(child, 'Report sent.')]
    assert await after(child, "Tuesday's is sent.") == [(child, "Tuesday's is sent.")]


@pytest.mark.asyncio
@pytest.mark.parametrize('during', ['boot', 'drain'])
async def test_a_run_session_that_cannot_be_closed_never_stops_the_settlement(owner, tmp_path, monkeypatch, caplog, during):
    """Closing the run's row is cleanup: a busy store there must not abort startup recovery, skip the media
    release or leave the runs after it unsettled."""
    from gateway import session_ingress_media
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.session_authority import LiveSession
    from gateway.session_contract import SessionRef
    from gateway.session_unattended_unknown import settle_recovered_unattended, settle_unattended_unknown
    from persistence.authority.vocabulary import CRON_PRINCIPAL_ID
    from persistence.conversation.sessions import NewSession
    from persistence.core.errors import StoreContention
    store, released = owner.persistence, []
    first = _filed_run(owner, tmp_path, ended=False)
    second = f'{first}-other'
    store.sessions.create(NewSession(session_id=second, source='cron'))
    for sid in (first, second):
        store.admissions.admit(epoch=owner.epoch, principal_id=CRON_PRINCIPAL_ID, session_id=sid,
                               request_id=f'cron:job-1:{sid}', payload={'text': 'run'})
        claimed = store.admissions.claim(epoch=owner.epoch, session_id=sid)
        store.admissions.mark_unknown(epoch=owner.epoch, admission_id=claimed.admission_id, generation=claimed.generation)

    def busy(*_args, **_kwargs):
        raise StoreContention('sessions.end')
    monkeypatch.setattr(type(store.sessions), 'end', busy)
    monkeypatch.setattr(session_ingress_media, 'release_admission_media', lambda _store, admission: released.append(admission))
    if during == 'boot':
        assert settle_recovered_unattended(store, owner.epoch) == 2
        assert len(released) == 2
    else:
        owner.sessions[first] = LiveSession(SessionSource(platform=Platform.LOCAL, chat_id=first), first)
        assert await settle_unattended_unknown(owner, SessionRef(owner.profile_id, first)) is True
    assert not store.admissions.list(session_id=first)
    assert 'was not closed' in caplog.text


@pytest.mark.asyncio
async def test_stored_markdown_previews_list_as_plain_text_and_notices_stay_verbatim(owner, tmp_path):
    """Results filed before previews were cleaned hold collapsed Markdown cut at 280 characters."""
    from cron.inbox import INBOX_MARKER, PREVIEW_CHARS
    from cron.scheduler_failure_copy import generic_failure_notice
    from gateway.session_inbox import list_items
    sid = _filed_run(owner, tmp_path)

    async def listed(preview, **marker):
        owner.persistence.sessions.patch_model_config(sid, {INBOX_MARKER: {
            'job_id': 'job-1', 'job_name': 'standup', 'delivered_at': 1.0, 'preview': preview, **marker}})
        return (await list_items(_connection(owner), None, {}))['items'][0]['preview']

    assert await listed('## Summary **3 pull requests** need you: - **Retry** ([#412](https://e.com/412)) is ready') == (
        'Summary 3 pull requests need you: Retry (#412) is ready')
    lead = 'All quiet. ' * 24
    assert await listed((lead + '**Next steps are listed below**')[:PREVIEW_CHARS]) == lead + 'Next steps are'[:14]
    assert await listed('Pass **kw** on', preview_plain=True) == 'Pass **kw** on'  # cleaned when filed: never twice
    notice = generic_failure_notice('standup', 'job-1', 'Operation interrupted')
    assert await listed(notice) == notice


@pytest.mark.asyncio
async def test_a_continued_failure_previews_its_reply_as_plain_text(owner, tmp_path, monkeypatch):
    from cron.inbox import INBOX_MARKER
    from cron.scheduler_failure_copy import generic_failure_notice
    from gateway.session_contract import SessionRef
    from gateway.session_inbox import continue_if_inbox, list_items
    import gateway.session_policy_refresh as refresh
    from persistence.conversation.messages import NewMessage
    monkeypatch.setattr(refresh, '_publish', lambda authority, ref, moved=False: None)
    sid = _filed_run(owner, tmp_path)
    owner.persistence.sessions.patch_model_config(sid, {INBOX_MARKER: {
        'job_id': 'job-1', 'job_name': 'standup', 'delivered_at': 1.0,
        'preview': generic_failure_notice('standup', 'job-1', 'Operation interrupted')}})
    await continue_if_inbox(_connection(owner), SessionRef(owner.profile_id, sid))
    owner.persistence.messages.append(sid, NewMessage(role='assistant', content='**Report** sent.', timestamp=4e9))
    assert (await list_items(_connection(owner), None, {}))['items'][0]['preview'] == 'Report sent.'


@pytest.mark.asyncio
async def test_a_failed_run_is_marked_by_its_outcome_until_the_user_replies(owner, tmp_path, monkeypatch):
    """The mark reads the stored outcome, never the text; a reply ends it, whatever later turns do."""
    from agent.turn_failure_copy import FAILED_TURN_NOTICE
    from cron.inbox import INBOX_MARKER
    from cron.scheduler_failure_copy import generic_failure_notice
    from gateway.session_contract import SessionRef
    from gateway.session_inbox import continue_if_inbox, list_items
    import gateway.session_policy_refresh as refresh
    from persistence.conversation.messages import NewMessage
    from tui_gateway.contracts.canonical import InboxListResult
    monkeypatch.setattr(refresh, '_publish', lambda authority, ref, moved=False: None)
    sid = _filed_run(owner, tmp_path)
    notice = generic_failure_notice('standup', 'job-1', 'Operation interrupted')

    async def failed():
        listed = await list_items(_connection(owner), None, {})
        InboxListResult.model_validate(listed)
        return listed['items'][0].get('failed')

    async def filed(preview, **marker):
        owner.persistence.sessions.patch_model_config(sid, {INBOX_MARKER: {
            'job_id': 'job-1', 'job_name': 'standup', 'delivered_at': 1.0, 'preview': preview, **marker}})
        return await failed()

    assert await filed('⚠️ Cron audit completed: 3 schedules overlap. All jobs ran successfully.') is None
    assert await filed(notice) is None  # filed before the outcome was stored
    assert await filed(notice, failed=True) is True
    await continue_if_inbox(_connection(owner), SessionRef(owner.profile_id, sid))
    assert await failed() is None
    owner.persistence.messages.append(sid, NewMessage(role='user', content='again', timestamp=4e9))
    owner.persistence.messages.append(sid, NewMessage(
        role='assistant', content=FAILED_TURN_NOTICE, timestamp=4e9, display_kind='failed_turn'))
    assert await failed() is None


@pytest.mark.asyncio
async def test_a_compressed_failed_run_keeps_its_mark(owner, tmp_path):
    from cron.inbox import INBOX_MARKER
    from gateway.session_inbox import list_items
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    sid = _filed_run(owner, tmp_path, ended=False)
    owner.persistence.sessions.patch_model_config(sid, {INBOX_MARKER: {
        'job_id': 'job-1', 'job_name': 'standup', 'delivered_at': 1.0, 'preview': 'It broke', 'failed': True}})
    owner.persistence.lineage.publish_compression_child(
        sid, CompressionChild(session_id=f'{sid}-tip', source='local'),
        [NewMessage(role='user', content='summary', timestamp=4e9)], require_compression_lease=False)
    items = (await list_items(_connection(owner), None, {}))['items']
    assert [(item['session_id'], item['failed']) for item in items] == [(f'{sid}-tip', True)]


@pytest.mark.asyncio
@pytest.mark.parametrize('compressed', [False, True])
async def test_an_archived_run_leaves_the_inbox_until_it_is_restored(owner, tmp_path, monkeypatch, compressed):
    """The user's own archive takes a run out of the list, the unread count and the bounded window; the
    idle sweep's does not, or a result nobody saw would vanish. A compressed run is archived by its tip."""
    from cron.inbox import INBOX_MARKER
    from gateway import session_inbox
    from persistence import SessionId
    from persistence.conversation.lineage import CompressionChild
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession
    store, sid, newer = owner.persistence, _filed_run(owner, tmp_path), 'newer'
    store.sessions.create(NewSession(session_id=SessionId(newer), source='cron', model_config={
        INBOX_MARKER: {'job_id': 'job-1', 'job_name': 'standup', 'delivered_at': 2.0, 'preview': 'Newer'}}))
    if compressed:
        store.lineage.publish_compression_child(
            SessionId(newer), CompressionChild(session_id=SessionId('newer-2'), source='cron'),
            [NewMessage.from_live({'role': 'user', 'content': 'standup'})], require_compression_lease=False)
        newer = 'newer-2'
    store.sessions.set_read(SessionId(newer), False)
    monkeypatch.setattr(session_inbox, 'LIST_MAX', 1)  # the window: an archived run must not fill it

    async def listed():
        reply = await session_inbox.list_items(_connection(owner), None, {'limit': 1})
        assert reply['archive'] is True
        return [item['session_id'] for item in reply['items']], reply['unread_count']

    store.maintenance.auto_archive_lineage(SessionId(newer))
    assert await listed() == ([newer], 1)
    store.sessions.set_archived(SessionId(newer), True)
    assert await listed() == ([sid], 1)
    store.sessions.set_archived(SessionId(newer), False)
    assert await listed() == ([newer], 1)


def test_leaving_out_archived_runs_keeps_the_marker_index(owner):
    from cron.inbox import INBOX_MARKER
    from tests.fixtures.storage_holder import raw_holder
    queries = []
    with raw_holder(owner.persistence)._read_ctx() as conn:
        conn.set_trace_callback(queries.append)
        try:
            owner.persistence.sessions.recent_model_config_key_ids(INBOX_MARKER, 200)
        finally:
            conn.set_trace_callback(None)
        plan = [row[3] for row in conn.execute(f'EXPLAIN QUERY PLAN {queries[-1]}')]
    assert plan == ['SCAN sessions USING INDEX idx_sessions_model_config_key_live']
