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


def _operator(owner):
    return _connection(owner, capabilities=('session:read', 'session:control', 'session:submit', 'session:operator'))


def _wire_local_adapter(owner):
    from gateway.config import Platform
    from gateway.session_local import LocalSessionAdapter

    owner.runner.adapters = {Platform.LOCAL: LocalSessionAdapter(owner)}
    owner.runner._evict_cached_agent = lambda route: None  # fixture has no agent cache
    owner.runner._cached_agent_for = lambda route: None
    owner.runner._adapter_for_source = lambda source: owner.runner.adapters[source.platform]


@pytest.mark.asyncio
async def test_script_report_is_a_finished_continuable_item(owner, tmp_path, monkeypatch):
    import asyncio
    from cron import delivery_queue, executions, jobs, scheduler
    from gateway import session_cron, session_inbox
    from gateway.session_local_recovery import restore_local_session
    from gateway.session_contract import SessionRef
    from persistence.core.errors import AuthorityRefusal

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    _wire_local_adapter(owner)
    (tmp_path / 'config.yaml').write_text('terminal:\n  docker_env:\n    DEMO_FLAG: enabled\n', encoding='utf-8')
    (tmp_path / 'scripts').mkdir(exist_ok=True)
    workdir = tmp_path / 'project'
    workdir.mkdir()
    (tmp_path / 'scripts' / 'probe.py').write_text("import sys\nprint('private diagnostic', file=sys.stderr)\n"
                                                  "print('Backup complete')\n", encoding='utf-8')
    connection = _operator(owner)
    session_cron.bind_owner(owner)
    try:
        with jobs.use_cron_store(tmp_path):
            job = jobs.create_job(prompt=None, name='Backup', schedule='every 1h', no_agent=True, workdir=str(workdir),
                                  script='probe.py', deliver='inbox', origin={'platform': 'local', 'chat_id': 'other'})
            for count in (1, 2):
                run = dict(job)
                if count == 1:
                    assert await asyncio.to_thread(scheduler.run_one_job, run)
                else:
                    run['execution_id'] = executions.create_execution(job['id'], source='builtin')['id']
                    assert executions.mark_execution_handoff_pending(run['execution_id'])
                    payload, ack = tmp_path / 'worker.json', tmp_path / 'worker.ready'
                    payload.write_text(json.dumps({'profile_home': str(tmp_path), 'job': run}), encoding='utf-8')
                    assert await asyncio.to_thread(scheduler._run_external_worker_payload, payload, ack)
                    assert json.loads(ack.read_text(encoding='utf-8-sig'))['execution_id'] == run['execution_id']
                assert executions.get_execution(run['execution_id'])['delivery_outcome'] == 'queued'
                jobs.update_job(job['id'], {'workdir': str(tmp_path)})
                if count == 2:
                    # The session committed but the worker's queue acknowledgement was lost.
                    with monkeypatch.context() as mp:
                        mp.setattr(delivery_queue, '_finish', lambda *args, **kwargs: False)
                        assert await asyncio.to_thread(scheduler.drain_delivery_queue, {}, None) == 1
                assert await asyncio.to_thread(scheduler.drain_delivery_queue, {}, None) == 1
                assert executions.get_execution(run['execution_id'])['delivery_outcome'] == 'delivered'
                assert jobs.get_job(job['id'])['last_status'] == 'ok'
                items = (await session_inbox.list_items(connection, None, {}))['items']
                assert len(items) == count
                item = items[0]
                assert item['preview'] == 'Backup complete' and item['unread'] and not item['running']
                sid = item['session_id']
                filed = owner.persistence.bindings.receipt(sid).policy
                assert filed['cwd'] == str(workdir.resolve())
                assert json.loads(filed['terminal_json']) == {'TERMINAL_CWD': filed['cwd']}
                reader = _connection(owner)
                assert await session_inbox.list_items(reader, None, {}) == {'items': [], 'unread_count': 0}
                with pytest.raises(AuthorityRefusal, match='not_found'):
                    await session_inbox.mark_read(reader, None, {'session_id': sid})
                assert (await session_inbox.list_items(connection, None, {}))['unread_count'] == 1
                assert restore_local_session(owner, sid).session_id == sid
                # This is history, not a second way to admit a cron run.
                with pytest.raises(AuthorityRefusal, match='not_found'):
                    session_cron._create(owner, session_cron._actor(owner, None), {
                        'job_id': job['id'], 'request_id': run['execution_id'], 'extra_prompt': None})
                await session_inbox.mark_read(connection, None, {'session_id': sid})
                assert await asyncio.to_thread(scheduler._deliver_result, run, 'Backup complete') is None
                assert not (await session_inbox.list_items(connection, None, {}))['items'][0]['unread']
            with pytest.raises(AuthorityRefusal):
                await session_inbox.list_items(_connection(owner, capabilities=()), None, {})
            await session_inbox.continue_if_inbox(connection, SessionRef(owner.profile_id, sid))
            assert owner.persistence.bindings.receipt(sid).policy['source'] == 'gui'
            history = owner.persistence.messages.read_conversation(sid)
            assert owner.persistence.bindings.receipt(sid).policy['cwd'] == str(workdir.resolve())
            assert [(m.role, m.content) for m in history] == [('assistant', 'Backup complete')]
            receipt = owner.persistence.bindings.receipt(sid)
            owner.persistence.bindings.reset_target(
                epoch=owner.epoch, parent_session_id=sid, entry={**receipt.entry, 'session_id': 'new-chat'})
            assert await asyncio.to_thread(scheduler._deliver_result, run, 'Backup complete') is None
            assert not owner.persistence.messages.read_conversation('new-chat')
            assert owner.persistence.bindings.receipt(sid).policy['source'] == 'gui'
    finally:
        session_cron.unbind_owner(owner)


@pytest.mark.asyncio
@pytest.mark.platforms('posix')
async def test_script_reply_refuses_redirected_workdir(owner, tmp_path, monkeypatch):
    from cron import inbox
    from gateway import session_cron, session_inbox
    from gateway.session_contract import SessionRef
    from gateway.session_local_recovery import restore_local_session
    from persistence.core.errors import AuthorityRefusal

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    _wire_local_adapter(owner)
    project = tmp_path.resolve() / 'project'
    project.mkdir()
    job = dict(id='probe', execution_id='fire', no_agent=True, deliver='inbox', workdir=str(project))
    connection = _operator(owner)
    session_cron.bind_owner(owner)
    try:
        assert inbox.file_run(job, 'report') is None
        sid = (await session_inbox.list_items(connection, None, {}))['items'][0]['session_id']
        assert restore_local_session(owner, sid).session_id == sid
        project.rmdir()
        project.symlink_to(tmp_path, target_is_directory=True)
        with pytest.raises(AuthorityRefusal, match='invalid_params'):
            await session_inbox.continue_if_inbox(connection, SessionRef(owner.profile_id, sid))
        assert owner.persistence.bindings.receipt(sid).policy['source'] == 'cron'
    finally:
        session_cron.unbind_owner(owner)


@pytest.mark.asyncio
async def test_script_waits_for_serving_owner_without_blocking_other_sends(owner, tmp_path, monkeypatch):
    from cron import delivery_queue, jobs, scheduler
    from gateway import session_cron, session_inbox

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    with jobs.use_cron_store(tmp_path):
        job = {'id': 'probe', 'no_agent': True, 'execution_id': 'fire', 'deliver': 'inbox'}
        delivery_queue.enqueue('fire', job, 'kept')

        def send(run, content, failed):
            return scheduler._deliver_result(run, content, for_failure=failed)

        assert delivery_queue.drain(send, limit=1) == 0
        delivery_queue.enqueue('other', {'id': 'other', 'deliver': 'local'}, 'local only')
        assert delivery_queue.drain(send, limit=1) == 1
        assert delivery_queue.get_status('other')['status'] == 'delivered'
        assert delivery_queue.get_status('fire')['status'] == 'pending'
        session_cron.bind_owner(owner)
        try:
            with monkeypatch.context() as mp:
                mp.setattr(owner, 'retired', True, raising=False)
                assert scheduler.drain_delivery_queue({}, None) == 0
            assert scheduler.drain_delivery_queue({}, None) == 1
            items = (await session_inbox.list_items(_operator(owner), None, {}))['items']
            assert [item['preview'] for item in items] == ['kept']
        finally:
            session_cron.unbind_owner(owner)


@pytest.mark.asyncio
async def test_script_report_cannot_borrow_another_profiles_authority(owner, tmp_path, monkeypatch):
    from cron import scheduler
    from gateway import session_cron, session_inbox

    monkeypatch.setenv('HERMES_HOME', str(tmp_path / 'other'))
    session_cron.bind_owner(owner)
    try:
        job = {'id': 'probe', 'no_agent': True, 'execution_id': 'fire', 'deliver': 'inbox',
               'origin': {'platform': 'local', 'chat_id': 'other'}}
        assert scheduler._deliver_result(job, 'private report')
        assert not (await session_inbox.list_items(_connection(owner), None, {}))['items']
    finally:
        session_cron.unbind_owner(owner)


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
