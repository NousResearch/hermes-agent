"""A producer wake enters its route as the committed human turn, whatever the route's stored origin
says about labels and speakers, from a subagent's process, and over the relay."""
import asyncio
from types import SimpleNamespace

import pytest

import gateway.session_automation as automation
from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from gateway.session_identity import replace_source
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.core.errors import AuthorityRefusal
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.test_automation_compression_media import _admit_human, _discord_owner
from tests.gateway.test_automation_notification_category import _SOURCE, _authority, _native_owner


@pytest.mark.asyncio
@pytest.mark.parametrize('drift', [{'chat_name': 'renamed thread'}, {'user_name': None},
                                   {'user_id': '7'}, {'profile': 'work'}])
async def test_wake_admits_as_the_committed_turn_when_the_origin_drifted(tmp_path, monkeypatch, drift):
    runner, authority, _adapter, source, metadata = await _native_owner(tmp_path, monkeypatch, 'human-1')
    try:
        route, sid = metadata['gateway_session_key'], metadata['gateway_session_id']
        runner.session_store._entries[route].origin = replace_source(source, **drift)
        evt = {'type': 'completion', 'session_id': 'proc_x', 'session_key': route, 'platform': 'discord',
               'chat_id': '42', 'chat_type': 'dm', 'exit_code': 0, 'output': 'done', 'started_at': 1.0,
               'parent_session_id': sid}
        assert await runner._inject_watch_notification('[done]', evt) is True
        rows = authority.persistence.admissions.list(session_id=authority.logical_owner(sid), pending_only=False)
        human, wake = rows[0].payload['native_text_v1'], rows[-1].payload['native_text_v1']
        assert wake['source'] == {k: v for k, v in human['source'].items() if k != 'message_id'}
        assert wake['provenance'] == human['provenance']
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('thread_id', [None, '9'])
async def test_wake_refuses_another_user_on_a_per_user_route(tmp_path, monkeypatch, thread_id):
    fields = {**_SOURCE, 'chat_type': 'group', 'thread_id': thread_id}
    _runner, authority, adapter, _source, metadata = await _native_owner(
        tmp_path, monkeypatch, 'human-1', fields, group_sessions_per_user=True, thread_sessions_per_user=True)
    try:
        other = adapter.build_source(**{**fields, 'user_id': '7'})
        event = MessageEvent(text='notice', source=other, internal=True, metadata=dict(metadata))
        with pytest.raises(AuthorityRefusal, match='admission_conflict'):
            await authority.admit_automation(adapter, event, 'notice')
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
@pytest.mark.parametrize('compressed', [False, True])
async def test_subagent_process_notice_enters_its_parent_route_but_not_after_reset(tmp_path, monkeypatch, compressed):
    runner, _, authority, source = await _discord_owner(tmp_path, monkeypatch)
    root = (await _admit_human(runner, authority, MessageEvent(text='human', source=source, message_id='human'))).ref.session_id
    key = runner.session_store._generate_session_key(source)
    worker, nested = root + '-worker', root + '-nested'
    # Shaped like reserve_child_execution's rows (gateway/session_worker_child.py).
    seed_session(authority.persistence, worker, 'subagent', parent_session_id=root, model_config={'_delegate_from': root})
    seed_session(authority.persistence, nested, 'subagent', parent_session_id=worker,
                 model_config={'_delegate_from': worker})
    if compressed:
        seed_messages(authority.persistence, root, {'role': 'user', 'content': 'human'})
        authority.persistence.lineage.publish_compression_child(root, CompressionChild(session_id=root + '-tip', source='discord'),
                                                                [NewMessage.from_live({'role': 'user', 'content': 'summary'})],
                                                                require_compression_lease=False)
        assert runner.session_store.advance_compression_session(key, root, root + '-tip') is not None
    event = {'type': 'completion', 'session_id': 'proc-worker', 'started_at': 1,
             'session_key': key, 'parent_session_id': nested}
    assert await runner._inject_watch_notification('worker-finished', event) is True
    rows = authority.persistence.admissions.list(session_id=root, pending_only=False)
    assert len(rows) == 2 and 'worker-finished' in rows[-1].payload['text']
    runner.session_store.reset_session(key)
    # A notice pinned to a session /new closed is never admitted to the fresh one: dropped, or requeued
    # while the completion pre-flight reads a reset compression tip as uncertain.
    stale = dict(event, session_id='proc-old-worker')
    assert await runner._inject_watch_notification('old-worker', stale) is (False if compressed else None)
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_subagent_row_without_delegate_provenance_owns_no_route(tmp_path, monkeypatch):
    runner, _, authority, source = await _discord_owner(tmp_path, monkeypatch)
    root = (await _admit_human(runner, authority, MessageEvent(text='human', source=source, message_id='human'))).ref.session_id
    seed_session(authority.persistence, root + '-orphan', 'subagent', parent_session_id=root)
    event = {'type': 'completion', 'session_id': 'proc-orphan', 'started_at': 1,
             'session_key': runner.session_store._generate_session_key(source), 'parent_session_id': root + '-orphan'}
    # The completion pre-flight calls this pin gone, so admission must not take it either.
    assert await runner._inject_watch_notification('orphan', event) is None
    assert len(authority.persistence.admissions.list(session_id=root, pending_only=False)) == 1


@pytest.mark.asyncio
async def test_subagent_notice_is_dropped_after_its_resumed_child_was_switched_away(tmp_path, monkeypatch):
    runner, _, authority, source = await _discord_owner(tmp_path, monkeypatch)
    root = (await _admit_human(runner, authority, MessageEvent(text='human', source=source, message_id='human'))).ref.session_id
    key = runner.session_store._generate_session_key(source)
    worker = root + '-worker'
    seed_session(authority.persistence, worker, 'subagent', parent_session_id=root, model_config={'_delegate_from': root})
    # /resume the child, then /resume its parent: the child ends at a user boundary (session_switch).
    runner.session_store.switch_session(key, worker)
    runner.session_store.switch_session(key, root)
    event = {'type': 'completion', 'session_id': 'proc-worker', 'started_at': 1,
             'session_key': key, 'parent_session_id': worker}
    assert await runner._inject_watch_notification('worker-finished', event) is None
    assert len(authority.persistence.admissions.list(session_id=root, pending_only=False)) == 1


async def _resumed_delegate_route(tmp_path, monkeypatch):
    runner, _, authority, source = await _discord_owner(tmp_path, monkeypatch)
    root = (await _admit_human(runner, authority, MessageEvent(text='human', source=source, message_id='h1'))).ref.session_id
    key = runner.session_store._generate_session_key(source)
    child = root + '-worker'
    # A delegate run (shaped like reserve_child_execution's row) resumed on the chat with /resume <id> --all.
    seed_session(authority.persistence, child, 'subagent', parent_session_id=root, model_config={'_delegate_from': root})
    assert runner.session_store.switch_session(key, child) is not None
    await _admit_human(runner, authority, MessageEvent(text='on child', source=source, message_id='h2'))
    return runner, authority, source, key, child


def _compress(runner, authority, key, child):
    tip = child + '-tip'
    seed_messages(authority.persistence, child, {'role': 'user', 'content': 'on child'})
    authority.persistence.lineage.publish_compression_child(child, CompressionChild(session_id=tip, source='discord'),
                                                            [NewMessage.from_live({'role': 'user', 'content': 'summary'})],
                                                            require_compression_lease=False)
    assert runner.session_store.advance_compression_session(key, child, tip) is not None
    return tip


@pytest.mark.asyncio
async def test_wake_on_a_resumed_delegate_passes_preflight_after_compression(tmp_path, monkeypatch):
    from gateway.session_contract import SessionRef
    from gateway.session_envelope import check_native_route
    runner, authority, source, key, child = await _resumed_delegate_route(tmp_path, monkeypatch)
    tip = _compress(runner, authority, key, child)
    event = {'type': 'completion', 'session_id': 'proc', 'started_at': 1, 'session_key': key, 'parent_session_id': tip}
    assert await runner._inject_watch_notification('done', event) is True
    wake = authority.persistence.admissions.list(session_id=child)[-1]
    # The drain's pre-claim check (and startup recovery's): a refusal pauses the chat behind the wake.
    await check_native_route(runner, wake.payload, authority.physical_target(SessionRef(authority.profile_id, child)),
                             source, runner._adapter_for_source(source))
    authority.runner.session_store.close_all_db_handles()
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_notice_pinned_before_compression_reaches_the_resumed_delegate_chat(tmp_path, monkeypatch):
    runner, authority, _, key, child = await _resumed_delegate_route(tmp_path, monkeypatch)
    tip = _compress(runner, authority, key, child)
    # A process the resumed run started before compressing: the pre-flight and admission agree on the tip.
    assert (await runner._classify_completion_owner(child, key))[::2] == ('deliver', tip)
    event = {'type': 'completion', 'session_id': 'proc-before', 'started_at': 1, 'session_key': key,
             'parent_session_id': child}
    assert await runner._inject_watch_notification('before', event) is True
    authority.runner.session_store.close_all_db_handles()
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_process_notice_from_a_subagent_of_a_resumed_delegate_reaches_the_chat(tmp_path, monkeypatch):
    runner, authority, _, key, child = await _resumed_delegate_route(tmp_path, monkeypatch)
    nested = child + '-nested'  # delegate_task inside the resumed conversation
    seed_session(authority.persistence, nested, 'subagent', parent_session_id=child, model_config={'_delegate_from': child})
    event = {'type': 'completion', 'session_id': 'proc-nested', 'started_at': 1, 'session_key': key,
             'parent_session_id': nested}
    assert await runner._inject_watch_notification('nested done', event) is True
    assert 'nested done' in authority.persistence.admissions.list(session_id=child)[-1].payload['text']
    authority.runner.session_store.close_all_db_handles()
    await asyncio.sleep(0)


def _relay_adapter():
    from gateway.relay.adapter import RelayAdapter
    from gateway.relay.descriptor import CapabilityDescriptor
    from gateway.relay.ws_transport import WebSocketRelayTransport
    descriptor = CapabilityDescriptor(1, 'relay', 'Fixture', 4096, False, True, False, 'plain', 'chars')
    transport = WebSocketRelayTransport('http://127.0.0.1:1/relay', 'relay', '',
                                        gateway_id='fixture-gateway', upgrade_secret='fixture-secret')
    transport._ws = object()  # the connector proof requires a live socket
    transport._descriptors_by_platform['relay'] = descriptor
    return RelayAdapter(PlatformConfig(), descriptor, transport=transport), transport


def _relay_source(message_id=None):
    return SessionSource(platform=Platform.RELAY, chat_id='hub', chat_type='group', user_id='alex',
                         message_id=message_id, delivered_via_upstream_relay=True)


@pytest.mark.asyncio
async def test_relay_wake_row_reverifies_the_source_it_stores(tmp_path, monkeypatch):
    from gateway.session_envelope import restore_native
    from gateway.session_ingress_context import native_callback, register_transport_home, relay_callback
    runner, authority = await _authority(tmp_path, monkeypatch)
    adapter, transport = _relay_adapter()
    runner.adapters = {Platform.RELAY: adapter}
    runner._wire_adapter_handlers(adapter)
    register_transport_home(runner, None, tmp_path)
    try:
        human = MessageEvent(text='human', source=_relay_source('human-1'), message_id='human-1')
        with native_callback(runner, human, tmp_path), relay_callback(transport, human):
            await authority.admit_native(human)
        route = runner.session_store._generate_session_key(human.source)
        event = MessageEvent(text='notice', source=_relay_source(), internal=True, metadata={
            'gateway_session_key': route, 'gateway_session_id': runner.session_store.peek_session_id(route)})
        row = authority.persistence.admissions.get(admission_id=(
            await authority.admit_automation(adapter, event, 'notice')).admission_id)
        assert row is not None
        assert restore_native(row.payload, runner).source.message_id is None
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_wake_after_a_reset_borrows_the_previous_conversations_envelope(tmp_path, monkeypatch):
    """A conversation created by /new has no committed input yet. A background result dispatched from
    it must still reach it, borrowing the predecessor's identity (the live adapter revalidates the
    connector proof). Without the fallback it was refused not_found and dropped after 8 attempts."""
    runner, authority, _adapter, _source, metadata = await _native_owner(tmp_path, monkeypatch, 'human-1')
    try:
        route = metadata['gateway_session_key']
        fresh = runner.session_store.reset_session(route)
        assert fresh is not None and fresh.session_id != metadata['gateway_session_id']
        event = {'type': 'completion', 'session_id': 'proc-fresh', 'started_at': 1, 'session_key': route,
                 'parent_session_id': fresh.session_id}
        assert await runner._inject_watch_notification('fresh done', event) is True
        rows = authority.persistence.admissions.list(session_id=authority.logical_owner(fresh.session_id),
                                                     pending_only=False)
        wake = rows[-1]
        assert wake.payload['native_text_v1']['automation']['owner'] == fresh.session_id
        assert 'fresh done' in wake.payload['text']
        # The borrowed envelope passes the drain's pre-claim route proof, not only admission.
        from gateway.session_contract import SessionRef
        from gateway.session_envelope import check_native_route
        await check_native_route(runner, wake.payload,
                                 authority.physical_target(SessionRef(authority.profile_id, fresh.session_id)),
                                 _source, runner._adapter_for_source(_source))
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_wake_prefers_the_fresh_conversations_own_envelope(tmp_path, monkeypatch):
    """Once the fresh conversation admits a human message, its own envelope wins over the predecessor."""
    from gateway.session_ingress_context import native_callback
    runner, authority, adapter, _source, metadata = await _native_owner(tmp_path, monkeypatch, 'human-1')
    try:
        route = metadata['gateway_session_key']
        fresh = runner.session_store.reset_session(route)
        assert fresh is not None
        human = MessageEvent(text='fresh human', message_id='human-2',
                             source=adapter.build_source(chat_id='42', chat_type='dm', user_id='42',
                                                         user_name='human', message_id='human-2'))
        with native_callback(runner, human, tmp_path):
            await authority.admit_native(human)
        event = {'type': 'completion', 'session_id': 'proc-fresh', 'started_at': 1, 'session_key': route,
                 'parent_session_id': fresh.session_id}
        assert await runner._inject_watch_notification('fresh done', event) is True
        rows = authority.persistence.admissions.list(session_id=authority.logical_owner(fresh.session_id),
                                                     pending_only=False)
        current = next(r.payload['native_text_v1'] for r in reversed(rows[:-1])
                       if 'native_text_v1' in r.payload and 'automation' not in r.payload['native_text_v1'])
        wake = rows[-1].payload['native_text_v1']
        assert wake['source'] == {k: v for k, v in current['source'].items() if k != 'message_id'}
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_wake_walks_more_than_one_reset(tmp_path, monkeypatch):
    """Two resets in a row: the walk reaches the conversation that still holds the envelope."""
    runner, authority, _adapter, _source, metadata = await _native_owner(tmp_path, monkeypatch, 'human-1')
    try:
        route = metadata['gateway_session_key']
        runner.session_store.reset_session(route)
        fresh = runner.session_store.reset_session(route)
        assert fresh is not None
        event = {'type': 'completion', 'session_id': 'proc-twice', 'started_at': 1, 'session_key': route,
                 'parent_session_id': fresh.session_id}
        assert await runner._inject_watch_notification('twice done', event) is True
        rows = authority.persistence.admissions.list(session_id=authority.logical_owner(fresh.session_id),
                                                     pending_only=False)
        assert 'twice done' in rows[-1].payload['text']
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_wake_without_any_envelope_still_refuses(tmp_path, monkeypatch):
    """A route whose whole lineage has no committed input still refuses; the fallback is not a blanket admit."""
    runner, authority, adapter, _source, _metadata = await _native_owner(tmp_path, monkeypatch, 'human-1')
    try:
        empty_source = adapter.build_source(chat_id='99', chat_type='dm', user_id='42',
                                            user_name='human', message_id=None)
        empty = runner.session_store.get_or_create_session(empty_source)
        fresh = runner.session_store.reset_session(empty.session_key)
        assert fresh is not None
        event = MessageEvent(text='notice', source=empty_source,
                             internal=True, metadata={'gateway_session_key': empty.session_key,
                                                      'gateway_session_id': fresh.session_id})
        with pytest.raises(AuthorityRefusal, match='not_found'):
            await authority.admit_automation(adapter, event, 'notice')
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_wake_after_nine_resets_still_reaches_the_old_envelope(tmp_path, monkeypatch):
    """The bound is generous enough for a long reset chain; only a malformed chain exhausts it."""
    runner, authority, _adapter, _source, metadata = await _native_owner(tmp_path, monkeypatch, 'human-1')
    try:
        route = metadata['gateway_session_key']
        fresh = None
        for _ in range(9):
            fresh = runner.session_store.reset_session(route)
        assert fresh is not None
        event = {'type': 'completion', 'session_id': 'proc-nine', 'started_at': 1, 'session_key': route,
                 'parent_session_id': fresh.session_id}
        assert await runner._inject_watch_notification('nine done', event) is True
        rows = authority.persistence.admissions.list(session_id=authority.logical_owner(fresh.session_id),
                                                     pending_only=False)
        assert 'nine done' in rows[-1].payload['text']
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_wake_does_not_borrow_across_users_on_a_shared_route(tmp_path, monkeypatch):
    """A shared group route omits the sender, so a predecessor's envelope from another user is refused."""
    fields = {**_SOURCE, 'chat_type': 'group', 'thread_id': None}
    runner, authority, adapter, _source, metadata = await _native_owner(
        tmp_path, monkeypatch, 'human-1', fields, group_sessions_per_user=False)
    try:
        route = metadata['gateway_session_key']
        fresh = runner.session_store.reset_session(route)
        assert fresh is not None
        event = MessageEvent(text='notice', source=adapter.build_source(**{**fields, 'user_id': '7'}),
                             internal=True, metadata={'gateway_session_key': route,
                                                      'gateway_session_id': fresh.session_id,
                                                      'requester_user_id': '7'})
        with pytest.raises(AuthorityRefusal, match='not_found'):
            await authority.admit_automation(adapter, event, 'notice')
        # Without a producer identity the predecessor's last speaker is never borrowed either.
        legacy = MessageEvent(text='notice', source=adapter.build_source(**{**fields, 'user_id': '42'}),
                              internal=True, metadata={'gateway_session_key': route,
                                                       'gateway_session_id': fresh.session_id})
        with pytest.raises(AuthorityRefusal, match='not_found'):
            await authority.admit_automation(adapter, legacy, 'notice')
        # The same route's own user still resolves.
        own = MessageEvent(text='notice', source=adapter.build_source(**{**fields, 'user_id': '42'}),
                           internal=True, metadata={'gateway_session_key': route,
                                                    'gateway_session_id': fresh.session_id,
                                                    'requester_user_id': '42'})
        assert await authority.admit_automation(adapter, own, 'notice') is not None
        # The first wake's automation envelope must not let a second requester reuse user 42.
        again = MessageEvent(text='notice', source=adapter.build_source(**{**fields, 'user_id': '7'}),
                             internal=True, metadata={'gateway_session_key': route,
                                                      'gateway_session_id': fresh.session_id,
                                                      'requester_user_id': '7'})
        with pytest.raises(AuthorityRefusal, match='not_found'):
            await authority.admit_automation(adapter, again, 'notice')
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_wake_crosses_an_intermediate_compression_tip(tmp_path, monkeypatch):
    """Reset, compress, reset again: the walk normalizes the compression tip and reaches the envelope."""
    runner, authority, _adapter, _source, metadata = await _native_owner(tmp_path, monkeypatch, 'human-1')
    try:
        route = metadata['gateway_session_key']
        first = runner.session_store.reset_session(route)
        assert first is not None
        tip = first.session_id + '-tip'
        seed_messages(authority.persistence, first.session_id, {'role': 'user', 'content': 'fresh'})
        authority.persistence.lineage.publish_compression_child(
            first.session_id, CompressionChild(session_id=tip, source='discord'),
            [NewMessage.from_live({'role': 'user', 'content': 'summary'})], require_compression_lease=False)
        assert runner.session_store.advance_compression_session(route, first.session_id, tip) is not None
        second = runner.session_store.reset_session(route)
        assert second is not None
        assert authority.persistence.sessions.get(second.session_id).parent_session_id == tip
        event = {'type': 'completion', 'session_id': 'proc-compressed', 'started_at': 1,
                 'session_key': route, 'parent_session_id': second.session_id}
        assert await runner._inject_watch_notification('compressed done', event) is True
        rows = authority.persistence.admissions.list(session_id=authority.logical_owner(second.session_id),
                                                     pending_only=False)
        assert 'compressed done' in rows[-1].payload['text']
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_wake_does_not_borrow_a_legacy_unmarked_branch_parent(tmp_path, monkeypatch):
    """Old /branch children lack _branched_from; their ended parent is not a reset predecessor."""
    from gateway.session_automation import wake_route_envelope
    from gateway.session_contract import SessionRef

    _runner, authority, _adapter, _source, metadata = await _native_owner(tmp_path, monkeypatch, 'human-1')
    try:
        root = metadata['gateway_session_id']
        # The historic branch sequence closed the parent before creating the child.
        authority.persistence.sessions.end(root, 'branched')
        seed_session(authority.persistence, 'legacy-branch-child', 'telegram', parent_session_id=root)
        assert wake_route_envelope(
            authority, SessionRef(authority.profile_id, 'legacy-branch-child')) is None
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_wake_does_not_follow_a_delegate_or_branch_parent(tmp_path, monkeypatch):
    """Only a reset predecessor is borrowed; delegate and ended branch edges are not."""
    from gateway.session_automation import wake_route_envelope
    from gateway.session_contract import SessionRef
    _runner, authority, _adapter, _source, metadata = await _native_owner(tmp_path, monkeypatch, 'human-1')
    try:
        root = metadata['gateway_session_id']
        seed_session(authority.persistence, 'branch-test', 'telegram', parent_session_id=root,
                     model_config={'_branched_from': root})
        seed_session(authority.persistence, 'delegate-test', 'subagent', parent_session_id=root,
                     model_config={'_delegate_from': root})
        authority.persistence.sessions.end(root, 'session_switch')  # /branch --here closes the parent
        assert wake_route_envelope(authority, SessionRef(authority.profile_id, 'branch-test')) is None
        assert wake_route_envelope(authority, SessionRef(authority.profile_id, 'delegate-test')) is None
        assert wake_route_envelope(authority, SessionRef(authority.profile_id, root)) is not None
    finally:
        authority.runner.session_store.close_all_db_handles()


@pytest.mark.asyncio
async def test_consecutive_route_wakes_on_a_shared_route_keep_landing(tmp_path, monkeypatch):
    """A /loop or Kanban wake names no requester (``admit_route_wake``): on a shared group route the
    second tick borrows the first tick's own automation envelope, exactly as before the reset
    fallback existed, instead of being refused ``not_found`` until someone speaks again."""
    from gateway.session_automation import admit_route_wake
    fields = {**_SOURCE, 'chat_type': 'group', 'thread_id': None}
    runner, authority, adapter, source, metadata = await _native_owner(
        tmp_path, monkeypatch, 'human-1', fields, group_sessions_per_user=False)
    try:
        for tick in ('tick-1', 'tick-2', 'tick-3'):
            assert await admit_route_wake(runner, adapter, source, tick, 'loop-tick') is True, tick
        rows = authority.persistence.admissions.list(
            session_id=authority.logical_owner(metadata['gateway_session_id']), pending_only=False)
        assert [r.payload['text'] for r in rows[-3:]] == ['tick-1', 'tick-2', 'tick-3']
    finally:
        authority.runner.session_store.close_all_db_handles()


class _AdmissionsSpy:
    """The admissions facade with a spy on the history scan (``list``)."""

    def __init__(self, admissions):
        self._admissions = admissions
        self.list_calls = []

    def __getattr__(self, name):
        return getattr(self._admissions, name)

    def list(self, **kwargs):
        self.list_calls.append(kwargs)
        return self._admissions.list(**kwargs)


class _PersistenceSpy:
    """The persistence facade whose ``admissions`` is the spy above."""

    def __init__(self, persistence):
        self._persistence = persistence
        self.admissions = _AdmissionsSpy(persistence.admissions)

    def __getattr__(self, name):
        return getattr(self._persistence, name)


@pytest.mark.asyncio
async def test_committed_envelope_reads_the_newest_row_without_scanning_the_ledger(tmp_path, monkeypatch):
    """The unfiltered delivery read asks the ledger for the newest native envelope; only a filtered
    read (a shared route's requester) still walks the list."""
    from gateway.session_automation import committed_route_envelope

    runner, authority, _adapter, _source, metadata = await _native_owner(tmp_path, monkeypatch, 'human-1')
    try:
        spy = _PersistenceSpy(authority.persistence)
        monkeypatch.setattr(automation, 'authority_persistence', lambda _authority: spy)
        entry = SimpleNamespace(session_id=metadata['gateway_session_id'])
        envelope = committed_route_envelope(authority, entry)
        rows = authority.persistence.admissions.list(
            session_id=authority.logical_owner(metadata['gateway_session_id']), pending_only=False)
        assert envelope == rows[-1].payload['native_text_v1']
        assert spy.admissions.list_calls == [], 'the unfiltered read must not walk the session ledger'
        requester = rows[-1].payload['native_text_v1']['source']['user_id']
        assert committed_route_envelope(authority, entry, human_only=True, user_id=requester) is not None
        assert len(spy.admissions.list_calls) == 1
    finally:
        runner.session_store.close_all_db_handles()
