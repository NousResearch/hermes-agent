"""Behavior tests for the built-in memory → external provider bridge.

The bridge lives behind the MemoryManager interface
(``MemoryManager.notify_memory_tool_write``): the agent loop hands over the raw
built-in memory tool result + args, and the manager decides whether/what to
mirror to external providers. These tests drive that method with a fake
external provider and assert which ``on_memory_write`` calls land.
"""

import json

import pytest

from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider


class _RecordingProvider(MemoryProvider):
    """Minimal external provider that records on_memory_write calls."""

    def __init__(self) -> None:
        self.calls = []

    @property
    def name(self) -> str:
        return "recording"

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        pass

    def get_tool_schemas(self):
        return []

    def shutdown(self) -> None:
        pass

    def on_memory_write(self, action, target, content, metadata=None):
        self.calls.append({
            "action": action,
            "target": target,
            "content": content,
            "metadata": dict(metadata or {}),
        })


def _manager_with_provider():
    mgr = MemoryManager()
    provider = _RecordingProvider()
    mgr.add_provider(provider)
    return mgr, provider


def test_notifies_remove_with_old_text_after_success():
    mgr, provider = _manager_with_provider()
    mgr.notify_memory_tool_write(
        json.dumps({"success": True}),
        {"action": "remove", "target": "memory", "old_text": "stale preference entry"},
    )
    assert provider.calls == [
        {
            "action": "remove",
            "target": "memory",
            "content": "",
            "metadata": {"old_text": "stale preference entry"},
        }
    ]






@pytest.mark.parametrize("tool_result", [None, [], object(), "not-json"])
def test_skips_unrecognized_tool_result_shape(tool_result):
    mgr, provider = _manager_with_provider()
    mgr.notify_memory_tool_write(
        tool_result,
        {"action": "add", "target": "memory", "content": "new fact"},
    )
    assert provider.calls == []






def test_build_metadata_callback_is_merged_per_op():
    mgr, provider = _manager_with_provider()
    mgr.notify_memory_tool_write(
        json.dumps({"success": True}),
        {"action": "add", "target": "memory", "content": "fact"},
        build_metadata=lambda: {"session_id": "s1", "tool_name": "memory"},
    )
    assert provider.calls == [
        {
            "action": "add",
            "target": "memory",
            "content": "fact",
            "metadata": {"session_id": "s1", "tool_name": "memory"},
        }
    ]


@pytest.mark.parametrize('batch,operations,previous', [
    (False, [{'action': 'remove', 'old_text': 'Prefers tea'}], ['Prefers tea']),
    (False, [{'action': 'patch', 'old_text': 'Prefers tea', 'new_text': 'Prefers coffee'}], ['Prefers tea']),
    (True, [{'action': 'remove', 'old_text': 'Prefers tea'}], ['Prefers tea']),
    (True, [{'action': 'patch', 'old_text': 'Prefers tea', 'new_text': 'Prefers coffee'}], ['Prefers tea']),
    (True, [
        {'action': 'add', 'content': 'Uses the blue notebook'},
        {'action': 'patch', 'old_text': 'blue notebook', 'new_text': 'green notebook'},
        {'action': 'remove', 'old_text': 'green notebook'},
    ], [None, 'Uses the blue notebook', 'Uses the green notebook']),
])
def test_committed_entry_identity_comes_from_locked_store(
    tmp_path, monkeypatch, batch, operations, previous
):
    target = 'memory'
    from contextlib import contextmanager
    from tools import memory_tool_store
    from tools.memory_tool import MemoryStore, memory_tool

    monkeypatch.setattr('tools.memory_tool.get_memory_dir', lambda: tmp_path)
    store = MemoryStore()
    store.load_from_disk()
    store.add(target, 'Prefers tea')
    store.add(target, 'Prefers tea with milk')
    manager, provider = _manager_with_provider()
    locked = False
    lock = store._file_lock
    match = memory_tool_store._find_unique_match

    @contextmanager
    def checked_lock(path):
        nonlocal locked
        with lock(path):
            locked = True
            try:
                yield
            finally:
                locked = False

    def checked_match(entries, old_text):
        assert locked
        assert provider.calls == []
        return match(entries, old_text)

    monkeypatch.setattr(store, '_file_lock', checked_lock)
    monkeypatch.setattr(memory_tool_store, '_find_unique_match', checked_match)
    args = {'target': target, **({'operations': operations} if batch else operations[0])}
    result = memory_tool(store=store, **args)
    assert json.loads(result)['success'] is True
    assert not locked
    assert provider.calls == []
    reloaded = MemoryStore()
    reloaded.load_from_disk()
    assert reloaded._entries_for(target) == store._entries_for(target)

    manager.notify_memory_tool_write(result, args, build_metadata=lambda: {'session_id': 'test'})
    assert [call['action'] for call in provider.calls] == [
        'replace' if op['action'] == 'patch' else op['action'] for op in operations]
    assert [call['metadata'].get('previous_content') for call in provider.calls] == previous
    assert all(call['metadata']['session_id'] == 'test' for call in provider.calls)
    assert 'Prefers tea with milk' in store._entries_for(target)


def test_previous_content_cannot_come_from_uncommitted_arguments():
    manager, provider = _manager_with_provider()
    args = {'action': 'remove', 'old_text': 'partial', 'previous_content': 'Untrusted argument'}
    manager.notify_memory_tool_write(
        {'success': True}, args, build_metadata=lambda: {'previous_content': 'Uncommitted metadata'}
    )
    assert provider.calls[0]['metadata'] == {'old_text': 'partial'}


@pytest.mark.parametrize('batch', [False, True, 'pattern'])
def test_patch_mirrors_as_a_replace_of_the_whole_entry(tmp_path, monkeypatch, batch):
    from tools.memory_tool import MemoryStore, memory_tool

    monkeypatch.setattr('tools.memory_tool.get_memory_dir', lambda: tmp_path)
    store = MemoryStore()
    store.load_from_disk()
    store.add('memory', 'Server runs on port 8080 behind nginx')
    manager, provider = _manager_with_provider()
    ops = [{'action': 'patch', 'old_text': 'port 8080', 'content': 'port 9090'},
           {'action': 'patch', 'old_text': 'nginx', 'content': 'caddy'}]
    if batch == 'pattern':
        ops[0] = {'action': 'patch', 'pattern': r'PORT\s+8080', 'content': 'port 9090'}
    for args in ([{'target': 'memory', 'operations': ops}] if batch else [{'target': 'memory', **op} for op in ops]):
        result = memory_tool(store=store, **args)
        assert json.loads(result)['success'] is True
        manager.notify_memory_tool_write(result, args)
    assert [(c['action'], c['content'], c['metadata']['previous_content']) for c in provider.calls] == [
        ('replace', 'Server runs on port 9090 behind nginx', 'Server runs on port 8080 behind nginx'),
        ('replace', 'Server runs on port 9090 behind caddy', 'Server runs on port 9090 behind nginx'),
    ]


def test_identical_writes_reach_the_provider_once_with_the_committed_version(tmp_path, monkeypatch):
    from tools.memory_tool import MemoryStore, memory_tool

    monkeypatch.setattr('tools.memory_tool.get_memory_dir', lambda: tmp_path)
    store = MemoryStore()
    store.load_from_disk()
    manager, provider = _manager_with_provider()

    def write(args):
        result = memory_tool(store=store, **args)
        manager.notify_memory_tool_write(result, args, scope_version=store.committed_version('memory'))

    for _ in range(10):
        write({'target': 'memory', 'action': 'add', 'content': 'User prefers tabs'})
    for _ in range(10):
        write({'target': 'memory', 'operations': [{'action': 'add', 'content': 'User prefers tabs'}]})
    write({'target': 'memory', 'operations': [{'action': 'add', 'content': 'User prefers tabs'},
                                              {'action': 'add', 'content': 'Deploys on Fridays'}]})

    assert [(c['action'], c['content']) for c in provider.calls] == [
        ('add', 'User prefers tabs'), ('add', 'Deploys on Fridays')]
    first, second = (c['metadata']['scope_version'] for c in provider.calls)
    assert first != second and second == store.committed_version('memory')
    reloaded = MemoryStore()
    reloaded.load_from_disk()
    assert reloaded.committed_version('memory') == second


def test_an_edit_during_review_stays_pending_after_the_examined_version_clears():
    from agent.memory_provider import CommittedScopeVersions

    versions = CommittedScopeVersions()
    for _ in range(10):
        versions.note('memory', 'v1')
    examined = versions.pending()
    assert examined == {'memory': 'v1'}
    versions.note('memory', 'v2')  # a new committed edit lands while the review runs
    versions.note('user', 'u1')
    versions.mark_examined(examined)
    assert versions.pending() == {'memory': 'v2', 'user': 'u1'}
    versions.mark_examined(versions.pending())
    assert versions.pending() == {}


def test_memory_bridge_captures_version_from_own_commit_not_later_or_failed_writer(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from agent.inline_tool_executors import InlineToolContext, _memory
    from tools.memory_tool_store import MemoryStore, _entries_version

    monkeypatch.setattr('tools.memory_tool.get_memory_dir', lambda: tmp_path)
    store = MemoryStore()
    store.load_from_disk()
    manager, provider = _manager_with_provider()
    expected_v1 = _entries_version(['Fact A'])

    # Interleave a concurrent writer (and a failing disk write) between memory_tool() returning
    # and notify_memory_tool_write() running on the same shared MemoryStore.
    real_write_file = store._write_file
    def _write_with_interleave(path, entries):
        real_write_file(path, entries)
        if entries == ['Fact A']:
            # Simulate a concurrent writer mutating store entries in memory before failing to persist.
            store.memory_entries = ['Fact A', 'Uncommitted B']

    monkeypatch.setattr(store, '_write_file', _write_with_interleave)
    agent = SimpleNamespace(
        _memory_store=store,
        _memory_manager=manager,
        _build_memory_write_metadata=lambda **kw: dict(kw),
    )
    ctx = InlineToolContext(effective_task_id='t1', tool_call_id='tc1')
    _memory(agent, {'target': 'memory', 'action': 'add', 'content': 'Fact A'}, ctx)

    assert len(provider.calls) == 1
    assert provider.calls[0]['metadata']['scope_version'] == expected_v1

    # Also verify a failed _write_file never mutates in-memory entries or committed_version.
    store.load_from_disk()
    before_version = store.committed_version('memory')
    monkeypatch.setattr(store, '_write_file', lambda p, e: (_ for _ in ()).throw(OSError('disk full')))
    with pytest.raises(OSError, match='disk full'):
        store.add('memory', 'Should Not Persist')
    assert store.committed_version('memory') == before_version
    assert store.memory_entries == ['Fact A']
