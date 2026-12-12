"""``_poll_lineage`` on a Persistence handle reuses its answer for a few seconds, per handle.

Every open tab polls ``subagent.list`` and ``process.list`` each 1-5 s, and each poll walked the whole
compression chain. The cache must never serve another handle's (or profile's) answer, must age out, and
a compression must show at once in the continuation's lineage.
"""
import threading

import pytest

from gateway import session_ancillary
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    fake = _Clock()
    monkeypatch.setattr(session_ancillary, '_clock', fake)
    return fake


@pytest.fixture
def walks(monkeypatch):
    """Session ids whose lineage was read from storage, in order."""
    seen, walk = [], session_ancillary._persistence_lineage

    def counted(db, session_id):
        seen.append(session_id)
        return walk(db, session_id)
    monkeypatch.setattr(session_ancillary, '_persistence_lineage', counted)
    return seen


def _store(home):
    return open_persistence(profile_scope(home=home))


def _chain(store):
    """``root`` compressed into ``mid``, compressed into ``tip``."""
    seed_session(store, 'root', 'cli', end_reason='compression')
    seed_session(store, 'mid', 'cli', parent_session_id='root', end_reason='compression')
    seed_session(store, 'tip', 'cli', parent_session_id='mid')


def _compress(store, parent, child):
    store.lineage.publish_compression_child(
        parent, CompressionChild(session_id=child, source='cli'),
        [NewMessage.from_live({'role': 'user', 'content': 'hi'})], require_compression_lease=False)


def test_a_repeat_read_inside_the_ttl_is_served_without_a_walk(tmp_path, clock, walks):
    with _store(tmp_path) as store:
        _chain(store)
        first = session_ancillary._poll_lineage(store, 'tip')
        clock.now += session_ancillary._LINEAGE_TTL_S - 0.1
        again = session_ancillary._poll_lineage(store, 'tip')
    assert first == again == frozenset({'root', 'mid', 'tip'})
    assert walks == ['tip']


def test_an_entry_past_the_ttl_is_read_again(tmp_path, clock, walks):
    """An out-of-band ancestor edit (here: ``mid`` ended by compression after the first read) shows once the
    entry ages out, and not before."""
    with _store(tmp_path) as store:
        seed_session(store, 'root', 'cli', end_reason='compression')
        seed_session(store, 'mid', 'cli', parent_session_id='root')
        seed_session(store, 'tip', 'cli', parent_session_id='mid')
        assert session_ancillary._poll_lineage(store, 'tip') == frozenset({'tip'})
        store.sessions.end('mid', 'compression')
        # Non-poll callers (process stop and transcript ownership) must see the edit immediately.
        assert session_ancillary._compression_lineage(store, 'tip') == frozenset({'root', 'mid', 'tip'})
        clock.now += session_ancillary._LINEAGE_TTL_S / 2
        assert session_ancillary._poll_lineage(store, 'tip') == frozenset({'tip'})
        clock.now += session_ancillary._LINEAGE_TTL_S
        assert session_ancillary._poll_lineage(store, 'tip') == frozenset({'root', 'mid', 'tip'})
    assert walks == ['tip', 'tip', 'tip']


def test_each_profile_and_each_handle_keeps_its_own_entries(tmp_path, clock, walks):
    """The same session id names different conversations in two profiles; a second handle on the same
    profile reads storage itself instead of trusting the first handle's entry."""
    with _store(tmp_path / 'a') as a, _store(tmp_path / 'b') as b:
        _chain(a)
        seed_session(b, 'tip', 'cli')
        assert session_ancillary._poll_lineage(a, 'tip') == frozenset({'root', 'mid', 'tip'})
        assert session_ancillary._poll_lineage(b, 'tip') == frozenset({'tip'})
        with _store(tmp_path / 'a') as a2:
            assert session_ancillary._poll_lineage(a2, 'tip') == frozenset({'root', 'mid', 'tip'})
        assert session_ancillary._poll_lineage(a, 'tip') == frozenset({'root', 'mid', 'tip'})
    assert walks == ['tip', 'tip', 'tip']


def test_a_compression_inside_the_ttl_shows_in_the_continuation_at_once(tmp_path, clock, walks):
    """The continuation's lineage includes its parent on the first read after the compression, even when
    the continuation id was polled (no row yet) just before it, and the parent's cached entry stays right."""
    with _store(tmp_path) as store:
        seed_session(store, 'chat', 'cli')
        seed_messages(store, 'chat', {'role': 'user', 'content': 'hi'})
        assert session_ancillary._poll_lineage(store, 'chat') == frozenset({'chat'})
        assert session_ancillary._poll_lineage(store, 'chat-2') == frozenset({'chat-2'})
        _compress(store, 'chat', 'chat-2')
        clock.now += 0.1
        assert session_ancillary._poll_lineage(store, 'chat-2') == frozenset({'chat', 'chat-2'})
        assert session_ancillary._poll_lineage(store, 'chat') == frozenset({'chat'})
        _compress(store, 'chat-2', 'chat-3')
        assert session_ancillary._poll_lineage(store, 'chat-3') == frozenset({'chat', 'chat-2', 'chat-3'})
    assert walks == ['chat', 'chat-2', 'chat-2', 'chat-3']


def test_entries_are_bounded_per_handle_least_recently_used_first(tmp_path, clock, walks, monkeypatch):
    monkeypatch.setattr(session_ancillary, '_LINEAGE_CACHE_MAX', 2)
    with _store(tmp_path) as store:
        for sid in ('s1', 's2', 's3'):
            seed_session(store, sid, 'cli')
        lineage = session_ancillary._poll_lineage
        lineage(store, 's1')
        lineage(store, 's2')
        lineage(store, 's1')  # s1 is now the most recent: s2 goes when s3 arrives
        lineage(store, 's3')
        assert list(session_ancillary._lineage_cache[store]) == ['s1', 's3']
        lineage(store, 's1')
        lineage(store, 's2')
    assert walks == ['s1', 's2', 's3', 's2']


def test_a_closed_handle_refuses_even_with_a_live_entry(tmp_path, clock):
    store = _store(tmp_path)
    _chain(store)
    assert session_ancillary._poll_lineage(store, 'tip') == frozenset({'root', 'mid', 'tip'})
    store.close()
    with pytest.raises(RuntimeError):
        session_ancillary._poll_lineage(store, 'tip')


def test_concurrent_readers_get_the_same_answer(tmp_path):
    with _store(tmp_path) as store:
        _chain(store)
        results, errors = [], []

        def poll():
            try:
                for _ in range(50):
                    results.append(session_ancillary._poll_lineage(store, 'tip'))
            except Exception as exc:  # noqa: BLE001 -- surfaced by the assert below
                errors.append(exc)
        threads = [threading.Thread(target=poll) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert not errors
    assert set(results) == {frozenset({'root', 'mid', 'tip'})} and len(results) == 400
