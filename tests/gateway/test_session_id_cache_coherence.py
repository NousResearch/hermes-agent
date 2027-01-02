"""#45966 / #46237: after each of this process's own turns the cached agent's message-count
snapshot is re-baselined to the stored count, so the cross-process guard does not rebuild it.
REAL cache lock.
"""

import threading

import pytest

from tests.fixtures.storage_seed import seed_messages, seed_session


# Storage interface handles the tests opened; closed after each test.
_STORAGE_HANDLES = []


@pytest.fixture(autouse=True)
def _close_storage_handles():
    yield
    while _STORAGE_HANDLES:
        _STORAGE_HANDLES.pop().close()


def _storage_handle(home):
    """A storage interface handle on ``home``'s state.db, closed after the test."""
    from persistence_assembly import open_persistence, profile_scope

    _STORAGE_HANDLES.append(open_persistence(profile_scope(home=home)))
    return _STORAGE_HANDLES[-1]


def _make_runner():
    """Create a minimal GatewayRunner with just the cache infrastructure."""
    from gateway.run import GatewayRunner

    class _Runner(GatewayRunner):
        persistence = None  # the storage interface handle the test gives the runner

    runner = _Runner.__new__(_Runner)
    runner._agent_cache = {}
    runner._agent_cache_lock = threading.Lock()
    return runner


class TestSessionIdCacheCoherence:

    @pytest.mark.asyncio
    async def test_same_session_id_turns_still_reuse(self, tmp_path):
        """#46237 / #45966 invariant: consecutive same-session turns must
        REUSE the cached agent (prompt cache preserved)."""
        db = _storage_handle(tmp_path)
        seed_session(db, "s1", "telegram")
        runner = _make_runner()
        runner.persistence = _storage_handle(tmp_path)
        agent = object()

        _row = db.sessions.get("s1")
        build_count = _row.message_count if _row else 0
        with runner._agent_cache_lock:
            runner._agent_cache["telegram:s1"] = (agent, "sig", build_count, "s1")

        for _ in range(1, 6):
            seed_messages(db, "s1", {"role": "user", "content": "u"})
            seed_messages(db, "s1", {"role": "assistant", "content": "a"})
            # Post-turn re-baseline (the #46237 fix).
            await runner._refresh_agent_cache_message_count("telegram:s1", "s1")
            # The production guard reuses only while the snapshot equals the stored count.
            with runner._agent_cache_lock:
                assert runner._agent_cache["telegram:s1"][2] == db.sessions.get("s1").message_count

        with runner._agent_cache_lock:
            assert runner._agent_cache["telegram:s1"][0] is agent
