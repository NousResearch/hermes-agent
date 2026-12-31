"""api_server keeps one memory provider per session across requests (#120116)."""

from types import SimpleNamespace

from gateway.platforms.api_server_memory_sessions import ApiServerMemorySessions


class _Manager:
    def __init__(self):
        self.shut_down = False

    def flush_pending(self, timeout=None):
        return True

    def shutdown_all(self):
        self.shut_down = True


def _agent(manager, session_id="sess-1", user_id=""):
    return SimpleNamespace(_memory_manager=manager, session_id=session_id, _user_id=user_id)


def test_manager_survives_across_requests_and_is_exclusive_per_home(monkeypatch):
    registry = ApiServerMemorySessions(max_size=8, idle_ttl_secs=3600.0)
    home = ["home-a"]
    monkeypatch.setattr(ApiServerMemorySessions, "_owner_home", staticmethod(lambda: (home[0], None)))
    # Shutdowns run inline so the assertion below does not race a daemon thread.
    monkeypatch.setattr(registry, "_shutdown_async", registry._shutdown)

    assert registry.checkout("sess-1") is None  # first request builds its own
    manager = _Manager()
    registry.checkin(_agent(manager))
    assert registry.checkout("sess-1") is manager  # next request on the session gets it back
    assert registry.checkout("sess-1") is None  # ...exclusively: a concurrent request builds a new one
    loser = _Manager()
    registry.checkin(_agent(manager))
    registry.checkin(_agent(loser))  # the concurrent request checks in behind the winner
    assert manager.shut_down and not loser.shut_down
    # Same session id under another profile home is a different key (#120116 x multiplex).
    home[0] = "home-b"
    assert registry.checkout("sess-1") is None
    home[0] = "home-a"
    assert registry.checkout("sess-1") is loser


def test_two_users_do_not_share_a_session_manager(monkeypatch):
    registry = ApiServerMemorySessions(max_size=8, idle_ttl_secs=3600.0)
    monkeypatch.setattr(ApiServerMemorySessions, "_owner_home", staticmethod(lambda: ("home", None)))
    monkeypatch.setattr(registry, "_shutdown_async", registry._shutdown)
    first, second = _Manager(), _Manager()
    registry.checkin(_agent(first, user_id="person-a"))
    registry.checkin(_agent(second, user_id="person-b"))
    assert registry.checkout("sess-1", user_id="person-a") is first
    assert registry.checkout("sess-1", user_id="person-b") is second
    assert not first.shut_down and not second.shut_down


def test_a_manager_parked_past_the_retry_horizon_is_not_handed_to_a_reused_id(monkeypatch):
    """A swept session's fence ages out at the retry horizon, after which its id may name a new
    session: that session must not adopt the previous one's provider (and its prefetched recall)."""
    import time
    from persistence.authority.vocabulary import RETRY_HORIZON_S
    registry = ApiServerMemorySessions(max_size=8, idle_ttl_secs=10 * RETRY_HORIZON_S)
    monkeypatch.setattr(ApiServerMemorySessions, "_owner_home", staticmethod(lambda: ("home-a", None)))
    monkeypatch.setattr(registry, "_shutdown_async", registry._shutdown)
    swept = _Manager()
    registry.checkin(_agent(swept, "user-42"))
    later = time.time() + RETRY_HORIZON_S + 60
    monkeypatch.setattr(time, "time", lambda: later)
    assert registry.checkout("user-42") is None
    assert swept.shut_down


def test_a_manager_checked_in_after_close_is_shut_down_not_parked(monkeypatch):
    """A turn that ends after adapter disconnect sealed the registry has no later close to drain it (#165801)."""
    registry = ApiServerMemorySessions(max_size=8, idle_ttl_secs=3600.0)
    monkeypatch.setattr(ApiServerMemorySessions, "_owner_home", staticmethod(lambda: ("home-a", None)))
    registry.close_all()
    late = _Manager()
    registry.checkin(_agent(late))
    assert late.shut_down and registry.parked() == {}


def test_close_all_waits_for_an_eviction_still_draining(monkeypatch):
    """``close_all`` returns only after an eviction thread started before it has shut its manager down (#165801)."""
    import threading
    registry = ApiServerMemorySessions(max_size=8, idle_ttl_secs=3600.0)
    monkeypatch.setattr(ApiServerMemorySessions, "_owner_home", staticmethod(lambda: ("home-a", None)))
    draining, release = threading.Event(), threading.Event()

    class _Draining(_Manager):
        def flush_pending(self, timeout=None):
            draining.set()
            release.wait(10)
            return True

    class _Parked(_Manager):
        def shutdown_all(self):  # close_all shuts parked managers down before it waits on evictions
            super().shutdown_all()
            release.set()

    evicted = _Draining()
    registry.checkin(_agent(evicted, "sess-1"))
    registry.checkin(_agent(_Manager(), "sess-1"))  # displaces ``evicted`` onto an eviction thread
    assert draining.wait(10)
    registry.checkin(_agent(_Parked(), "sess-2"))
    registry.close_all()
    assert evicted.shut_down, "close_all returned while an eviction was still draining"


def test_close_all_tolerates_unstarted_and_failed_eviction_threads(monkeypatch):
    """``close_all`` never raises RuntimeError when racing an unstarted eviction thread or a failed start (#165801)."""
    import threading
    from agent import memory_provider

    registry = ApiServerMemorySessions(max_size=8, idle_ttl_secs=3600.0)
    monkeypatch.setattr(ApiServerMemorySessions, "_owner_home", staticmethod(lambda: ("home-a", None)))
    real_spawn = memory_provider.spawn_context_thread
    before_start, allow_start = threading.Event(), threading.Event()

    class _GatedThread:
        def __init__(self, inner):
            self._inner = inner

        def start(self):
            before_start.set()
            assert allow_start.wait(10)
            self._inner.start()

    monkeypatch.setattr(
        memory_provider, "spawn_context_thread", lambda *a, **kw: _GatedThread(real_spawn(*a, **kw)))

    evicted = _Manager()
    registry.checkin(_agent(evicted, "sess-1"))
    displacer = threading.Thread(target=registry.checkin, args=(_agent(_Manager(), "sess-1"),), daemon=True)
    displacer.start()
    assert before_start.wait(10)
    # Eviction is registered in _evictions before thread.start() has run: close_all must not raise RuntimeError.
    assert registry.close_all(timeout=0.0) is False
    allow_start.set()
    displacer.join(10)
    assert registry.close_all(timeout=10.0) is True
    assert evicted.shut_down

    # A failed thread.start() must also clear its completion event so close_all cannot hang.
    failing = ApiServerMemorySessions(max_size=8, idle_ttl_secs=3600.0)

    class _FailingThread:
        def start(self):
            raise RuntimeError("cannot start thread")

    monkeypatch.setattr(memory_provider, "spawn_context_thread", lambda *a, **kw: _FailingThread())
    failing.checkin(_agent(_Manager(), "sess-1"))
    import pytest
    with pytest.raises(RuntimeError, match="cannot start thread"):
        failing.checkin(_agent(_Manager(), "sess-1"))
    assert failing.close_all(timeout=10.0) is True
