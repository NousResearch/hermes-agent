"""Concurrent ``reload.mcp`` requests on the local path, against the real lock, the real MCP runtime and a
real HTTP MCP server (the ``reload_session`` fixture).

A request that finds the lock held waits for it, and may then coalesce onto the reload that finished
meanwhile instead of running its own. The tests pause the first reload at one point, its session refresh
(after its last config read, before it publishes what it loaded), by wrapping the real refresh; the
lock is the real one, observed only to know when the second request is waiting on it.
"""

from __future__ import annotations

import threading

from tests.tui_gateway.reload_mcp_fixtures import has_tool, write_config
from tests.waiting import wait_until
from tui_gateway import server


class _ObservedLock:
    """The real reload lock, plus an event set when a caller starts waiting on it."""

    def __init__(self, lock):
        self._lock, self.waiting = lock, threading.Event()

    def acquire(self, blocking=True):
        return self._lock.acquire(blocking)

    def release(self):
        self._lock.release()

    def __enter__(self):
        self.waiting.set()
        self._lock.acquire()
        return self

    def __exit__(self, *_exc):
        self._lock.release()


def _reload(params):
    return server._methods["reload.mcp"]("rid", {"confirm": True, **params})


class _Background:
    def __init__(self, params):
        self.response = None
        self._thread = threading.Thread(target=self._run, args=(params,), daemon=True)
        self._thread.start()

    def _run(self, params):
        self.response = _reload(params)

    def join(self):
        self._thread.join(timeout=60)
        assert not self._thread.is_alive(), "reload.mcp did not return"
        return self.response


def _pause_first_session_refresh(monkeypatch):
    """Hold the first reload between its last config read and publishing what it loaded."""
    # Rebound into the server module from methods_tools at import, so the static checker cannot see it.
    real, reached, resume = vars(server)["_refresh_live_sessions"], threading.Event(), threading.Event()

    def refresh(*args, **kwargs):
        if not reached.is_set():
            reached.set()
            assert resume.wait(timeout=60)
        return real(*args, **kwargs)

    monkeypatch.setattr(server, "_refresh_live_sessions", refresh)
    return reached, resume


def _second_request_while_the_first_finishes(monkeypatch, reload_session, first_params, second_params, *, edit=None):
    lock = _ObservedLock(server._mcp_reload_lock)
    monkeypatch.setattr(server, "_mcp_reload_lock", lock)
    reached, resume = _pause_first_session_refresh(monkeypatch)
    first = _Background({"session_id": reload_session.sid, **first_params})
    assert reached.wait(timeout=60)
    if edit is not None:
        edit()
    second = _Background({"session_id": reload_session.sid, **second_params})
    assert lock.waiting.wait(timeout=60)
    resume.set()
    return first.join(), second.join()


def test_a_revless_reload_never_rides_a_reload_that_read_the_config_before_the_edit(monkeypatch, reload_session):
    """The user adds a server and types ``/reload mcp`` while the config watcher's reload of the previous
    config is finishing: the typed reload connects the new server."""
    rev_before_edit = server._compute_mcp_rev()

    first, second = _second_request_while_the_first_finishes(
        monkeypatch, reload_session, {"rev": rev_before_edit}, {},
        edit=lambda: write_config(servers=reload_session.servers))

    assert first["result"]["loaded_rev"] == rev_before_edit
    assert "coalesced" not in second["result"]
    assert has_tool(reload_session.agent)


def test_a_watcher_reload_for_the_rev_just_loaded_coalesces(monkeypatch, reload_session):
    write_config(servers=reload_session.servers)
    rev = server._compute_mcp_rev()

    first, second = _second_request_while_the_first_finishes(monkeypatch, reload_session, {"rev": rev}, {"rev": rev})

    assert first["result"]["loaded_rev"] == rev
    assert second["result"]["coalesced"] is True
    assert has_tool(reload_session.agent)


def test_a_reload_whose_config_never_settles_reports_no_rev(monkeypatch, reload_session):
    """Every pass sees a newer config than the one it reconciled, so no rev read is known to be loaded:
    reporting one would let the config watcher record a config the servers never saw, and skip it."""
    from tools.mcp import manager

    real_reconcile, edits = manager.reconcile_mcp_servers_with_config, []

    def reconcile_then_edit():
        result = real_reconcile()
        edits.append(len(edits))
        # A longer name each time: the config cache keys on mtime and size, and these writes are fast.
        write_config(servers={**reload_session.servers, "later" * len(edits): {"url": reload_session.srv.url, "enabled": False}})
        return result

    monkeypatch.setattr(manager, "reconcile_mcp_servers_with_config", reconcile_then_edit)

    response = _reload({"rev": server._compute_mcp_rev()})

    assert response["result"]["loaded_rev"] == ""
    assert len(edits) == server._MCP_RELOAD_MAX_PASSES


def test_a_reload_whose_config_settles_reports_its_rev(reload_session):
    write_config(servers=reload_session.servers)
    rev = server._compute_mcp_rev()

    response = _reload({"rev": rev})

    assert rev and response["result"]["loaded_rev"] == rev
    wait_until(lambda: has_tool(reload_session.agent), timeout=10, what="the reloaded server's tool on the agent")
