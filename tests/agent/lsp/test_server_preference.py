"""Several language servers may claim one extension: the first healthy, enabled one serves the file."""
from __future__ import annotations

import asyncio
import contextlib
import logging

import pytest

from agent.lsp import eventlog, manager, servers
from agent.lsp.edit_check import EditChecks
from agent.lsp.manager import LSPService
from agent.lsp.servers import ServerDef, SpawnSpec


@contextlib.contextmanager
def _lsp_events(level: int = logging.DEBUG):
    """The LSP event-log lines at or above ``level`` emitted inside the block."""
    lines: list[str] = []
    handler = logging.Handler(level)
    handler.emit = lambda record: lines.append(record.getMessage())
    old_level = eventlog.event_log.level
    eventlog.event_log.addHandler(handler)
    eventlog.event_log.setLevel(logging.DEBUG)
    try:
        yield lines
    finally:
        eventlog.event_log.removeHandler(handler)
        eventlog.event_log.setLevel(old_level)


def _server(server_id: str, *, installed: bool = False, root=None, spawn=None) -> ServerDef:
    def default_spawn(spawn_root, _ctx):
        return SpawnSpec([server_id], spawn_root, spawn_root) if installed else None
    return ServerDef(server_id, (".py",), resolve_root=lambda _fp, ws: root or ws, build_spawn=spawn or default_spawn)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(servers, "SERVERS", [_server("fast"), _server("slow")])
    monkeypatch.setattr(manager, "resolve_workspace_for_file", lambda _p: (str(tmp_path), True))
    monkeypatch.setattr(LSPService, "_trusted", lambda _self, _root: True)
    return tmp_path


def _service(**kw) -> LSPService:
    return LSPService(**{"enabled": False, "wait_mode": "document", "wait_timeout": 0.1,
                         "install_strategy": "manual", "idle_timeout": 0, **kw})


def test_disabled_or_broken_preferred_server_falls_through_to_the_next(repo):
    path = str(repo / "app.py")
    svc = _service()
    assert svc._server_for(path).server_id == "fast"
    assert _service(disabled_servers=["fast"])._server_for(path).server_id == "slow"
    assert _service(binary_overrides={"slow": ["/opt/slow"]})._server_for(path).server_id == "slow"

    # An operation that used "fast" fails twice (two files of one root in flight): only "fast" is
    # marked broken, never the fallback the second failure would otherwise resolve to.
    fast = svc._server_for(path)
    svc._detach_broken(path, RuntimeError("crash"), fast)
    svc._detach_broken(str(repo / "other.py"), RuntimeError("crash"), fast)
    assert svc._server_for(path).server_id == "slow"
    assert set(svc._broken) == {("fast", str(repo))}


def test_a_server_that_cannot_start_hands_the_same_request_to_the_next(repo, monkeypatch):
    monkeypatch.setattr(servers, "SERVERS", [_server("fast"), _server("slow", installed=True), _server("absent")])
    started = object()

    async def spawn(_self, srv, _root, _trusted):
        return None if srv.server_id == "fast" else started  # "fast" is not installed

    monkeypatch.setattr(LSPService, "_spawn_client", spawn)
    svc = _service()
    path = str(repo / "app.py")
    client, srv = asyncio.run(svc._client_for(path, svc._server_for(path)))
    assert (client, srv.server_id) == (started, "slow")
    # ... but never into a root the user excluded, whose server command is not even looked up.
    looked_up = []
    monkeypatch.setattr(servers, "SERVERS", [_server("fast"), _server("slow", spawn=lambda root, _ctx: looked_up.append(root))])
    excluded = _service(exclude_roots=[str(repo)])
    eventlog.reset_announce_caches()
    with _lsp_events() as events:
        assert asyncio.run(excluded._client_for(path, excluded._server_for(path)))[0] is None
    assert looked_up == []
    assert [e for e in events if "lsp[slow]" in e and "lsp.exclude_roots" in e] != []

    # A later candidate with no binary is not spawned, so it is not marked broken.
    monkeypatch.setattr(servers, "SERVERS", [_server("fast"), _server("slow", installed=True), _server("absent")])
    monkeypatch.setattr(LSPService, "_spawn_client", lambda *_a: asyncio.sleep(0))
    none_left = _service()
    assert asyncio.run(none_left._client_for(path, none_left._server_for(path)))[0] is None
    assert {sid for sid, _root in none_left._broken} == {"fast", "slow"}

    # The fallback never diffs against the other checker's verdict on the same text.
    checks = EditChecks()
    checks.remember(path, "fast", "x = 1\n", [{"message": "old"}])
    assert checks.recall(path, "slow", "x = 1\n") is None
    assert checks.recall(path, "fast", "x = 1\n") == [{"message": "old"}]


def test_broken_preferred_server_at_an_excluded_root_does_not_hide_the_next(repo, monkeypatch):
    nested = str(repo / "pkg")
    monkeypatch.setattr(servers, "SERVERS", [_server("fast", installed=True, root=nested),
                                             _server("slow", installed=True)])
    svc = _service(enabled=True, exclude_roots=[nested])
    path = str(repo / "pkg" / "app.py")
    try:
        assert svc.resolve_server(path).reason == "excluded"
        svc._mark_broken(("fast", nested))
        resolved = svc.resolve_server(path)
        assert resolved.runnable and resolved.server.server_id == "slow"
    finally:
        svc.shutdown()


def test_a_command_probe_that_raises_hands_the_file_to_the_next_server(repo, monkeypatch):
    def boom(_root, _ctx):
        raise OSError("disk went away")

    monkeypatch.setattr(servers, "SERVERS", [_server("fast", spawn=boom), _server("slow", installed=True)])
    svc = _service(enabled=True)
    eventlog.reset_announce_caches()
    try:
        resolved = svc.resolve_server(str(repo / "app.py"))
        assert resolved.runnable and resolved.server.server_id == "slow"
        assert not svc._broken
        monkeypatch.setattr(servers, "SERVERS", [_server("fast", spawn=boom)])
        with _lsp_events(logging.WARNING) as warnings:
            eventlog.reset_announce_caches()
            assert svc.resolve_server(str(repo / "app.py")).reason == "probe failed"
            assert svc.resolve_server(str(repo / "app.py")).reason == "probe failed"
        assert len(warnings) == 1 and "OSError: disk went away" in warnings[0] and "not found" not in warnings[0]
    finally:
        svc.shutdown()
