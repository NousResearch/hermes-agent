"""Several language servers may claim one extension: the first healthy, enabled one serves the file."""
from __future__ import annotations

import asyncio

import pytest

from agent.lsp import manager, servers
from agent.lsp.edit_check import EditChecks
from agent.lsp.manager import LSPService
from agent.lsp.servers import ServerDef


def _server(server_id: str) -> ServerDef:
    return ServerDef(server_id, (".py",), resolve_root=lambda _fp, ws: ws, build_spawn=lambda _root, _ctx: None)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(servers, "SERVERS", [_server("fast"), _server("slow")])
    monkeypatch.setattr(manager, "resolve_workspace_for_file", lambda _p: (str(tmp_path), True))
    monkeypatch.setattr(LSPService, "_trusted", lambda _self, _root: True)
    return tmp_path


def _service(**kw) -> LSPService:
    return LSPService(enabled=False, wait_mode="document", wait_timeout=0.1, install_strategy="manual",
                      idle_timeout=0, **kw)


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
    started = object()

    async def spawn(_self, srv, _root, _trusted):
        return None if srv.server_id == "fast" else started  # "fast" is not installed

    monkeypatch.setattr(LSPService, "_spawn_client", spawn)
    svc = _service()
    path = str(repo / "app.py")
    client, srv = asyncio.run(svc._client_for(path, svc._server_for(path)))
    assert (client, srv.server_id) == (started, "slow")
    # ... but never into a root the user excluded.
    excluded = _service(exclude_roots=[str(repo)])
    assert asyncio.run(excluded._client_for(path, excluded._server_for(path)))[0] is None

    # The fallback never diffs against the other checker's verdict on the same text.
    checks = EditChecks()
    checks.remember(path, "fast", "x = 1\n", [{"message": "old"}])
    assert checks.recall(path, "slow", "x = 1\n") is None
    assert checks.recall(path, "fast", "x = 1\n") == [{"message": "old"}]


class _HangingClient:
    """A started client whose open never answers: the request runs into the caller's outer timeout."""

    is_running = True
    workspace_folders: tuple = ()

    async def open_file(self, *_a, **_kw):
        await asyncio.sleep(30)

    async def shutdown(self):
        return None


@pytest.mark.parametrize("call", ["get_diagnostics_sync", "snapshot_baseline"])
def test_a_failure_after_fallback_marks_the_server_that_served_not_the_first_candidate(repo, monkeypatch, call):
    async def spawn(_self, srv, _root, _trusted):
        return None if srv.server_id == "fast" else _HangingClient()  # "fast" cannot spawn; "slow" serves

    monkeypatch.setattr(LSPService, "_spawn_client", spawn)
    monkeypatch.setattr(manager, "DIAGNOSTICS_DOCUMENT_WAIT", 0.0)
    svc = LSPService(enabled=True, wait_mode="document", wait_timeout=0.1, install_strategy="manual",
                     idle_timeout=0)
    path = str(repo / "app.py")
    try:
        assert svc._server_for(path).server_id == "fast"
        if call == "get_diagnostics_sync":
            assert svc.get_diagnostics_sync(path, timeout=0.5) == []
        else:
            svc.snapshot_baseline(path)
        # "slow" timed out, so "slow" is charged — not "fast", the candidate the request started from.
        assert ("slow", str(repo)) in svc._broken
        assert svc._clients == {}
    finally:
        svc.shutdown()
