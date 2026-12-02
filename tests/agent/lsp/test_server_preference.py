"""Several language servers may claim one extension: the first healthy, enabled one serves the file."""
from __future__ import annotations

import pytest

from agent.lsp import manager, servers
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
