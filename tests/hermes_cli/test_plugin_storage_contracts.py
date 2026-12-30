"""Typed session reads from a memory provider and a dashboard in both isolation modes."""

import json
import os
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agent.memory_manager import MemoryManager
from hermes_cli import plugins, web_server_dashboard
from persistence.conversation.messages import NewMessage
from persistence.core.identity import SessionId
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from plugins.memory import load_memory_provider
from tests.hermes_cli.plugin_host_support import _home_with_plugins


_MEMORY = """
import os
from agent.memory_provider import MemoryProvider, MemoryStore

class Reader(MemoryProvider):
    name = "memoryfixture"
    def is_available(self) -> bool:
        return True
    def get_tool_schemas(self) -> list[dict[str, object]]:
        return []
    def bind_store(self, store: MemoryStore) -> None:
        self.store = store
    def initialize(self, session_id: str, **kwargs: object) -> None:
        assert self.prefetch("").endswith(":first")
    def prefetch(self, query: str, *, session_id: str = "") -> str:
        return str(os.getpid()) + ":" + ",".join(row.text for row in self.store.recent(2))

def register(ctx):
    ctx.register_memory_provider(Reader())
"""

_DASHBOARD = """
import os
from fastapi import APIRouter
from hermes_cli.plugin_events import DashboardServices

class Panel:
    def build_router(self, services: DashboardServices) -> APIRouter:
        routes = APIRouter()
        @routes.get("/recent")
        def recent():
            return [os.getpid(), services.plugin_id, services.recent_sessions(1)]
        return routes

dashboard_backend = Panel()
"""


def _history(home: Path, prefix: str = "") -> None:
    with open_persistence(profile_scope(home=home)) as store:
        for sid in ("first", "second"):
            store.sessions.create(NewSession(session_id=SessionId(sid), source="cli"))
            for role, text in (("user", "older"), ("user", prefix + sid), ("tool", "not conversation text")):
                store.messages.append(sid, NewMessage(role=role, content=text))
        store.sessions.create(NewSession(session_id=SessionId("internal-worker"), source="tool"))
        store.messages.append("internal-worker", NewMessage(role="user", content="hidden"))


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_memory_follows_the_bound_session_and_expires(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    home = _home_with_plugins(tmp_path, monkeypatch, {"memoryfixture": _MEMORY}, isolation=mode)
    _history(home)
    provider = load_memory_provider("memoryfixture")
    assert provider is not None
    manager = MemoryManager()
    manager.add_provider(provider)
    try:
        manager.initialize_all("first", hermes_home=str(home))
        pid, text = provider.prefetch("").split(":")
        assert (int(pid) != os.getpid()) == (mode == "host")
        assert text == "first"
        with monkeypatch.context() as scoped:
            sibling = tmp_path / "sibling"
            sibling.mkdir()
            _history(sibling, prefix="other-")
            scoped.setenv("HERMES_HOME", str(sibling))
            assert provider.prefetch("") == f"{pid}:"
            if mode == "in_process":
                from agent.secret_scope import reset_secret_scope, set_secret_scope

                token = set_secret_scope({}, profile_home=str(home))
                try:
                    assert provider.prefetch("") == f"{pid}:first"
                finally:
                    reset_secret_scope(token)
        manager.on_session_switch("second")
        assert provider.prefetch("") == f"{pid}:second"
        manager.shutdown_all()
        assert provider.prefetch("") == f"{pid}:"
    finally:
        if mode == "host":
            plugins.get_plugin_manager()._plugin_host().shutdown()


@pytest.mark.parametrize("mode", ["in_process", "host"])
def test_dashboard_receives_bounded_session_summaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    name = "panelfixture"
    home = _home_with_plugins(tmp_path, monkeypatch, {name: ""}, isolation=mode)
    _history(home)
    directory = home / "plugins" / name / "dashboard"
    directory.mkdir()
    (directory / "plugin_api.py").write_text(_DASHBOARD, encoding="utf-8")
    if mode == "host":
        host = plugins.get_plugin_manager()._plugin_host()
        try:
            reply = host.asgi_request(name, str(directory), "plugin_api.py", "GET", "/recent", "", [], b"")
            assert reply["status"] == 200
            pid, plugin_id, items = json.loads(reply["body"])
        finally:
            host.shutdown()
    else:
        app = FastAPI()
        plugin = {"name": name, "source": "user", "_dir": str(directory), "_api_file": "plugin_api.py"}
        try:
            assert web_server_dashboard._mount_one_plugin_api(app, plugin, {name}, set())
            with TestClient(app) as client:
                response = client.get(f"/api/plugins/{name}/recent")
                assert response.status_code == 200
                pid, plugin_id, items = response.json()
        finally:
            sys.modules.pop(f"hermes_dashboard_plugin_{name}", None)
    assert (int(pid) != os.getpid()) == (mode == "host")
    assert plugin_id == name and len(items) == 1
    assert items[0] == {"session_id": "second", "source": "cli", "title": None, "message_count": 3}
