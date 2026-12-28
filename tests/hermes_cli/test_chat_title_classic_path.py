"""--title on the CLASSIC chat path (-q/-Q): the title rides session.create (C36 work item 3).

The gateway_chat transport path forwards --title itself (test_chat_title_flag.py); the classic
CLI path (HermesCLI + gateway-backed agent) creates its session through
GatewaySessionStore.open_session -> create -> session.create, which never received the title
before this fix. These tests pin the plumbing at the real sites.
"""
import asyncio
import inspect
import types
from contextlib import asynccontextmanager

import pytest

from hermes_cli.gateway_client import GatewayClientError
from hermes_cli.gateway_connection import GatewayConnection
from hermes_cli.gateway_session_store import GatewaySessionStore

INFO = {"model": "fake-model", "cwd": "/w", "context_length": 128000, "enabled_toolsets": ["file"],
        "tools": {"file": ["read_file"]}, "skills": {}, "mcp_servers": [],
        "tool_availability": {"available_toolsets": ["file"], "unavailable_toolsets": [],
                              "lazy_tools": [], "disabled_tools": []}}


def snapshot(sid):
    return {"session_id": sid, "stored_session_id": sid, "messages": [], "revision": 1,
            "execution_generation": 0, "subscription_id": "sub-" + sid, "info": dict(INFO)}


class FakeClient:
    def __init__(self):
        self.events = asyncio.Queue()
        self.calls = []

    async def rpc(self, method, *, _timeout=None, **params):
        self.calls.append((method, params))
        if method == "session.create":
            return snapshot("local-new")
        return {"status": "ok", "detached": True}


@pytest.fixture
def store():
    client = FakeClient()

    @asynccontextmanager
    async def connect():
        yield client
    conn = GatewayConnection(connect=connect)
    conn.start(5)
    yield GatewaySessionStore(conn), client
    conn.close()


def cli(session_id="20261012_000000_abcdef", resumed=False):
    return types.SimpleNamespace(session_id=session_id, _resumed=resumed)


def _create_call(client):
    return next(call for call in client.calls if call[0] == "session.create")


def test_open_session_forwards_title_into_session_create(store, monkeypatch):
    monkeypatch.delenv("HERMES_SESSION_SOURCE", raising=False)
    db, client = store
    sid = db.open_session(cli(), {"model": "m1"}, title="mission demo — executor cycle 3")
    assert sid == "local-new"
    _method, params = _create_call(client)
    assert params["title"] == "mission demo — executor cycle 3"
    assert params["model"] == "m1"


def test_open_session_without_title_sends_no_title_key(store, monkeypatch):
    monkeypatch.delenv("HERMES_SESSION_SOURCE", raising=False)
    db, client = store
    db.open_session(cli(), {})
    _method, params = _create_call(client)
    assert "title" not in params, "a session created without --title stays untitled"


def test_open_session_resume_ignores_the_creation_title(store, monkeypatch):
    monkeypatch.delenv("HERMES_SESSION_SOURCE", raising=False)
    db, client = store

    class Known(FakeClient):
        async def rpc(self, method, *, _timeout=None, **params):
            self.calls.append((method, params))
            if method == "session.resume":
                return snapshot(params["session_id"])
            return {"status": "ok", "detached": True}

    client2 = Known()
    db.connection = GatewayConnection(connect=None)
    # A resumed CLI never creates: the title stays creation-only.
    calls = []

    class Store(GatewaySessionStore):
        def __init__(self, connection):
            super().__init__(connection)

        def create(self, launch=None, title=None, *, record_cwd=True):  # noqa: D401
            calls.append(("create", title))
            return "local-new"

    res = Store(db.connection)
    res.attach = lambda sid, **kw: snapshot(sid)
    out = res.open_session(types.SimpleNamespace(session_id="local-old", _resumed=True), {},
                           title="mission demo — executor cycle 3")
    assert out == "local-old"
    assert calls == [], "a resumed session never calls create() with the title"


def test_ensure_gateway_session_passes_the_startup_title(monkeypatch):
    from hermes_cli import cli_init_mixin, gateway_tools
    from hermes_cli import gateway_owner_restart as gor

    seen = {}

    class Store(GatewaySessionStore):
        def __init__(self):
            self.connection = object()

        def open_session(self, cli, launch, *, title=None):
            seen["title"] = title
            return None

    class Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(cli_init_mixin, "_gateway_launch", lambda cli: {})
    monkeypatch.setattr(cli_init_mixin, "_record_shell_hook_consent", lambda: None)
    monkeypatch.setattr(cli_init_mixin, "_adopt_gateway_toolsets", lambda cli, store: None)
    monkeypatch.setattr(gateway_tools, "bind_session", lambda cli, conn: None)
    monkeypatch.setattr(cli_init_mixin, "lease_handed_over", lambda cli, held: Ctx())
    monkeypatch.setattr(gor, "through_owner_restart", lambda cli, store, fn: fn())

    obj = types.SimpleNamespace(_session_db=Store(), _gateway_session_open=False, _resumed=False,
                                _startup_title="mission demo — executor cycle 3", session_id="local-x")
    cli_init_mixin.CLIInitMixin._ensure_gateway_session(obj)
    assert seen["title"] == "mission demo — executor cycle 3"


def test_hermescli_init_stores_the_startup_title(monkeypatch):
    import cli as cli_mod

    monkeypatch.setattr(cli_mod.HermesCLI, "_init_display_options", lambda self, *a: None)
    monkeypatch.setattr(cli_mod.HermesCLI, "_init_model_routing", lambda self, *a: None)
    monkeypatch.setattr(cli_mod.HermesCLI, "_init_runtime_state", lambda self, *a: None)

    obj = cli_mod.HermesCLI.__new__(cli_mod.HermesCLI)
    cli_mod.HermesCLI.__init__(obj, title="mission demo — executor cycle 3")
    assert obj._startup_title == "mission demo — executor cycle 3"

    obj2 = cli_mod.HermesCLI.__new__(cli_mod.HermesCLI)
    cli_mod.HermesCLI.__init__(obj2)
    assert obj2._startup_title is None


def test_cli_main_accepts_the_title_kwarg():
    import cli as cli_mod

    assert "title" in inspect.signature(cli_mod.main).parameters
    assert "title" in inspect.signature(cli_mod.HermesCLI.__init__).parameters


def test_build_cli_from_args_forwards_title(monkeypatch):
    """C37 defect guard: _build_cli_from_args must accept and forward the creation title."""
    import cli as cli_mod
    import agent.skill_commands as skill_commands

    captured = {}

    class FakeCLI:
        ignore_rules = False
        _session_db = None

        def __init__(self, **kw):
            captured.update(kw)

    monkeypatch.setattr(cli_mod, "HermesCLI", FakeCLI)
    monkeypatch.setattr(cli_mod, "_parse_skills_argument", lambda s: None)
    monkeypatch.setattr(skill_commands, "resolve_auto_load_skills", lambda cfg: [])
    cli_mod._build_cli_from_args(None, None, None, None, None, None, None, None, None, False, None, False,
                                 False, False, None, title="mission demo — executor cycle 3")
    assert captured["title"] == "mission demo — executor cycle 3"

    captured.clear()
    cli_mod._build_cli_from_args(None, None, None, None, None, None, None, None, None, False, None, False,
                                 False, False, None)
    assert captured["title"] is None


def test_startup_title_survives_runtime_state_init(monkeypatch):
    """_init_runtime_state initializes _startup_title=None; the constructor must set it after."""
    import cli as cli_mod

    monkeypatch.setattr(cli_mod.HermesCLI, "_init_display_options", lambda self, *a: None)
    monkeypatch.setattr(cli_mod.HermesCLI, "_init_model_routing", lambda self, *a: None)

    def runtime_state(self, resume):
        self._startup_title = None  # what _init_runtime_state does

    monkeypatch.setattr(cli_mod.HermesCLI, "_init_runtime_state", runtime_state)
    obj = cli_mod.HermesCLI.__new__(cli_mod.HermesCLI)
    cli_mod.HermesCLI.__init__(obj, title="mission demo — executor cycle 3")
    assert obj._startup_title == "mission demo — executor cycle 3"
