"""Profile-scoped session list and delete RPC tests (split from test_tui_gateway_server.py)."""
from persistence.conversation.messages import ConversationMessage
from unittest.mock import Mock
from pathlib import Path
from persistence.conversation.messages import ResumeConversations
import contextlib
from unittest.mock import patch
from tui_gateway import server
import threading
import types
from tests.tui_gateway import test_tui_gateway_server as _base

_neuter_agent_prewarm_timer = _base._neuter_agent_prewarm_timer
_reap_leaked_notification_pollers = _base._reap_leaked_notification_pollers
_HandleRepositories = _base._HandleRepositories
_copied = _base._copied
_fakes_are_handles = _base._fakes_are_handles
_listing = _base._listing
_replay = _base._replay
_session = _base._session
_stored = _base._stored
_stores_open_as = _base._stores_open_as


def test_session_list_honors_params_profile_opens_profile_db(monkeypatch, tmp_path):
    """Issue #62503: session.list must read the profile's state.db, not launch."""
    profile_home = tmp_path / "profiles" / "mlperf"
    profile_home.mkdir(parents=True)
    (profile_home / "state.db").write_bytes(b"")
    seen: dict = {}

    class LaunchDB(_HandleRepositories):
        scope = types.SimpleNamespace(profile_dir=tmp_path)

        def list_sessions(self, _query, _window, *, compact_rows=False):
            seen["launch"] = True
            return _listing([{"id": "launch-1", "source": "tui", "title": "L"}])

    class ProfileDB(_HandleRepositories):
        def __init__(self, db_path=None):
            seen["db_path"] = db_path
            self.scope = types.SimpleNamespace(profile_dir=Path(db_path).parent)

        def list_sessions(self, _query, _window, *, compact_rows=False):
            seen["profile"] = True
            return _listing([
                {
                    "id": "ml-1",
                    "source": "tui",
                    "title": "M",
                    "preview": "",
                    "started_at": 1,
                    "message_count": 1,
                }
            ])

        def close(self):
            seen["closed"] = True

    monkeypatch.setattr(server, "_profile_home", lambda p: profile_home if p == "mlperf" else None)
    monkeypatch.setattr(server, "_get_db", lambda: LaunchDB())
    monkeypatch.setattr(
        "hermes_cli.web_server_sessions._open_session_db_at_path",
        lambda db_path, *, read_only: ProfileDB(db_path=db_path),
    )
    _fakes_are_handles(monkeypatch, LaunchDB, ProfileDB)

    resp = server.handle_request(
        {
            "id": "1",
            "method": "session.list",
            "params": {"profile": "mlperf", "limit": 5},
        }
    )
    assert "result" in resp, resp
    assert resp["result"]["sessions"][0]["id"] == "ml-1"
    assert seen.get("profile") is True
    assert seen.get("launch") is None
    assert str(seen.get("db_path")).endswith("state.db")
    assert seen.get("closed") is True


def test_session_most_recent_honors_params_profile(monkeypatch, tmp_path):
    """Issue #62503: session.most_recent must not return the launch profile tip."""
    profile_home = tmp_path / "profiles" / "mlperf"
    profile_home.mkdir(parents=True)

    class LaunchDB(_HandleRepositories):
        def list_sessions(self, _query, _window, *, compact_rows=False):
            return _listing([{"id": "launch-tip", "source": "tui", "title": "L", "started_at": 9}])

    class ProfileDB2(_HandleRepositories):
        def __init__(self, db_path=None):
            self.db_path = db_path

        def list_sessions(self, _query, _window, *, compact_rows=False):
            return _listing([
                {"id": "tool-noise", "source": "tool", "title": "t", "started_at": 9},
                {"id": "ml-tip", "source": "desktop", "title": "M", "started_at": 3},
            ])

        def close(self):
            pass

    monkeypatch.setattr(server, "_profile_home", lambda p: profile_home if p == "mlperf" else None)
    monkeypatch.setattr(server, "_get_db", lambda: LaunchDB())
    monkeypatch.setattr(
        "hermes_cli.web_server_sessions._open_session_db_at_path",
        lambda db_path, *, read_only: ProfileDB2(db_path=db_path),
    )
    _fakes_are_handles(monkeypatch, LaunchDB, ProfileDB2)

    resp = server.handle_request(
        {
            "id": "1",
            "method": "session.most_recent",
            "params": {"profile": "mlperf"},
        }
    )
    assert resp["result"]["session_id"] == "ml-tip"


def test_handoff_request_uses_session_profile_home(monkeypatch, tmp_path):
    """Handoff validation must read the owning session's gateway config."""
    import contextlib

    from gateway.config import GatewayConfig, HomeChannel, Platform, PlatformConfig
    from hermes_cli.config import get_hermes_home
    from tui_gateway import methods_session

    methods_session.register(server)
    profile_home = tmp_path / "profiles" / "coder"
    profile_home.mkdir(parents=True)
    seen_homes = []

    def load_config():
        home = get_hermes_home()
        seen_homes.append(home)
        config = GatewayConfig()
        if home == profile_home:
            config.platforms[Platform.DISCORD] = PlatformConfig(
                enabled=True,
                home_channel=HomeChannel(
                    platform=Platform.DISCORD,
                    chat_id="discord-home",
                    name="Hermes / #chat-coding",
                ),
            )
        return config

    class ProfileDB(_HandleRepositories):
        def get(self, _key):
            return _stored({"id": _key})

        def request_handoff(self, *, session_id, platform):
            return platform == "discord"

    @contextlib.contextmanager
    def profile_db(_session):
        yield ProfileDB()

    monkeypatch.setattr("gateway.config.load_gateway_config", load_config)
    monkeypatch.setattr(server, "_ensure_session_db_row", lambda _session: None)
    monkeypatch.setattr(server, "_session_db", profile_db)
    _fakes_are_handles(monkeypatch, ProfileDB)
    server._sessions["handoff-profile"] = {
        "running": False,
        "session_key": "desktop-coder-session",
        "profile_home": str(profile_home),
    }
    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "handoff.request",
                "params": {
                    "session_id": "handoff-profile",
                    "platform": "discord",
                },
            }
        )
    finally:
        server._sessions.pop("handoff-profile", None)

    assert "result" in resp, resp
    assert resp["result"]["queued"] is True
    assert seen_homes == [profile_home]
    assert get_hermes_home() != profile_home


def test_session_create_reports_requested_profile_name(monkeypatch, tmp_path):
    """Issue #62503: session.create info.profile_name must not always be launch."""
    profile_home = tmp_path / "profiles" / "mlperf"
    profile_home.mkdir(parents=True)

    def _clear():
        for session in list(server._sessions.values()):
            server._teardown_session(session)
        server._sessions.clear()

    monkeypatch.setattr(server, "_start_agent_build", lambda *a, **k: None)
    monkeypatch.setattr(server, "_schedule_agent_build", lambda *a, **k: None)
    monkeypatch.setattr(server, "_schedule_session_cap_enforcement", lambda *a, **k: None)
    monkeypatch.setattr(server, "_completion_cwd", lambda params=None: str(tmp_path))
    monkeypatch.setattr(server, "_profile_home", lambda p: profile_home if p == "mlperf" else None)
    monkeypatch.setattr(server, "_current_profile_name", lambda: "default")
    monkeypatch.setattr(server, "_claim_active_session_slot", lambda *a, **k: (None, None))
    _clear()
    try:
        resp = server._methods["session.create"]("r1", {"profile": "mlperf", "cols": 80})
        assert "result" in resp, resp
        assert resp["result"]["info"]["profile_name"] == "mlperf"
        sid = resp["result"]["session_id"]
        assert server._sessions[sid]["profile_home"] == str(profile_home)
    finally:
        _clear()


def test_session_title_uses_session_profile_db_not_launch(monkeypatch, tmp_path):
    """session.title on a non-launch profile session must not touch launch DB."""
    profile_home = tmp_path / "profiles" / "mlperf"
    profile_home.mkdir(parents=True)
    seen: dict = {}

    class LaunchDB(_HandleRepositories):
        def get_title(self, _key):
            seen["launch_read"] = True
            return "from-launch"

        def set_title(self, _key, _title):
            seen["launch_write"] = True
            return True

        def get(self, _key):
            return _stored({"id": _key, "title": "from-launch"})

    class ProfileDB(_HandleRepositories):
        def __init__(self, db_path=None):
            self.db_path = db_path
            seen["db_path"] = db_path

        def get_title(self, _key):
            return seen.get("title")

        def get(self, _key):
            if "title" in seen:
                return _stored({"id": _key, "title": seen["title"]})
            return None

        def set_title(self, _key, title):
            seen["title"] = title
            seen["profile_write"] = True
            return True

        def close(self):
            seen["closed"] = True

    server._sessions["sid"] = {
        "session_key": "ml-sess",
        "history": [],
        "history_lock": __import__("threading").Lock(),
        "running": False,
        "pending_title": None,
        "profile_home": str(profile_home),
        "agent": None,
        "created_at": 1.0,
        "last_active": 1.0,
    }
    monkeypatch.setattr(server, "_get_db", lambda: LaunchDB())
    _stores_open_as(monkeypatch, ProfileDB)
    _fakes_are_handles(monkeypatch, LaunchDB, ProfileDB)
    try:
        set_resp = server.handle_request(
            {
                "id": "1",
                "method": "session.title",
                "params": {"session_id": "sid", "title": "profile-title"},
            }
        )
        assert "result" in set_resp, set_resp
        assert set_resp["result"]["title"] == "profile-title"
        assert seen.get("profile_write") is True
        assert seen.get("launch_write") is None
        assert str(seen.get("db_path")).endswith("state.db")

        get_resp = server.handle_request(
            {"id": "2", "method": "session.title", "params": {"session_id": "sid"}}
        )
        assert get_resp["result"]["title"] == "profile-title"
        assert seen.get("launch_read") is None
    finally:
        server._sessions.pop("sid", None)


def test_session_history_uses_session_profile_db(monkeypatch, tmp_path):
    """session.history must read durable messages from the profile state.db."""
    profile_home = tmp_path / "profiles" / "mlperf"
    profile_home.mkdir(parents=True)
    seen: dict = {}

    class LaunchDB(_HandleRepositories):
        def read_conversation(self, _key, _request):
            seen["launch"] = True
            return _replay([{"role": "user", "content": "launch"}])

    class ProfileDB(_HandleRepositories):
        def __init__(self, db_path=None):
            seen["db_path"] = db_path

        def read_conversation(self, _key, _request):
            seen["profile"] = True
            return _replay([{"role": "user", "content": "from-profile"}])

        def close(self):
            seen["closed"] = True

    server._sessions["sid"] = {
        "session_key": "ml-sess",
        "history": [{"role": "user", "content": "mem"}],
        "history_lock": __import__("threading").Lock(),
        "running": False,
        "profile_home": str(profile_home),
        "agent": None,
        "created_at": 1.0,
        "last_active": 1.0,
    }
    monkeypatch.setattr(server, "_get_db", lambda: LaunchDB())
    _stores_open_as(monkeypatch, ProfileDB)
    _fakes_are_handles(monkeypatch, LaunchDB, ProfileDB)
    try:
        resp = server.handle_request(
            {"id": "1", "method": "session.history", "params": {"session_id": "sid"}}
        )
        assert "result" in resp, resp
        assert seen.get("profile") is True
        assert seen.get("launch") is None
        # Count comes from profile-backed conversation (1 msg), not bare mem list alone.
        assert resp["result"]["count"] == 1
    finally:
        server._sessions.pop("sid", None)


def test_session_history_ships_durable_row_ids(monkeypatch):
    """session.history must request row-id stamps — clients resolve truncation
    targets by content against this projection (#87059 client half)."""
    seen: dict = {}

    class _Db(_HandleRepositories):
        def read_conversation(self, _key, request):
            seen["include_row_ids"] = request.include_row_ids

            return _replay([
                {"role": "user", "content": "hello", "_row_id": 41},
                {"role": "assistant", "content": "hi"},
            ])

    server._sessions["rowid-hist-sid"] = {
        "session_key": "rowid-sess",
        "history": [],
        "history_lock": __import__("threading").Lock(),
        "running": False,
        "agent": None,
        "created_at": 1.0,
        "last_active": 1.0,
    }
    monkeypatch.setattr(server, "_get_db", lambda: _Db())
    _fakes_are_handles(monkeypatch, _Db)
    try:
        resp = server.handle_request(
            {"id": "1", "method": "session.history", "params": {"session_id": "rowid-hist-sid"}}
        )
        assert "result" in resp, resp
        assert seen.get("include_row_ids") is True
        user_rows = [m for m in resp["result"]["messages"] if m.get("role") == "user"]
        assert user_rows and user_rows[0].get("row_id") == 41
    finally:
        server._sessions.pop("rowid-hist-sid", None)


def test_session_status_uses_session_profile_db(monkeypatch, tmp_path):
    """session.status must load meta from the session profile state.db."""
    profile_home = tmp_path / "profiles" / "mlperf"
    profile_home.mkdir(parents=True)
    seen: dict = {}

    class LaunchDB(_HandleRepositories):
        def get(self, _key):
            seen["launch"] = True
            return _stored({"id": _key, "title": "launch-title", "started_at": 1})

    class ProfileDB(_HandleRepositories):
        def __init__(self, db_path=None):
            seen["db_path"] = db_path

        def get(self, _key):
            seen["profile"] = True
            return _stored({"id": _key, "title": "profile-title", "started_at": 42})

        def close(self):
            seen["closed"] = True

    server._sessions["sid"] = {
        "session_key": "ml-sess",
        "history": [],
        "history_lock": __import__("threading").Lock(),
        "running": False,
        "profile_home": str(profile_home),
        "agent": None,
        "created_at": 1.0,
        "last_active": 1.0,
    }
    monkeypatch.setattr(server, "_get_db", lambda: LaunchDB())
    _stores_open_as(monkeypatch, ProfileDB)
    _fakes_are_handles(monkeypatch, LaunchDB, ProfileDB)
    try:
        resp = server.handle_request(
            {"id": "1", "method": "session.status", "params": {"session_id": "sid"}}
        )
        assert "result" in resp, resp
        assert "profile-title" in resp["result"]["output"]
        assert seen.get("profile") is True
        assert seen.get("launch") is None
    finally:
        server._sessions.pop("sid", None)


def test_teardown_ends_session_in_profile_db(monkeypatch, tmp_path):
    """_teardown_session must end_session on the profile store, not launch."""
    profile_home = tmp_path / "profiles" / "mlperf"
    profile_home.mkdir(parents=True)
    seen: dict = {}

    import dataclasses

    from persistence.conversation.sessions import SessionRecord

    record = SessionRecord(**{f.name: None for f in dataclasses.fields(SessionRecord)} | {"source": "tui"})

    class LaunchDB:
        pass

    class ProfileDB:
        def __init__(self, db_path=None):
            seen["db_path"] = db_path

        def close(self):
            seen["closed"] = True

    def handle_for(db):
        profile = isinstance(db, ProfileDB)

        def get(_key):
            seen["profile" if profile else "launch"] = True
            return record

        def end(key, *, session_key, end_reason):
            seen["ended" if profile else "launch_end"] = (key, end_reason)
            return True

        return contextlib.nullcontext(types.SimpleNamespace(
            sessions=types.SimpleNamespace(get=get), runtime=types.SimpleNamespace(end_unless_ledger_busy=end)))

    monkeypatch.setattr(server, "_get_db", lambda: LaunchDB())
    _stores_open_as(monkeypatch, ProfileDB)
    monkeypatch.setattr(server, "_persistence_for", handle_for)
    session = {
        "session_key": "ml-sess",
        "profile_home": str(profile_home),
        "agent": None,
        "history": [],
        "source": "tui",
    }
    server._teardown_session(session, end_reason="closed")
    assert seen.get("ended") == ("ml-sess", "closed")
    assert seen.get("launch_end") is None
    assert seen.get("launch") is None
    assert str(seen.get("db_path")).endswith("state.db")


def test_session_branch_writes_to_parent_profile_db(monkeypatch, tmp_path):
    """session.branch must copy history into the parent's profile state.db."""
    profile_home = tmp_path / "profiles" / "mlperf"
    profile_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    seen: dict = {"msgs": []}

    class LaunchDB(_HandleRepositories):
        def get_title(self, _key):
            seen["launch"] = True
            return "L"

        def create(self, _spec):
            seen["launch_create"] = True

        def append_batch(self, *a, **k):
            seen["launch_msg"] = True

        def set_title(self, *a, **k):
            return True

    class ProfileDB(_HandleRepositories):
        def __init__(self, db_path=None):
            seen["db_path"] = db_path
            seen.setdefault("inits", 0)
            seen["inits"] += 1

        def get_title(self, _key):
            return "parent"

        def next_title_in_lineage(self, current):
            return f"{current} (branch)"

        def create(self, spec):
            seen["created"] = spec.session_id
            seen["parent"] = spec.parent_session_id
            seen["profile_name"] = spec.profile_name

        def append_batch(self, session_id, messages, **kwargs):
            seen["msgs"].extend(_copied(session_id, messages))
            return types.SimpleNamespace(outcomes=())

        def set_title(self, key, title):
            seen["title"] = (key, title)
            return True

        def get(self, key):
            return _stored({"id": key, "cwd": str(tmp_path)})

        def update_cwd(self, *a, **k):
            return None

        def close(self):
            seen["closed"] = True

    class FakeAgent:
        def __init__(self):
            self.model = "test-model"
            self.session_id = None

    parent = {
        "session_key": "parent-key",
        "history": [{"role": "user", "content": "hi"}],
        "history_lock": __import__("threading").Lock(),
        "running": False,
        "cols": 80,
        "profile_home": str(profile_home),
        "source": "tui",
        "agent": FakeAgent(),
        "created_at": 1.0,
        "last_active": 1.0,
        "cwd": str(tmp_path),
    }
    server._sessions["parent"] = parent
    monkeypatch.setattr(server, "_get_db", lambda: LaunchDB())
    _stores_open_as(monkeypatch, ProfileDB)
    _fakes_are_handles(monkeypatch, LaunchDB, ProfileDB)
    monkeypatch.setattr(server, "_claim_active_session_slot", lambda *a, **k: (None, None))

    def _fake_make_agent(*a, **k):
        seen["agent_session_db"] = k.get("session_db")
        seen["agent_cwd"] = k.get("cwd_override")
        return FakeAgent()

    monkeypatch.setattr(server, "_make_agent", _fake_make_agent)
    monkeypatch.setattr(server, "_set_session_context", lambda *a, **k: {})
    monkeypatch.setattr(server, "_clear_session_context", lambda *a, **k: None)
    monkeypatch.setattr(server, "_resolve_model", lambda: "test-model")
    monkeypatch.setattr(server, "_session_cwd", lambda s: str(tmp_path))
    monkeypatch.setattr(server, "_register_session_cwd", lambda *a, **k: None)
    monkeypatch.setattr(server, "_attach_worker", lambda *a, **k: None)
    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "session.branch_whole",
                "params": {"session_id": "parent", "name": "forked"},
            }
        )
        assert "result" in resp, resp
        assert seen.get("created")
        assert seen.get("parent") == "parent-key"
        # The branch row is self-describing: stamped with the parent's owning
        # profile, not left NULL for aggregators to mis-tag as "default".
        assert seen.get("profile_name") == "mlperf"
        assert resp["result"].get("messages_omitted") is True
        assert "messages" not in resp["result"]
        assert seen.get("title") == (seen["created"], "forked")
        assert len(seen["msgs"]) == 1
        assert seen.get("launch") is None
        assert seen.get("launch_create") is None
        child_sid = resp["result"]["session_id"]
        assert server._sessions[child_sid]["profile_home"] == str(profile_home)
        # The branched AGENT must be bound to the parent profile's state.db —
        # not just the row. Otherwise its own flushes (and a later compression
        # rotation) land on the launch db, splitting the lineage again.
        assert isinstance(seen.get("agent_session_db"), ProfileDB)
        assert seen.get("agent_cwd") == str(tmp_path)
    finally:
        for k in list(server._sessions):
            server._sessions.pop(k, None)


def test_session_create_persists_seeded_branch_child(monkeypatch):
    """A desktop branch (session.create with parent_session_id + seeded
    messages) must persist its row + transcript immediately (#93959).

    The renderer re-fetches the fresh child via REST and defer_history
    hydration right after create; both read the DB. An unpersisted child
    404s/hydrates empty, the client fail-latch refuses to bind it, and the
    user gets an infinite spinner whose optimistic row vanishes on restart.
    """

    class _FakeAgent:
        def __init__(self):
            self.model = "test-model"

    seen: dict = {}

    class _FakeSessions:
        def get_title(self, key):
            seen["parent_title"] = key
            return "My Parent Session"

        def next_title_in_lineage(self, current):
            return f"{current} #2"

        def get(self, _key):
            return None

        def create(self, spec):
            seen["created"] = spec.session_id
            seen["parent"] = spec.parent_session_id
            seen["branched_from"] = (spec.model_config or {}).get("_branched_from")

        def set_auto_title(self, key, title, *, source):
            seen["title"] = title
            seen["title_source"] = source.value
            return True

    class _FakeMessages:
        def append_batch(self, session_id, messages, **kwargs):
            seen["messages"] = _copied(session_id, messages)
            return types.SimpleNamespace(outcomes=())

    class _FakeDB:
        """The launch store; its writes go through ``persistence``."""

    persistence = types.SimpleNamespace(sessions=_FakeSessions(), messages=_FakeMessages())
    monkeypatch.setattr(server, "_get_db", lambda: _FakeDB())
    monkeypatch.setattr(
        server, "_persistence_for", lambda db: contextlib.nullcontext(persistence if isinstance(db, _FakeDB) else None))
    monkeypatch.setattr(server, "_make_agent", lambda sid, key, session_db=None, **_kw: _FakeAgent())
    monkeypatch.setattr(server, "_SlashWorker", lambda *a, **k: None)
    monkeypatch.setattr(server, "_session_info", lambda _a, *a2: {"model": "x"})
    monkeypatch.setattr(server, "_probe_credentials", lambda _a: None)
    monkeypatch.setattr(server, "_wire_callbacks", lambda _sid: None)
    monkeypatch.setattr(server, "_emit", lambda *a, **kw: None)

    import approval.gate as _approval

    monkeypatch.setattr(_approval, "register_gateway_notify", lambda key, cb: None)
    monkeypatch.setattr(_approval, "load_permanent_allowlist", lambda: None)

    seeded = [
        {"role": "user", "content": "hello from parent"},
        {"role": "assistant", "content": "parent reply"},
    ]

    resp = server.handle_request(
        {
            "id": "1",
            "method": "session.create",
            "params": {
                "cols": 96,
                "source": "desktop",
                "parent_session_id": "20260823_084113_6de211",
                "messages": seeded,
            },
        }
    )

    assert "result" in resp, resp
    key = resp["result"]["stored_session_id"]

    # Row persisted up front with lineage linkage and a lineage title —
    # not deferred to the first prompt.
    assert seen.get("created") == key
    assert seen.get("parent") == "20260823_084113_6de211"
    assert seen.get("branched_from") == "20260823_084113_6de211"
    assert seen.get("title") == "My Parent Session #2"
    assert seen.get("title_source") == "derived"

    # Seeded transcript copied into the durable row so REST prefetch and
    # defer_history hydration both find it immediately.
    assert len(seen.get("messages") or []) == 2
    assert seen["messages"][0]["content"] == "hello from parent"

    # The live record no longer queues the title — the DB already holds it.
    runtime_sid = resp["result"]["session_id"]
    assert server._sessions[runtime_sid]["pending_title"] is None

    server._sessions.pop(runtime_sid, None)


def test_session_branch_stored_copies_parent_history_without_returning_transcript(monkeypatch):
    """Whole-session desktop branches read the parent in the gateway, not in the renderer."""

    class _Scope:
        def __init__(self, db):
            self.db = db

        def __enter__(self):
            return self.db

        def __exit__(self, *_args):
            return False

    class _FakeDB(_HandleRepositories):
        def read_resume_conversations(self, key):
            assert key == "parent"
            return ResumeConversations(model=(), display=_replay([
                {"role": "user", "content": "first question", "timestamp": 1},
                {"role": "assistant", "content": "first answer", "timestamp": 2},
            ]))

    class _FakeAgent:
        model = "test-model"

    seen: dict = {}
    db = _FakeDB()
    _fakes_are_handles(monkeypatch, _FakeDB)

    monkeypatch.setattr(server, "_profile_db", lambda _params: _Scope(db))
    monkeypatch.setattr(
        server,
        "_seed_branch_row",
        lambda _record, _key, _parent, history, *_args: seen.update(history=list(history)),
    )
    monkeypatch.setattr(server, "_make_agent", lambda *_args, **_kwargs: _FakeAgent())
    monkeypatch.setattr(server, "_session_info", lambda *_args: {"model": "test-model"})

    resp = server.handle_request(
        {
            "id": "1",
            "method": "session.branch_stored",
            "params": {
                "cols": 96,
                "parent_session_id": "parent",
                "source": "desktop",
            },
        }
    )

    assert "result" in resp, resp
    assert [message["content"] for message in seen["history"]] == ["first question", "first answer"]
    assert resp["result"]["message_count"] == 2
    assert resp["result"].get("messages_omitted") is True
    assert "messages" not in resp["result"]


def test_session_branch_stored_of_a_running_parent_copies_only_completed_turns(monkeypatch):
    """HADESK-1042: the whole-session branch of a parent whose turn is still writing stops at the last
    completed turn, so the child never seeds an in-flight prompt, a held answer or an interim answer."""

    class _Scope:
        def __init__(self, db):
            self.db = db

        def __enter__(self):
            return self.db

        def __exit__(self, *_args):
            return False

    class _FakeDB(_HandleRepositories):
        def read_resume_conversations(self, key):
            assert key == "parent"
            return ResumeConversations(model=(), display=_replay([
                {"role": "user", "content": "first question", "timestamp": 1},
                {"role": "assistant", "content": "first answer", "timestamp": 2},
                {"role": "user", "content": "in-flight question", "timestamp": 3},
                {"role": "assistant", "content": "held draft", "display_kind": "hidden", "timestamp": 4},
                {"role": "assistant", "content": "interim draft", "finish_reason": "verification_required",
                 "timestamp": 5},
            ]))

    class _FakeAgent:
        model = "test-model"

    seen: dict = {}
    db = _FakeDB()
    _fakes_are_handles(monkeypatch, _FakeDB)
    monkeypatch.setattr(server, "_profile_db", lambda _params: _Scope(db))
    monkeypatch.setattr(
        server,
        "_seed_branch_row",
        lambda _record, _key, _parent, history, *_args: seen.update(history=list(history)),
    )
    monkeypatch.setattr(server, "_make_agent", lambda *_args, **_kwargs: _FakeAgent())
    monkeypatch.setattr(server, "_session_info", lambda *_args: {"model": "test-model"})

    with server._sessions_lock:
        server._sessions["runtime-parent"] = _session(running=True, session_key="parent")
    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "session.branch_stored",
                "params": {"cols": 96, "parent_session_id": "parent", "source": "desktop"},
            }
        )
    finally:
        with server._sessions_lock:
            server._sessions.pop("runtime-parent", None)
            server._sessions.pop(resp.get("result", {}).get("session_id"), None)

    assert "result" in resp, resp
    assert [message["content"] for message in seen["history"]] == ["first question", "first answer"]
    assert resp["result"]["message_count"] == 2
    assert resp["result"].get("messages_omitted") is True


def test_session_branch_stored_sees_a_turn_lease_held_on_the_compression_root(monkeypatch):
    """HADESK-1042: a compression tip holds no lease of its own — the running turn's lease lives on
    the conversation's compression ROOT, so a whole-session branch of the tip must still roll back."""

    class _Scope:
        def __init__(self, db):
            self.db = db

        def __enter__(self):
            return self.db

        def __exit__(self, *_args):
            return False

    class _FakeDB(_HandleRepositories):
        def read_resume_conversations(self, key):
            assert key == "tip"
            return ResumeConversations(model=(), display=_replay([
                {"role": "user", "content": "first question", "timestamp": 1},
                {"role": "assistant", "content": "first answer", "timestamp": 2},
                {"role": "user", "content": "in-flight question", "timestamp": 3},
                {"role": "assistant", "content": "held draft", "display_kind": "hidden", "timestamp": 4},
                {"role": "assistant", "content": "interim draft", "finish_reason": "verification_required",
                 "timestamp": 5},
            ]))

        def conversation_root(self, session_id):
            assert session_id == "tip"
            return "root"

        def list_active_turn_lease_ids(self):
            return ("root",)

    class _FakeAgent:
        model = "test-model"

    seen: dict = {}
    db = _FakeDB()
    _fakes_are_handles(monkeypatch, _FakeDB)
    monkeypatch.setattr(server, "_profile_db", lambda _params: _Scope(db))
    monkeypatch.setattr(
        server,
        "_seed_branch_row",
        lambda _record, _key, _parent, history, *_args: seen.update(history=list(history)),
    )
    monkeypatch.setattr(server, "_make_agent", lambda *_args, **_kwargs: _FakeAgent())
    monkeypatch.setattr(server, "_session_info", lambda *_args: {"model": "test-model"})

    resp = server.handle_request(
        {
            "id": "1",
            "method": "session.branch_stored",
            "params": {"cols": 96, "parent_session_id": "tip", "source": "desktop"},
        }
    )

    try:
        assert "result" in resp, resp
        assert [message["content"] for message in seen["history"]] == ["first question", "first answer"]
        assert resp["result"]["message_count"] == 2
        assert resp["result"].get("messages_omitted") is True
    finally:
        with server._sessions_lock:
            server._sessions.pop(resp.get("result", {}).get("session_id"), None)


def test_session_create_branch_seed_failure_does_not_break_create(monkeypatch):
    """Best-effort persistence: a broken DB must not fail session.create."""

    class _FakeAgent:
        def __init__(self):
            self.model = "test-model"

    class _BrokenDB:
        pass

    class _BrokenSessions:
        def get_title(self, key):
            raise RuntimeError("db down")

    persistence = types.SimpleNamespace(sessions=_BrokenSessions())
    monkeypatch.setattr(server, "_get_db", lambda: _BrokenDB())
    monkeypatch.setattr(
        server, "_persistence_for", lambda db: contextlib.nullcontext(persistence if isinstance(db, _BrokenDB) else None))
    monkeypatch.setattr(server, "_make_agent", lambda sid, key, session_db=None, **_kw: _FakeAgent())
    monkeypatch.setattr(server, "_SlashWorker", lambda *a, **k: None)
    monkeypatch.setattr(server, "_session_info", lambda _a, *a2: {"model": "x"})
    monkeypatch.setattr(server, "_probe_credentials", lambda _a: None)
    monkeypatch.setattr(server, "_wire_callbacks", lambda _sid: None)
    monkeypatch.setattr(server, "_emit", lambda *a, **kw: None)

    import approval.gate as _approval

    monkeypatch.setattr(_approval, "register_gateway_notify", lambda key, cb: None)
    monkeypatch.setattr(_approval, "load_permanent_allowlist", lambda: None)

    resp = server.handle_request(
        {
            "id": "1",
            "method": "session.create",
            "params": {
                "source": "desktop",
                "parent_session_id": "parent-1",
                "messages": [{"role": "user", "content": "seed"}],
            },
        }
    )

    # Create itself still succeeds — the lazy first-prompt path remains as
    # the fallback for the seed.
    assert "result" in resp

    server._sessions.pop(resp["result"]["stored_session_id"], None)


def test_session_create_seed_failure_after_row_compensates(monkeypatch):
    """Partial-failure compensation (#93959 review): if the row commits but
    the transcript copy fails, the just-created child is DELETED so the lazy
    first-prompt fallback can retry cleanly. Without this, a durable empty
    row defeats _ensure_session_db_row's INSERT OR IGNORE and the renderer
    fail-latches on a transcript-less session again."""

    class _FakeAgent:
        def __init__(self):
            self.model = "test-model"

    seen: dict = {}

    class _FakeSessions:
        def get_title(self, _key):
            return "Parent"

        def next_title_in_lineage(self, current):
            return f"{current} #2"

        def get(self, _key):
            return None

        def create(self, spec):
            seen["created"] = spec.session_id

        def discard_unadmitted(self, session_id, *, media_root):
            seen["deleted"] = session_id
            return (session_id,)

    class _FakeMessages:
        def append_batch(self, session_id, messages, **kwargs):
            raise RuntimeError("transcript write failed")

    class _FakeDB:
        """The launch store; its writes go through ``persistence``."""

    persistence = types.SimpleNamespace(sessions=_FakeSessions(), messages=_FakeMessages())
    monkeypatch.setattr(server, "_get_db", lambda: _FakeDB())
    monkeypatch.setattr(
        server, "_persistence_for", lambda db: contextlib.nullcontext(persistence if isinstance(db, _FakeDB) else None))
    monkeypatch.setattr(server, "_make_agent", lambda sid, key, session_db=None, **_kw: _FakeAgent())
    monkeypatch.setattr(server, "_SlashWorker", lambda *a, **k: None)
    monkeypatch.setattr(server, "_session_info", lambda _a, *a2: {"model": "x"})
    monkeypatch.setattr(server, "_probe_credentials", lambda _a: None)
    monkeypatch.setattr(server, "_wire_callbacks", lambda _sid: None)
    monkeypatch.setattr(server, "_emit", lambda *a, **kw: None)

    import approval.gate as _approval

    monkeypatch.setattr(_approval, "register_gateway_notify", lambda key, cb: None)
    monkeypatch.setattr(_approval, "load_permanent_allowlist", lambda: None)

    resp = server.handle_request(
        {
            "id": "1",
            "method": "session.create",
            "params": {
                "source": "desktop",
                "parent_session_id": "parent-1",
                "title": "My Branch",
                "messages": [{"role": "user", "content": "seed"}],
            },
        }
    )

    assert "result" in resp
    key = resp["result"]["stored_session_id"]
    # The half-written child was rolled back — no durable empty row left to
    # shadow the lazy seed path.
    assert seen.get("deleted") == key
    # pending_title survived: it still lands via the lazy post-turn apply.
    runtime_sid = resp["result"]["session_id"]
    assert server._sessions[runtime_sid]["pending_title"] == "My Branch"

    server._sessions.pop(runtime_sid, None)


def test_session_create_seed_disk_full_keeps_row_for_retry(monkeypatch):
    """Disk-full is NOT compensated: the row stays (deleting data on a full
    disk can make things worse), create still succeeds, and the failure is
    observable at warning level (#93959 review)."""

    import logging as _logging

    class _FakeAgent:
        def __init__(self):
            self.model = "test-model"

    class _FakeDB:
        def create_session(self, key, **kwargs):
            pass

        def append_messages_batch(self, session_id, messages, **kwargs):
            raise OSError(28, "No space left on device")

    persistence = types.SimpleNamespace(sessions=types.SimpleNamespace(
        get_title=lambda _key: "Parent", next_title_in_lineage=lambda current: f"{current} #2"))
    monkeypatch.setattr(server, "_get_db", lambda: _FakeDB())
    monkeypatch.setattr(
        server, "_persistence_for", lambda db: contextlib.nullcontext(persistence if isinstance(db, _FakeDB) else None))
    monkeypatch.setattr(server, "_make_agent", lambda sid, key, session_db=None, **_kw: _FakeAgent())
    monkeypatch.setattr(server, "_SlashWorker", lambda *a, **k: None)
    monkeypatch.setattr(server, "_session_info", lambda _a, *a2: {"model": "x"})
    monkeypatch.setattr(server, "_probe_credentials", lambda _a: None)
    monkeypatch.setattr(server, "_wire_callbacks", lambda _sid: None)
    monkeypatch.setattr(server, "_emit", lambda *a, **kw: None)

    import approval.gate as _approval

    monkeypatch.setattr(_approval, "register_gateway_notify", lambda key, cb: None)
    monkeypatch.setattr(_approval, "load_permanent_allowlist", lambda: None)

    records: list = []

    class _Capture(_logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = _Capture(level=_logging.WARNING)
    root = _logging.getLogger()
    root.addHandler(handler)
    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "session.create",
                "params": {
                    "source": "desktop",
                    "parent_session_id": "parent-1",
                    "messages": [{"role": "user", "content": "seed"}],
                },
            }
        )
    finally:
        root.removeHandler(handler)

    assert "result" in resp
    # The failure surfaced at WARNING (observable), not buried at debug.
    warnings = [r for r in records if r.levelno >= _logging.WARNING]
    assert warnings

    server._sessions.pop(resp["result"]["stored_session_id"], None)


def test_session_create_without_parent_still_defers_row(monkeypatch):
    """Plain drafts keep the lazy-row contract: no parent + no explicit branch
    intent means no eager persistence (the original draft-hygiene invariant)."""

    class _FakeAgent:
        def __init__(self):
            self.model = "test-model"

    calls: dict = {"create": 0}

    class _FakeDB:
        def create_session(self, *a, **k):
            calls["create"] += 1

    monkeypatch.setattr(server, "_get_db", lambda: _FakeDB())
    monkeypatch.setattr(server, "_make_agent", lambda sid, key, session_db=None, **_kw: _FakeAgent())
    monkeypatch.setattr(server, "_SlashWorker", lambda *a, **k: None)
    monkeypatch.setattr(server, "_session_info", lambda _a, *a2: {"model": "x"})
    monkeypatch.setattr(server, "_probe_credentials", lambda _a: None)
    monkeypatch.setattr(server, "_wire_callbacks", lambda _sid: None)
    monkeypatch.setattr(server, "_emit", lambda *a, **kw: None)

    import approval.gate as _approval

    monkeypatch.setattr(_approval, "register_gateway_notify", lambda key, cb: None)
    monkeypatch.setattr(_approval, "load_permanent_allowlist", lambda: None)

    resp = server.handle_request(
        {"id": "1", "method": "session.create", "params": {"cols": 80}}
    )
    sid = resp["result"]["session_id"]
    server._sessions[sid]["agent_ready"].wait(timeout=2.0)

    assert calls["create"] == 0, "plain drafts must not persist eagerly"

    server._sessions.pop(sid, None)


def test_session_branch_installs_parent_profile_secret_scope(monkeypatch, tmp_path):
    """The branched agent must be built under the parent profile's secrets.

    session.branch already binds the parent's HERMES_HOME and state.db, but the
    secret scope is what makes get_secret() resolve that profile's .env. Without
    it the build falls through to process os.environ — the LAUNCH profile's
    credentials — which is exactly the cross-profile resolution #67605 fixed for
    session.create / session.resume.
    """
    import threading

    from agent.secret_scope import current_secret_scope

    profile_home = tmp_path / "profiles" / "mlperf"
    profile_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (profile_home / ".env").write_text(
        "PROXMOX_TOKEN=mlperf-secret\n", encoding="utf-8"
    )
    seen: dict = {"msgs": []}

    class ProfileDB(_HandleRepositories):
        def __init__(self, db_path=None):
            pass

        def get_title(self, _key):
            return "parent"

        def next_title_in_lineage(self, current):
            return f"{current} (branch)"

        def create(self, spec):
            seen["created"] = spec.session_id

        def append_batch(self, session_id, messages, **kwargs):
            seen["msgs"].extend(_copied(session_id, messages))
            return types.SimpleNamespace(outcomes=())

        def set_title(self, key, title):
            return True

        def get(self, key):
            return _stored({"id": key, "cwd": str(tmp_path)})

        def update_cwd(self, *a, **k):
            return None

        def close(self):
            return None

    class FakeAgent:
        def __init__(self):
            self.model = "test-model"
            self.session_id = None

    parent = {
        "session_key": "parent-key",
        "history": [{"role": "user", "content": "hi"}],
        "history_lock": threading.Lock(),
        "running": False,
        "cols": 80,
        "profile_home": str(profile_home),
        "source": "tui",
        "agent": FakeAgent(),
        "created_at": 1.0,
        "last_active": 1.0,
        "cwd": str(tmp_path),
    }
    server._sessions["parent"] = parent
    monkeypatch.setattr(server, "_get_db", lambda: ProfileDB())
    _stores_open_as(monkeypatch, ProfileDB)
    _fakes_are_handles(monkeypatch, ProfileDB)
    monkeypatch.setattr(server, "_claim_active_session_slot", lambda *a, **k: (None, None))

    def _fake_make_agent(*a, **k):
        scope = current_secret_scope()
        seen["scope"] = dict(scope) if scope else None
        return FakeAgent()

    monkeypatch.setattr(server, "_make_agent", _fake_make_agent)
    monkeypatch.setattr(server, "_set_session_context", lambda *a, **k: {})
    monkeypatch.setattr(server, "_clear_session_context", lambda *a, **k: None)
    monkeypatch.setattr(server, "_resolve_model", lambda: "test-model")
    monkeypatch.setattr(server, "_session_cwd", lambda s: str(tmp_path))
    monkeypatch.setattr(server, "_register_session_cwd", lambda *a, **k: None)
    monkeypatch.setattr(server, "_attach_worker", lambda *a, **k: None)
    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "session.branch",
                "params": {"session_id": "parent", "name": "forked"},
            }
        )
        assert "result" in resp, resp
        assert seen.get("scope") == {"PROXMOX_TOKEN": "mlperf-secret"}
    finally:
        for k in list(server._sessions):
            server._sessions.pop(k, None)


def test_session_branch_uses_persisted_display_history_after_compaction(monkeypatch, tmp_path):
    """A live branch must copy the complete visible transcript, not the compacted model tail."""
    profile_home = tmp_path / "profiles" / "mlperf"
    profile_home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    seen: dict = {"msgs": []}

    display_history = [
        {"role": "user", "content": "first question", "timestamp": 1.0},
        {"role": "assistant", "content": "first answer", "timestamp": 2.0},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call-1"}]},
        {"role": "tool", "content": "tool output", "tool_call_id": "call-1"},
        {"role": "user", "content": "second question", "timestamp": 3.0},
        {"role": "assistant", "content": "second answer", "timestamp": 4.0},
    ]

    class LaunchDB:
        def get_session_title(self, _key):
            return "launch"

    class ProfileSessions:
        def get_title(self, _key):
            return "parent"

        def next_title_in_lineage(self, current):
            return f"{current} (branch)"

        def get(self, _key):
            return types.SimpleNamespace(cwd=str(tmp_path), git_branch=None, git_repo_root=None, system_prompt=None)

        def update_cwd(self, *args, **kwargs):
            return None

        def create(self, _spec):
            return None

        def set_title(self, _key, _title):
            return True

        def set_auto_title(self, _key, _title, *, source):
            seen["title_source"] = source.value
            return True

    class ProfileMessages:
        def append_batch(self, session_id, messages, **kwargs):
            seen["msgs"].extend(_copied(session_id, messages))
            return types.SimpleNamespace(outcomes=())

        def read_resume_conversations(self, key):
            assert key == "parent-key"
            # The model projection has already been compacted to a summary + tail;
            # the display projection still contains every visible turn.
            return ResumeConversations(
                model=(ConversationMessage.from_openai_message({"role": "assistant", "content": "compact summary"}),),
                display=tuple(ConversationMessage.from_openai_message(message) for message in display_history),
            )

    class ProfileDB:
        """The parent profile's store; its reads and writes go through ``persistence``."""

        def __init__(self, db_path=None):
            seen.setdefault("inits", 0)
            seen["inits"] += 1

        def close(self):
            return None

    class FakeAgent:
        model = "test-model"
        session_id = None

    parent = {
        "session_key": "parent-key",
        # This is the model-fed projection after compaction: the old turns are
        # absent here even though the display projection above retains them.
        "history": [
            {"role": "assistant", "content": "compact summary"},
            {"role": "user", "content": "second question"},
            {"role": "assistant", "content": "second answer"},
        ],
        "history_lock": threading.Lock(),
        "running": False,
        "cols": 80,
        "profile_home": str(profile_home),
        "source": "tui",
        "agent": FakeAgent(),
        "created_at": 1.0,
        "last_active": 1.0,
        "cwd": str(tmp_path),
    }
    server._sessions["parent"] = parent
    persistence = types.SimpleNamespace(sessions=ProfileSessions(), messages=ProfileMessages())
    monkeypatch.setattr(server, "_get_db", lambda: LaunchDB())
    _stores_open_as(monkeypatch, ProfileDB)
    monkeypatch.setattr(
        server, "_persistence_for", lambda db: contextlib.nullcontext(persistence if isinstance(db, ProfileDB) else None))
    monkeypatch.setattr(server, "_claim_active_session_slot", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(server, "_make_agent", lambda *args, **kwargs: FakeAgent())
    monkeypatch.setattr(server, "_set_session_context", lambda *args, **kwargs: {})
    monkeypatch.setattr(server, "_clear_session_context", lambda *args, **kwargs: None)
    monkeypatch.setattr(server, "_resolve_model", lambda: "test-model")
    monkeypatch.setattr(server, "_session_cwd", lambda _session: str(tmp_path))
    monkeypatch.setattr(server, "_register_session_cwd", lambda *args, **kwargs: None)
    monkeypatch.setattr(server, "_attach_worker", lambda *args, **kwargs: None)

    try:
        response = server.handle_request(
            {
                "id": "1",
                "method": "session.branch",
                "params": {"session_id": "parent", "count": 4},
            }
        )

        assert "result" in response, response
        assert seen.get("title_source") == "derived"
        assert [message["content"] for message in seen["msgs"]] == [
            "first question",
            "first answer",
            "second question",
            "second answer",
        ]
        assert [message["text"] for message in response["result"]["messages"]] == [
            "first question",
            "first answer",
            "second question",
            "second answer",
        ]
    finally:
        for key in list(server._sessions):
            server._sessions.pop(key, None)


def test_model_options_does_not_overwrite_curated_models(monkeypatch):
    """The TUI model.options handler must surface the same curated model
    list as `hermes model` and the classic CLI /model picker.

    Regression: earlier versions of this handler unconditionally replaced
    each provider's curated ``models`` field with ``provider_model_ids()``
    (live /models catalog).  That pulled in hundreds of non-agentic models
    for providers like Nous whose /models endpoint returns image/video
    generators, rerankers, embeddings, and TTS models alongside chat models.
    """
    curated_providers = [
        {
            "slug": "nous",
            "name": "Nous",
            "models": ["moonshotai/kimi-k2.5", "anthropic/claude-opus-4.7"],
            "total_models": 30,
            "source": "built-in",
            "is_current": False,
            "is_user_defined": False,
        },
    ]

    monkeypatch.setattr(
        server,
        "_load_cfg",
        lambda: {"providers": {}, "custom_providers": []},
    )

    with patch(
        "hermes_cli.model_switch.list_authenticated_providers",
        return_value=curated_providers,
    ):
        # If provider_model_ids gets called at all, the handler is still
        # overwriting curated with live — that's the regression we're
        # guarding against.
        with patch("hermes_cli.models.provider_model_ids") as live_fetch:
            resp = server._methods["model.options"](99, {"session_id": ""})

    assert "result" in resp, resp
    providers = resp["result"]["providers"]
    nous = next((p for p in providers if p.get("slug") == "nous"), None)
    assert nous is not None
    assert nous["models"] == [
        "moonshotai/kimi-k2.5",
        "anthropic/claude-opus-4.7",
    ]
    assert nous["total_models"] == 30
    # Handler must not consult the live catalog — curated is the truth.
    live_fetch.assert_not_called()


def test_model_options_propagates_list_exception(monkeypatch):
    """If list_authenticated_providers itself raises, surface as an RPC
    error rather than swallowing to a blank picker."""
    monkeypatch.setattr(
        server,
        "_load_cfg",
        lambda: {"providers": {}, "custom_providers": []},
    )
    with patch(
        "hermes_cli.model_switch.list_authenticated_providers",
        side_effect=RuntimeError("catalog blew up"),
    ):
        resp = server._methods["model.options"](77, {"session_id": ""})
    assert "error" in resp
    assert resp["error"]["code"] == 5033
    assert "catalog blew up" in resp["error"]["message"]


def test_model_options_preserves_canonical_custom_row_after_agent_init(monkeypatch):
    from hermes_cli.inventory import ConfigContext

    class _Agent:
        provider = "custom"
        model = "qwen3.6:35b-65k"
        base_url = "http://127.0.0.1:11434/v1"

    server._sessions["custom-session"] = _session(agent=_Agent())
    monkeypatch.setattr(server, "_resolve_model", lambda: "")
    monkeypatch.setattr(
        "hermes_cli.inventory.load_picker_context",
        lambda: ConfigContext(
            current_provider="custom:local-ollama",
            current_model="qwen3.6:35b-65k",
            current_base_url="http://127.0.0.1:11434/v1",
            user_providers={},
            custom_providers=[],
        ),
    )
    canonical = Mock(return_value="custom:local-ollama")
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.canonical_custom_identity",
        canonical,
    )
    monkeypatch.setattr(
        "hermes_cli.model_switch.list_authenticated_providers",
        lambda **_kwargs: [
            {
                "slug": "custom:local-ollama",
                "name": "Local Ollama",
                "is_current": True,
                "is_user_defined": True,
                "models": ["qwen3.6:35b-65k"],
                "total_models": 1,
            },
            {
                "slug": "anthropic",
                "name": "Anthropic",
                "is_current": False,
                "is_user_defined": False,
                "models": ["claude-sonnet-4.6"],
                "total_models": 1,
            },
        ],
    )
    monkeypatch.setattr(
        "hermes_cli.auth.is_provider_explicitly_configured",
        lambda _slug: False,
    )
    # A host signed in to Claude Code / Anthropic OAuth would otherwise keep the anthropic row.
    monkeypatch.setattr("hermes_cli.inventory._anthropic_oauth_credentials_present", lambda: False)
    monkeypatch.setattr("hermes_cli.inventory._apply_pricing", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("hermes_cli.inventory._apply_capabilities", lambda *_args, **_kwargs: None)

    resp = server._methods["model.options"](
        102,
        {"session_id": "custom-session", "explicit_only": True},
    )

    assert "result" in resp, resp
    assert resp["result"]["provider"] == "custom:local-ollama"
    assert [row["slug"] for row in resp["result"]["providers"]] == [
        "custom:local-ollama"
    ]


def test_model_save_key_uses_credential_lifecycle_and_picker_context(monkeypatch):
    env_var = "TEST_PROVIDER_API_KEY"
    agent = object()
    picker_ctx = object()
    provider = {
        "slug": "test-provider",
        "name": "Test Provider",
        "models": ["test-model"],
        "total_models": 1,
    }
    server._sessions["save-key-session"] = _session(agent=agent)
    monkeypatch.setattr(
        "hermes_cli.auth.PROVIDER_REGISTRY",
        {
            "test-provider": types.SimpleNamespace(
                name="Test Provider",
                auth_type="api_key",
                api_key_env_vars=(env_var,),
            )
        },
    )
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: False)
    save_credential = Mock()
    monkeypatch.setattr(
        "hermes_cli.credential_lifecycle.save_provider_env_credential",
        save_credential,
    )
    picker_context = Mock(return_value=picker_ctx)
    monkeypatch.setattr(server, "_model_picker_context", picker_context)
    build_payload = Mock(return_value={"providers": [provider]})
    monkeypatch.setattr(
        "hermes_cli.inventory.build_models_payload",
        build_payload,
    )
    monkeypatch.setenv(env_var, "previous-value")
    fake_key = "replacement-" + "value"

    resp = server._methods["model.save_key"](
        103,
        {
            "slug": "test-provider",
            "api_key": fake_key,
            "session_id": "save-key-session",
        },
    )

    assert "result" in resp, resp
    assert resp["result"]["provider"] == {**provider, "authenticated": True}
    save_credential.assert_called_once_with(env_var, fake_key)


def test_model_save_key_reconciles_the_launch_profiles_stale_setup_record(monkeypatch, tmp_path):
    """The gated picker's own chat waits on ``setup.status``, which answers from the boot record:
    a key saved for the launch profile must flip a ``False`` record (+ ``setup.ready``) at once;
    a key saved for another profile (``profile`` param) must leave the launch record alone."""
    from hermes_cli import free_tier_bootstrap as fb

    monkeypatch.setattr("hermes_cli.auth.PROVIDER_REGISTRY", {"test-provider": types.SimpleNamespace(
        name="Test Provider", auth_type="api_key", api_key_env_vars=("TEST_PROVIDER_API_KEY",))})
    monkeypatch.setattr("hermes_cli.config.is_managed", lambda: False)
    monkeypatch.setattr("hermes_cli.credential_lifecycle.save_provider_env_credential", Mock())
    monkeypatch.setattr("hermes_cli.inventory.build_models_payload", Mock(return_value={"providers": []}))
    monkeypatch.setenv("TEST_PROVIDER_API_KEY", "previous-value")  # save_key exports the new key
    monkeypatch.setattr(fb, "_inventory_other_providers", lambda: True)
    monkeypatch.setattr(fb, "_resolve_inference", lambda: "test-provider")
    broadcasts = []
    monkeypatch.setattr(fb, "_broadcast", broadcasts.append)
    other_home = tmp_path / "profiles" / "other"  # model.save_key is profile scoped: "other" must exist
    other_home.mkdir(parents=True)
    monkeypatch.setattr(server, "_profile_home", lambda name: other_home if name == "other" else None)
    fb.reset_for_tests()
    stale = fb.SetupRecord(provider_configured=False, inference_provider="", free_tier_account=False,
                           has_identity=False, other_providers=False)
    with fb._lock:
        fb._record, fb._started = stale, True
        fb._done.set()
    try:
        params = {"slug": "test-provider", "api_key": "k-" + "1"}
        assert "result" in server._methods["model.save_key"](104, {**params, "profile": "other"})
        assert fb.current_record() is stale and broadcasts == [], "another profile's key is not ours"
        assert "result" in server._methods["model.save_key"](105, params)
        record = fb.current_record()
        assert record.provider_configured is True and record.inference_provider == "test-provider"
        assert broadcasts == [record]
    finally:
        fb.reset_for_tests()
