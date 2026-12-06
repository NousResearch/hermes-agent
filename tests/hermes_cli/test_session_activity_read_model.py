"""Activity privacy and HTTP contracts over real isolated persistence."""
from __future__ import annotations

import hashlib
import sqlite3

import pytest
from fastapi.testclient import TestClient

from agent.think_scrubber import THINK_TAG_NAMES
from hermes_cli import web_server
from hermes_cli.config_observer import host
from hermes_cli.web_routers import sessions as routes
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_observed_persistence_reader, open_persistence, open_persistence_reader, profile_scope
from tests.hermes_cli.config_observer.effects import EffectTrap


@pytest.fixture(autouse=True)
def _no_observer_host_leaks():
    host.stop_observer_host()
    yield
    host.stop_observer_host()


@pytest.fixture
def activity_store(tmp_path, monkeypatch):
    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_CONFIG_BACKEND", raising=False)
    monkeypatch.delenv("HERMES_MANAGED_DIR", raising=False)
    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.create(NewSession("session-root", "desktop"))
        # The observer host's registration (the web lifespan's job), captured before every window.
        host.refresh_observer_profile(home)
        yield store, home / "state.db"


def client():
    result = TestClient(web_server.app)
    result.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
    return result


def test_capabilities_do_not_open_store(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("discovery must not access a store")
    monkeypatch.setattr(routes, "_open_activity_store", forbidden)
    response = client().get("/api/sessions/capabilities")
    assert response.status_code == 200
    assert response.json() == {"capabilities": ["sessions.activity.read_model.v1"]}
    assert response.headers["cache-control"] == "private, no-store"


def test_real_projection_sanitized_and_bounded(activity_store):
    store, _ = activity_store
    for message in (NewMessage("user", "path /private/key"),
                    NewMessage("tool", "PRIVATE TOOL", tool_name="terminal"),
                    NewMessage("assistant", [{"type": "text", "text": "public answer"},
                        {"type": "reasoning", "text": "PRIVATE REASONING"},
                        {"type": "tool_result", "content": "PRIVATE RESULT"},
                        {"type": "image_url", "image_url": {"url": "https://private.invalid"}}],
                        reasoning="PRIVATE COLUMN"),
                    NewMessage("assistant", "x" * 600), NewMessage("assistant", "z" * 9000)):
        store.messages.append("session-root", message)
    response = client().get("/api/sessions/session-root/activity?limit=200")
    assert response.status_code == 200
    data = response.json()
    assert data["schema"] == "sessions.activity.read_model.v1"
    assert data["requested_session_id"] == "session-root"
    assert data["session"]["source"] == "desktop"
    assert data["window"] == {"limit": 200, "order": "latest", "source_rows": 4, "returned": 4}
    assert [m["role"] for m in data["messages"]] == ["user", "assistant", "assistant", "assistant"]
    assert data["messages"][0]["content"] == "[REDACTED: path-like content]"
    assert data["messages"][1]["content"] == "public answer"
    assert len(data["messages"][2]["content"]) == 500
    assert data["messages"][2]["truncated"] is True
    assert data["messages"][3]["content"] == "[REDACTED: message exceeds public read limit]"
    assert data["messages"][3]["truncated"] is True
    assert "PRIVATE" not in response.text
    assert "terminal" not in response.text
    assert "/private" not in response.text
    for message in data["messages"]:
        assert set(message) == {"message_id", "role", "content", "occurred_at", "truncated"}


@pytest.mark.parametrize("endpoint", ["/api/sessions/capabilities", "/api/sessions/session-root/activity"])
def test_head_representation_headers_match_get(activity_store, endpoint):
    activity_store[0].messages.append("session-root", NewMessage("assistant", "public answer"))
    get, head = client().get(endpoint), client().head(endpoint)
    assert get.status_code == head.status_code == 200
    assert head.content == b""
    for key in ("content-length", "content-type", "cache-control", "x-hermes-session-capabilities"):
        assert get.headers[key] == head.headers[key]


@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize("query,status", [("?unexpected=1", 400), ("?limit=1&limit=2", 400),
    ("?profile=default&profile=other", 400), ("?limit=201", 422), ("?limit=0", 422)])
def test_snapshot_query_is_closed(method, query, status):
    assert client().request(method, "/api/sessions/session-root/activity" + query).status_code == status


@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize("endpoint", ["/api/sessions/capabilities", "/api/sessions/session-root/activity"])
def test_activity_requires_existing_auth(method, endpoint):
    assert TestClient(web_server.app).request(method, endpoint).status_code == 401


def test_unknown_session_is_not_found(activity_store):
    assert client().get("/api/sessions/missing/activity").status_code == 404


def test_openapi_models_are_closed():
    schema = web_server.app.openapi()
    components = schema["components"]["schemas"]
    for name in ("SessionActivityResponse", "SessionActivitySessionResponse", "SessionActivityMessageResponse",
                 "SessionActivityCapabilitiesResponse", "SessionActivityWindowResponse"):
        assert components[name]["additionalProperties"] is False
    assert set(components["SessionActivityResponse"]["properties"]) == {
        "schema", "capabilities", "requested_session_id", "session", "messages", "window"}
    for endpoint in ("/api/sessions/{session_id}/activity", "/api/sessions/capabilities"):
        assert "content" not in schema["paths"][endpoint]["head"]["responses"]["200"]


@pytest.mark.parametrize("content", ["/workspace", "relative/private.txt", "./secret", "../secret",
    r"C:\Users\Alice\secret", r"\\server\share", "file:///root/key", "https://example.com/private/path"])
def test_path_like_content_fails_closed(content):
    assert routes._session_activity_redact_paths(content) == "[REDACTED: path-like content]"


def test_plain_public_text_retained():
    assert routes._session_activity_redact_paths("public answer") == "public answer"


def test_secrets_fully_redacted():
    secret = "ghp_" + "A" * 24 + "TAIL"
    message = routes._session_activity_message({"id": 1, "role": "assistant", "content": "token " + secret})
    assert message is not None
    assert secret[:6] not in message["content"]
    assert secret[-4:] not in message["content"]


_OPAQUE = "opaqueSecretValue12345"


@pytest.mark.parametrize("content", [
    f"my DB_PASSWORD={_OPAQUE} ok",
    '{"api_key": "' + _OPAQUE + '"}',
    f"api_key: {_OPAQUE}",
    f"export MY_SERVICE_TOKEN={_OPAQUE}",
])
def test_opaque_assignment_values_become_non_reusable_sentinels(content):
    """A prefix-less credential assigned to a credential-shaped key is masked, never echoed or head/tail-kept."""
    message = routes._session_activity_message({"id": 1, "role": "user", "content": content})
    assert message is not None
    assert _OPAQUE not in message["content"]
    assert _OPAQUE[:6] not in message["content"] and _OPAQUE[-4:] not in message["content"]
    assert "«redacted" in message["content"]


_OPAQUE_BEARER = "q7Zr2LmX9vKp4TnW8sYc3HdJ6fBg1NaE5uRo0iQt"


@pytest.mark.parametrize("content", [
    'headers = {"Authorization": "Bearer ' + _OPAQUE_BEARER + '"}',
    '{"headers": {"Authorization": "Bearer ' + _OPAQUE_BEARER + '"}}',
    f"my token: Bearer {_OPAQUE_BEARER}",
    "fetch(url, {headers: {Authorization: `Bearer " + _OPAQUE_BEARER + "`}})",
    "axios.get(url, {headers: {'Authorization': 'Bearer " + _OPAQUE_BEARER + "'}})",
    f"Authorization: Bearer {_OPAQUE_BEARER}",
])
@pytest.mark.parametrize("role", ["user", "assistant"])
def test_opaque_bearer_tokens_never_survive(content, role):
    """A prefix-less ``Bearer <opaque>`` credential carries no vendor shape; no byte of it may survive."""
    message = routes._session_activity_message({"id": 1, "role": role, "content": content})
    assert message is not None
    assert _OPAQUE_BEARER[:6] not in message["content"]
    assert _OPAQUE_BEARER[-4:] not in message["content"]


def test_opaque_assignment_redacted_over_http(activity_store):
    store, _ = activity_store
    store.messages.append("session-root", NewMessage("user", f"my DB_PASSWORD={_OPAQUE} ok"))
    response = client().get("/api/sessions/session-root/activity")
    assert response.status_code == 200
    assert _OPAQUE[:6] not in response.text and _OPAQUE[-4:] not in response.text


def test_redactor_failure_fails_closed(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("unavailable")
    monkeypatch.setattr(routes, "redact_sensitive_text", broken)
    message = routes._session_activity_message({"id": 1, "role": "user", "content": "secret"})
    assert message["content"] == "[REDACTED: content unavailable]"


@pytest.mark.parametrize("content", [{"image_url": "private"}, [{"type": "unknown", "text": "private"}]])
def test_unknown_content_omitted(content):
    assert routes._session_activity_message({"id": 1, "role": "user", "content": content}) is None


def _home_fingerprint(home):
    """Nested copies/rotations count as mutations, just like writes to the DB itself."""
    return {str(p.relative_to(home)): (
        hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None,
        p.stat().st_mtime_ns,
    ) for p in [home, *home.rglob("*")]}


@pytest.mark.parametrize("method", ["GET", "HEAD", "DB"])
@pytest.mark.parametrize("cache", ["cold", "edited"])
def test_activity_config_edit_never_mutates_home(activity_store, method, cache):
    from hermes_cli.config_backups import list_config_backups
    from hermes_cli.config_effective import load_user_config_effective

    _, path = activity_store
    home = path.parent
    # Stabilize SQLite's existing WAL reader index before measuring config-induced writes.
    with open_persistence_reader(path) as reader:
        assert reader.sessions.get("session-root") is not None
    config_path = home / "config.yaml"
    config_path.write_text("database:\n  cache_size: -1234\n", encoding="utf-8")
    if cache == "edited":
        assert load_user_config_effective()["database"]["cache_size"] == -1234
        # Keep the real writer's last-good copy, but allow another backup in the same second.
        backup, = list_config_backups(config_path, "good")
        backup.rename(backup.with_name("config.yaml.good.20000101-000000"))
        config_path.write_text("database:\n  cache_size: -2345\n", encoding="utf-8")
    before = _home_fingerprint(home)
    if method == "DB":
        with open_observed_persistence_reader(path) as reader:
            assert reader.sessions.get("session-root") is not None
            assert not reader.messages.read_activity("session-root")
    else:
        response = client().request(method, "/api/sessions/session-root/activity")
        assert response.status_code == 200
        assert response.headers["cache-control"] == "private, no-store"
        if method == "HEAD":
            assert response.content == b""
    assert _home_fingerprint(home) == before


@pytest.mark.parametrize("method", ["GET", "HEAD", "DB"])
@pytest.mark.parametrize("config_state", ["missing", "corrupt", "nonmapping"])
def test_activity_config_failure_never_mutates_home(activity_store, method, config_state):
    """#88701 S2 contract delta (SPEC section 10), every effect assertion kept:
    OLD: every case 200 / a DB read through the legacy reader.
    NEW: missing is still 200; corrupt and nonmapping are 503 ``Configuration unavailable`` (GET/HEAD) and
    ``ObserverConfigUnavailable(USER_INVALID)`` through ``open_observed_persistence_reader`` (DB)."""
    from hermes_cli.config_observer.errors import ObserverConfigUnavailable
    from hermes_cli.config_observer.model import Reason

    _, path = activity_store
    home = path.parent
    with open_persistence_reader(path) as reader:
        assert reader.sessions.get("session-root") is not None
    if config_state != "missing":
        (home / "config.yaml").write_text(
            "database: [unterminated" if config_state == "corrupt" else "[not, a, mapping]\n",
            encoding="utf-8")
    before = _home_fingerprint(home)
    refused = config_state != "missing"
    if method == "DB":
        if refused:
            with pytest.raises(ObserverConfigUnavailable) as caught:
                with open_observed_persistence_reader(path) as reader:
                    reader.sessions.get("session-root")
            assert caught.value.reason is Reason.USER_INVALID
        else:
            with open_observed_persistence_reader(path) as reader:
                assert reader.sessions.get("session-root") is not None
    else:
        response = client().request(method, "/api/sessions/session-root/activity")
        assert response.status_code == (503 if refused else 200)
        assert response.headers["cache-control"] == "private, no-store"
        if refused and method == "GET":
            assert response.json() == {"detail": "Configuration unavailable"}
    assert _home_fingerprint(home) == before


_TRANSPORT_LOGGERS = ("httpx", "httpcore", "asyncio", "anyio", "starlette", "fastapi", "urllib3")


def _window_effects(trap, method):
    """The trap's events an observed read must never cause. Threads and transport loggers belong to the ASGI
    test transport of an HTTP request (``asyncio.to_thread``/portal), not to the observer."""
    def own(event):
        kind, _, target = event
        if kind == "thread":
            return method == "DB"
        return not (kind == "logger" and target.strip("'").startswith(_TRANSPORT_LOGGERS))
    return [event for event in trap.events if own(event)]


@pytest.mark.parametrize("method", ["GET", "HEAD", "DB"])
@pytest.mark.parametrize("scenario", ["explicit-unset-envref", "corrupt-managed", "corrupt-last-good-backup"])
def test_activity_transitive_config_diagnostics_never_write_logs(activity_store, monkeypatch, method, scenario):
    """QA-88701-R2-01: every diagnostic source reaches the real root file handler.

    The nine historical cases (evidence/pr-88701-nine-red-tests.patch) with their scenarios and every
    effect assertion kept; the expected availability follows the approved fail-closed contract (SPEC
    section 10), an explicit delta:
      explicit-unset-envref:      OLD GET/HEAD 200, DB reads    -> NEW the same (the ref stays literal, a note).
      corrupt-managed:            OLD GET/HEAD 200, DB reads    -> NEW GET/HEAD 503, DB MANAGED_INVALID.
      corrupt-last-good-backup:   OLD GET/HEAD 200, DB reads    -> NEW GET/HEAD 503, DB USER_INVALID (the backup
                                                                    is never opened).
    DB cases go through the production ``open_observed_persistence_reader``. The observer's YAML parser
    emits no warning in any of them (A20)."""
    import logging

    from hermes_cli.config_observer.errors import ObserverConfigUnavailable
    from hermes_cli.config_observer.model import Reason
    from persistence_assembly import open_observed_persistence_reader as observed_reader

    store, path = activity_store
    home = path.parent
    store.messages.append("session-root", NewMessage("user", "public question"))
    with open_persistence_reader(path) as reader:
        assert reader.messages.read_activity("session-root")
    managed = home / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.delenv("QA_NOT_SET_SYNTHETIC", raising=False)
    config_path = home / "config.yaml"
    if scenario == "explicit-unset-envref":
        config_path.write_text("model:\n  api_key: ${env:QA_NOT_SET_SYNTHETIC}\n", encoding="utf-8")
    elif scenario == "corrupt-managed":
        config_path.write_text("database:\n  cache_size: -1234\n", encoding="utf-8")
        (managed / "config.yaml").write_text("model: [unterminated", encoding="utf-8")
    else:
        config_path.write_text("database: [unterminated", encoding="utf-8")
        backup = home / "backups/config/config.yaml.good.20000101-000000"
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_text("model: [unterminated", encoding="utf-8")
    host.refresh_observer_profile(home)  # the host captures the fixture's managed scope before the window
    logs = home / "logs"
    logs.mkdir(exist_ok=True)
    log_path = logs / "application.log"
    handler = logging.FileHandler(log_path)
    handler.setLevel(logging.WARNING)
    root = logging.getLogger()
    root.addHandler(handler)
    expected_reason = {
        "corrupt-managed": Reason.MANAGED_INVALID,
        "corrupt-last-good-backup": Reason.USER_INVALID,
    }.get(scenario)
    try:
        before = _home_fingerprint(home)
        backup_opens = []
        if scenario == "corrupt-last-good-backup":
            from hermes_cli import config_backups
            monkeypatch.setattr(config_backups, "load_newest_good_backup",
                                lambda *a, **k: backup_opens.append(a))
        with EffectTrap() as trap:
            if method == "DB":
                if expected_reason is not None:
                    with pytest.raises(ObserverConfigUnavailable) as caught:
                        with observed_reader(path) as reader:
                            reader.sessions.get("session-root")
                    assert caught.value.reason is expected_reason
                else:
                    with observed_reader(path) as reader:
                        assert reader.messages.read_activity("session-root")[0].content == "public question"
            else:
                response = client().request(method, "/api/sessions/session-root/activity")
                assert response.status_code == (503 if expected_reason is not None else 200)
                assert response.headers["cache-control"] == "private, no-store"
                if method == "HEAD":
                    assert response.content == b""
                elif expected_reason is not None:
                    assert response.json() == {"detail": "Configuration unavailable"}
                else:
                    assert response.json()["messages"][0]["content"] == "public question"
        handler.flush()
        assert _home_fingerprint(home) == before
        assert log_path.read_bytes() == b""
        assert _window_effects(trap, method) == []
        assert backup_opens == []
    finally:
        root.removeHandler(handler)
        handler.close()


@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize("state", ["missing", "empty", "corrupt", "old-schema"])
def test_snapshot_never_bootstraps_or_heals(tmp_path, monkeypatch, state, method):
    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    path = home / "state.db"
    if state == "empty":
        path.write_bytes(b"")
    elif state == "corrupt":
        path.write_bytes(b"not a sqlite database")
    elif state == "old-schema":
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY)")
    (home / "config.yaml").write_text("database:\n  cache_size: -3456\n", encoding="utf-8")
    monkeypatch.delenv("HERMES_CONFIG_BACKEND", raising=False)
    host.refresh_observer_profile(home)  # registered: the store, not the config, is what is refused here
    before = _home_fingerprint(home)
    response = client().request(method, "/api/sessions/session-root/activity")
    assert response.status_code == 503
    if method == "GET":
        assert response.json() == {"detail": "Session store unavailable"}
    assert _home_fingerprint(home) == before
    assert str(home) not in response.text


def test_storage_activity_caps_rows_and_bytes(activity_store):
    store, path = activity_store
    for i in range(202):
        store.messages.append("session-root", NewMessage("assistant", str(i)))
    store.messages.append("session-root", NewMessage("assistant", "z" * 8193))
    with open_persistence_reader(path) as reader:
        rows = reader.messages.read_activity("session-root", limit=900)
    assert len(rows) == 200
    assert rows[0].content == "3"
    assert rows[-1].content is None
    assert rows[-1].content_oversized is True


@pytest.mark.parametrize("content", ['path="/root/private"', '`/root/private`', "key=/root/private", "x,/root/private"])
def test_delimited_paths_fail_closed(content):
    assert routes._session_activity_redact_paths(content) == "[REDACTED: path-like content]"


def test_metadata_cannot_bypass_sanitizer(activity_store):
    store, _ = activity_store
    secret = "ghp_" + "B" * 24 + "TAIL"
    store.sessions.create(NewSession(secret, "path=/root/private"))
    response = client().get(f"/api/sessions/{secret}/activity")
    assert response.status_code == 200
    assert secret[:6] not in response.text
    assert secret[-4:] not in response.text
    assert "/root/private" not in response.text


@pytest.mark.parametrize("content", [[{"type": [], "text": "private"}], [{"type": {}, "text": "private"}]])
def test_malformed_block_types_are_omitted(content):
    assert routes._session_activity_message({"id": 1, "role": "assistant", "content": content}) is None


@pytest.mark.parametrize("tag", ["<think>", "<analysis>", "<reasoning>"])
def test_inline_reasoning_fails_closed(tag):
    message = routes._session_activity_message({"id": 1, "role": "assistant", "content": tag + "PRIVATE REASONING"})
    assert "PRIVATE REASONING" not in message["content"]


_REASONING_TAGS = (*THINK_TAG_NAMES, "analysis")


@pytest.mark.parametrize("name", _REASONING_TAGS)
@pytest.mark.parametrize("shape", ["{open}PRIVATE REASONING", "PRIVATE REASONING{close}public answer"])
def test_every_reasoning_tag_fails_closed(name, shape):
    """Open-only and orphan-close reasoning of every shared tag name redacts as reasoning, not as a path."""
    content = shape.format(open=f"<{name}>", close=f"</{name}>")
    message = routes._session_activity_message({"id": 1, "role": "assistant", "content": content})
    assert message is not None
    assert message["content"] == "[REDACTED: reasoning content]"


def test_hidden_scaffolds_and_compaction_never_project(activity_store):
    store, _ = activity_store
    for message in (NewMessage("user", "PRIVATE HIDDEN", display_kind="hidden"),
                    NewMessage("assistant", "PRIVATE SUMMARY", compressed_summary=True),
                    NewMessage("assistant", "public answer")):
        store.messages.append("session-root", message)
    response = client().get("/api/sessions/session-root/activity")
    assert response.status_code == 200
    assert "PRIVATE" not in response.text
    assert [m["content"] for m in response.json()["messages"]] == ["public answer"]


_LEGACY_SYNTHETIC_ROWS = (
    ("user", "[IMPORTANT: Background process proc_1 completed (exit code 0).\nCommand: echo PRIVATE-BG-CMD\n"
             "Output:\nPRIVATE-BG-OUTPUT]"),
    ("user", "[ASYNC DELEGATION COMPLETE — d1]\nPRIVATE-DELEGATION-RESULT"),
    ("user", "A background subagent you dispatched earlier has finished. PRIVATE-SUBAGENT"),
    ("user", "[System: The active model for this chat has changed to PRIVATE-MODEL.]"),
    ("user", "[System note: Your previous turn was interrupted mid-run — the app stopped. "
             "The interrupted request was:]\n\nPRIVATE-AUTO-CONTINUE"),
    ("user", "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted. PRIVATE-LEGACY-SUMMARY"),
    ("user", "[CONTEXT SUMMARY]: PRIVATE-OLDEST-SUMMARY"),
    ("user", "[Your active task list was preserved across context compression]\n- PRIVATE-TODO"),
    ("assistant", "[CONTEXT COMPACTION — REFERENCE ONLY] PRIVATE-ASSISTANT-SUMMARY"),
)


def _append_legacy_untyped(store, path, rows):
    for role, content in rows:
        store.messages.append("session-root", NewMessage(role, content))
    # Rows written before display typing / the _compressed_summary column carry neither.
    with sqlite3.connect(path) as db:
        db.execute("UPDATE messages SET display_kind = NULL, _compressed_summary = 0")


def test_legacy_untyped_synthetic_rows_never_project(activity_store):
    store, path = activity_store
    _append_legacy_untyped(store, path, (("user", "public question"), *_LEGACY_SYNTHETIC_ROWS,
                                         ("assistant", "public answer")))
    response = client().get("/api/sessions/session-root/activity")
    assert response.status_code == 200
    assert "PRIVATE" not in response.text
    assert [(m["role"], m["content"]) for m in response.json()["messages"]] == [
        ("user", "public question"), ("assistant", "public answer")]


@pytest.mark.parametrize("structured", [False, True])
def test_upstream_inflight_restatement_never_projects_as_an_authored_turn(activity_store, structured):
    """The new compaction replay frame is model scaffolding, not another human message."""
    from session_rules.turns import _INFLIGHT_TASK_REPLAY_HEADER

    store, path = activity_store
    replay = _INFLIGHT_TASK_REPLAY_HEADER + "\nPRIVATE-REPLAY-REQUEST"
    content = [{"type": "text", "text": replay}] if structured else replay
    store.messages.append("session-root", NewMessage("user", "public question"))
    store.messages.append("session-root", NewMessage("user", content))
    store.messages.append("session-root", NewMessage("assistant", "public answer"))
    with sqlite3.connect(path) as db:
        db.execute("UPDATE messages SET display_kind = NULL, _compressed_summary = 0")
    response = client().get("/api/sessions/session-root/activity")
    assert response.status_code == 200
    assert "PRIVATE-REPLAY" not in response.text
    assert [(m["role"], m["content"]) for m in response.json()["messages"]] == [
        ("user", "public question"), ("assistant", "public answer")]


def test_store_activity_read_excludes_legacy_untyped_synthetic_rows(activity_store):
    store, path = activity_store
    _append_legacy_untyped(store, path, (*_LEGACY_SYNTHETIC_ROWS, ("user", "public question")))
    with open_persistence_reader(path) as reader:
        rows = reader.messages.read_activity("session-root", limit=200)
    assert [(row.role, row.content) for row in rows] == [("user", "public question")]


@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize("query", ["?unexpected=secret", "?profile=default&profile=other", "?limit=1"])
def test_discovery_query_is_closed(method, query):
    assert client().request(method, "/api/sessions/capabilities" + query).status_code == 400


@pytest.mark.parametrize("query", ["?limit=ghp_" + "C" * 24 + "TAIL", "?ghp_" + "C" * 24 + "TAIL=1"])
def test_invalid_query_does_not_echo_secret(query):
    response = client().get("/api/sessions/session-root/activity" + query)
    assert response.status_code in (400, 422)
    assert "ghp_" not in response.text
    assert "TAIL" not in response.text


@pytest.mark.parametrize("raw", ["%EF%BC%95", "%D9%A5", "1_0", "%2B5", "%205", "5%20", "0x5"])
def test_limit_accepts_only_ascii_decimal_digits(raw):
    """``int()`` accepts Unicode digits, underscores, signs and padding; the snapshot does not, and never echoes them."""
    response = client().get("/api/sessions/session-root/activity?limit=" + raw)
    assert response.status_code == 422
    assert response.json() == {"detail": "invalid_limit"}


@pytest.fixture
def storeless_home(tmp_path, monkeypatch):
    home = tmp_path / "storeless"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))


@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize("endpoint,status", [
    ("/api/sessions/session-root/activity?bad=1", 400), ("/api/sessions/session-root/activity?limit=0", 422),
    ("/api/sessions/missing/activity", 404), ("/api/sessions/capabilities?bad=1", 400)])
def test_error_responses_are_not_cacheable(activity_store, method, endpoint, status):
    response = client().request(method, endpoint)
    assert response.status_code == status
    assert response.headers.get("cache-control") == "private, no-store"


@pytest.mark.parametrize("method", ["PATCH", "DELETE"])
def test_reserved_capability_mutation_refusal_is_not_cacheable(method):
    response = client().request(method, "/api/sessions/capabilities")
    assert response.status_code == 405
    assert response.headers.get("allow") == "GET, HEAD"
    assert response.headers.get("cache-control") == "private, no-store"


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_unavailable_store_response_is_not_cacheable(storeless_home, method):
    response = client().request(method, "/api/sessions/session-root/activity")
    assert response.status_code == 503
    assert response.headers.get("cache-control") == "private, no-store"


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_profile_error_response_is_not_cacheable(method):
    response = client().request(method, "/api/sessions/session-root/activity?profile=no-such-profile-zz")
    assert response.status_code in (400, 404)
    assert response.headers.get("cache-control") == "private, no-store"


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_profile_errors_do_not_echo_private_names(method):
    response = client().request(method, "/api/sessions/session-root/activity?profile=ghp_" + "c" * 24 + "tail")
    assert response.status_code in (400, 404)
    assert "ghp_" not in response.text
    assert "c" * 12 not in response.text


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE", "OPTIONS", "TRACE", "CONNECT"])
@pytest.mark.parametrize("endpoint", ["/api/sessions/capabilities", "/api/sessions/session-root/activity"])
def test_activity_method_allowlist_is_closed(method, endpoint):
    response = client().request(method, endpoint)
    assert response.status_code == 405


def test_malformed_message_timestamp_is_not_an_egress_field(activity_store):
    store, path = activity_store
    store.messages.append("session-root", NewMessage("assistant", "public answer"))
    secret = "ghp_" + "D" * 24 + "TAIL"
    with sqlite3.connect(path) as db:
        db.execute("UPDATE messages SET timestamp = ?", (secret,))
    response = client().get("/api/sessions/session-root/activity")
    assert response.status_code == 200
    assert response.json()["messages"][0]["occurred_at"] is None
    assert secret not in response.text


def test_activity_profile_selection_never_reads_launch_profile(activity_store):
    launch, path = activity_store
    launch.messages.append("session-root", NewMessage("assistant", "launch answer"))
    home = path.parent / "profiles" / "alpha"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    with open_persistence(profile_scope(home=home)) as other:
        other.sessions.create(NewSession("session-root", "desktop"))
        other.messages.append("session-root", NewMessage("assistant", "alpha answer"))
    host.refresh_observer_profile(home)  # the profile's own registration, as its lifecycle writer makes it
    response = client().get("/api/sessions/session-root/activity?profile=alpha")
    assert response.status_code == 200
    assert response.json()["session"]["profile_id"] == "alpha"
    assert [m["content"] for m in response.json()["messages"]] == ["alpha answer"]
    assert "launch answer" not in response.text


# --- #88701 S2: the activity endpoint reads config through the observer (T5) -----------------------------

_SENTINEL = "zz-observer-sentinel-41"


def _corrupt_config(home):
    (home / "config.yaml").write_text("database: [unterminated", encoding="utf-8")


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_config_unavailable_precedes_session_not_found(activity_store, monkeypatch, method):
    """A07: valid profile + unknown session + unavailable config is 503, decided before any session lookup."""
    from persistence.sqlite.conversation import sessions as sqlite_sessions
    _, path = activity_store
    _corrupt_config(path.parent)
    looked_up = []
    for name in ("resolve_id", "get", "list_row"):
        real = getattr(sqlite_sessions.SQLiteSessionRepository, name)
        monkeypatch.setattr(sqlite_sessions.SQLiteSessionRepository, name,
                            lambda self, *a, _r=real, _n=name, **k: looked_up.append(_n) or _r(self, *a, **k))
    response = client().request(method, "/api/sessions/missing/activity")
    assert response.status_code == 503
    assert response.headers["cache-control"] == "private, no-store"
    assert looked_up == []
    _corrupt_config(path.parent)
    (path.parent / "config.yaml").write_text("{}\n", encoding="utf-8")
    assert client().request(method, "/api/sessions/missing/activity").status_code == 404


def test_head_configuration_unavailable_has_get_headers_without_body(activity_store):
    """A08."""
    _, path = activity_store
    _corrupt_config(path.parent)
    get, head = client().get("/api/sessions/session-root/activity"), client().head("/api/sessions/session-root/activity")
    assert get.status_code == head.status_code == 503
    assert get.json() == {"detail": "Configuration unavailable"}
    assert head.content == b""
    for key in ("content-length", "content-type", "cache-control"):
        assert get.headers[key] == head.headers[key]
    assert "etag" not in {k.lower() for k in get.headers}


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_activity_auth_query_and_closed_models_are_unchanged(activity_store, monkeypatch, method):
    """A09: auth and the closed query run before any observation; the models stay closed."""
    observed = []
    real = host.observe_profile
    monkeypatch.setattr(host, "observe_profile", lambda scope: observed.append(scope) or real(scope))
    assert TestClient(web_server.app).request(method, "/api/sessions/session-root/activity").status_code == 401
    assert client().request(method, "/api/sessions/session-root/activity?bad=1").status_code == 400
    assert client().request(method, "/api/sessions/session-root/activity?limit=0").status_code == 422
    assert observed == []
    assert client().request(method, "/api/sessions/session-root/activity").status_code == 200
    assert len(observed) == 1
    schema = web_server.app.openapi()["components"]["schemas"]
    assert schema["SessionActivityResponse"]["additionalProperties"] is False


@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize("state", ["provider", "env", "managed", "ok"])
def test_snapshot_internals_and_sensitive_diagnostics_never_reach_http(activity_store, monkeypatch, method, state):
    """A18: no provider name, env value, path, token, generation or exception text reaches body or headers."""
    store, path = activity_store
    home = path.parent
    store.messages.append("session-root", NewMessage("assistant", "public answer"))
    monkeypatch.setenv("OBS_SECRET_SENTINEL", _SENTINEL)
    if state == "provider":
        (home / "config.yaml").write_text(f"persistence:\n  provider: {_SENTINEL}\n", encoding="utf-8")
    elif state == "env":
        (home / "config.yaml").write_text("model:\n  api_key: ${OBS_SECRET_SENTINEL}\n"
                                          f"database:\n  cache_size: {_SENTINEL}\n", encoding="utf-8")
    elif state == "managed":
        managed = home / "managed"
        managed.mkdir()
        (managed / "config.yaml").write_text(f"model: [{_SENTINEL}", encoding="utf-8")
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    host.refresh_observer_profile(home)
    response = client().request(method, "/api/sessions/session-root/activity")
    assert response.status_code == (503 if state in ("provider", "managed") else 200)
    blob = response.text + "\n".join(f"{k}: {v}" for k, v in response.headers.items())
    for secret in (_SENTINEL, str(home), "provider_unsupported", "managed_invalid", "token", "serial",
                   "inode", "etag"):
        assert secret not in blob


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_unregistered_profile_is_503_without_any_store_or_config_read(tmp_path, monkeypatch, method):
    """A host that never registered the profile answers 503 before opening the store or reading config."""
    home = tmp_path / "unregistered"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_CONFIG_BACKEND", raising=False)
    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.create(NewSession("session-root", "desktop"))
    (home / "config.yaml").write_text(f"display:\n  name: {_SENTINEL}\n", encoding="utf-8")
    from hermes_cli import config_backend
    reads = []
    real = config_backend.read_layer_bytes
    monkeypatch.setattr(config_backend, "read_layer_bytes", lambda *a, **k: reads.append(a) or real(*a, **k))
    response = client().request(method, "/api/sessions/session-root/activity")
    assert response.status_code == 503 and response.headers["cache-control"] == "private, no-store"
    assert reads == []


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_remote_cold_get_head_never_bootstrap_auth_or_read_local_file(tmp_path, monkeypatch, method):
    """A02: a remote deployment no host registered in this process answers 503 with no boot, credential,
    request, poller or local config read; the local ``config.yaml`` sentinel is never opened."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.create(NewSession("session-root", "desktop"))
    sentinel = home / "config.yaml"
    sentinel.write_text(f"display:\n  name: {_SENTINEL}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_CONFIG_BACKEND", "remote")
    monkeypatch.setenv("HERMES_CONFIG_REMOTE_URL", "https://plane.invalid/cfg")
    monkeypatch.setenv("HERMES_CONFIG_INSTANCE_ID", "inst-cold")
    from plugins.config_backends import remote as remote_pkg
    from plugins.config_backends.remote import backend as backend_mod
    from plugins.config_backends.remote import client as plane_client
    remote_pkg._reset_for_tests()
    calls = []

    def refuse(name):
        def forbidden(*_a, **_k):
            calls.append(name)
            raise AssertionError(name)
        return forbidden

    for owner, name in ((backend_mod.RemoteBackend, "_state"), (backend_mod.RemoteBackend, "_boot_fetch"),
                        (backend_mod.RemoteBackend, "_ensure_poller"), (plane_client, "bearer"),
                        (plane_client, "request")):
        monkeypatch.setattr(owner, name, refuse(name))
    opened = []
    real_open = open

    def tracking_open(file, *a, **k):
        if str(file) == str(sentinel):
            opened.append(file)
        return real_open(file, *a, **k)

    monkeypatch.setattr("builtins.open", tracking_open)
    with EffectTrap() as trap:
        response = client().request(method, "/api/sessions/session-root/activity")
    assert response.status_code == 503 and response.headers["cache-control"] == "private, no-store"
    assert calls == [] and opened == []
    assert not {kind for kind, _, _ in _window_effects(trap, "GET")} & {"auth", "network"}
    remote_pkg._reset_for_tests()
