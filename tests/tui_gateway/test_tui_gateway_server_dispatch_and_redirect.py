"""Compress, file attachment, command dispatch, and redirect tests (split from test_tui_gateway_server.py)."""
from persistence.conversation.messages import ConversationMessage
from persistence.conversation.messages import ConversationRequest
from unittest.mock import Mock
from pathlib import Path
from persistence.conversation.messages import TranscriptView
import contextlib
import pytest
from tests.fixtures.storage_read import conversation
from unittest.mock import patch
from tests.fixtures.storage_seed import seed_messages
from tests.fixtures.storage_seed import seed_session
from tui_gateway import server
from tests.gateway.fixtures.storage_handles import storage_handle
import sys
import threading
import types
import pytest
from tests.tui_gateway import test_tui_gateway_server as _base

_neuter_agent_prewarm_timer = _base._neuter_agent_prewarm_timer
_reap_leaked_notification_pollers = _base._reap_leaked_notification_pollers
_HandleRepositories = _base._HandleRepositories
_ImmediateThread = _base._ImmediateThread
_fakes_are_handles = _base._fakes_are_handles
_route_store = _base._route_store
_session = _base._session
_stored = _base._stored


def test_session_compress_forwards_config_ceiling_budget_to_compute_host(monkeypatch):
    session = _session(agent=None, _compute_host_active=True)
    server._sessions["sid"] = session
    calls = []

    def send_control(*args, **kwargs):
        calls.append((args, kwargs))
        return {
            "type": "control.ack",
            "result": {
                "status": "compressed",
                "messages": [],
                "removed": 0,
                "summary": {"headline": "Already compressed", "noop": True},
            },
        }

    monkeypatch.setattr(server, "_session_uses_compute_host", lambda _session: True)
    monkeypatch.setattr(server, "_send_compute_host_control", send_control)
    monkeypatch.setattr(
        server, "_load_cfg", lambda: {"compression": {"context_total_ceiling_seconds": 300}}
    )

    try:
        resp = server.handle_request(
            {"id": "1", "method": "session.compress", "params": {"session_id": "sid"}}
        )
    finally:
        server._sessions.pop("sid", None)

    assert resp["result"]["status"] == "compressed"
    assert len(calls) == 1
    (sid_arg,), kwargs = calls[0]
    assert sid_arg == "sid"
    assert kwargs["route_name"] == "session.compress"
    assert kwargs["command"] == "/compress"
    assert kwargs["wait"] is True
    # #97948: the waiter follows compression.context_total_ceiling_seconds
    # (+30s slack) instead of a hard-coded 120s, and registers a late-ack
    # handler so a compress that outlives it is still adopted.
    assert kwargs["timeout"] == 330.0
    assert callable(kwargs["on_late_ack"])


def test_session_compress_preserves_compute_host_aborted_summary(monkeypatch):
    session = _session(agent=None, _compute_host_active=True)
    server._sessions["sid"] = session
    result = {
        "status": "aborted",
        "messages": [{"role": "user", "content": "preserved context"}],
        "removed": 0,
        "summary": {
            "aborted": True,
            "headline": "Compression aborted: 6 messages preserved",
            "note": "No compression provider is configured.",
        },
    }
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda _session: True)
    monkeypatch.setattr(
        server,
        "_send_compute_host_control",
        lambda *args, **kwargs: {
            "type": "control.ack",
            "result": result,
            "session_key": "rotated-host-key",
            "history_version": 7,
            "message_count": 1,
            "session_info": {"model": "host-model"},
        },
    )

    try:
        resp = server.handle_request(
            {"id": "1", "method": "session.compress", "params": {"session_id": "sid"}}
        )
    finally:
        server._sessions.pop("sid", None)

    assert resp["result"] == {**result, "turn_isolation": True}
    assert session["session_key"] == "rotated-host-key"
    assert session["history_version"] == 7
    assert session["_metadata_message_count"] == 1
    assert session["_metadata_mirror"]["model"] == "host-model"


def test_session_compress_reports_aborted_summary_without_success(monkeypatch):
    compression_state = types.SimpleNamespace(
        _last_compress_aborted=True,
        _last_summary_fallback_used=False,
        _last_summary_error=(
            "Provider 'opencode-zen' is set in config.yaml but no API key was found."
        ),
    )
    agent = types.SimpleNamespace(
        context_compressor=compression_state,
        _cached_system_prompt="",
        tools=None,
    )
    history = [{"role": "user", "content": f"m{i}"} for i in range(6)]
    server._sessions["sid"] = _session(agent=agent, history=history)

    monkeypatch.setattr(
        server,
        "_compress_session_history",
        lambda session, focus_topic=None, **_kw: (0, {"total": 42}),
    )
    monkeypatch.setattr(server, "_session_info", lambda _agent, *a: {"model": "x"})

    try:
        with patch("tui_gateway.server._emit"):
            resp = server.handle_request(
                {
                    "id": "1",
                    "method": "session.compress",
                    "params": {"session_id": "sid"},
                }
            )

        result = resp["result"]
        assert result["status"] == "aborted"
        assert result["removed"] == 0
        assert result["summary"]["aborted"] is True
        assert "no API key was found" in result["summary"]["note"]
        assert "Compressed:" not in result["summary"]["headline"]
    finally:
        server._sessions.pop("sid", None)


def test_session_compress_syncs_session_key_after_rotation(monkeypatch):
    """LCM notification follows the TUI's final session-key transition."""
    from agent.conversation_compression import (
        _queue_context_engine_compression_notification,
    )

    events = []
    agent = types.SimpleNamespace(
        session_id="rotated-id",
        context_compressor=types.SimpleNamespace(
            on_session_start=lambda *_args, **_kwargs: events.append("notify")
        ),
    )
    server._sessions["sid"] = _session(agent=agent)
    server._sessions["sid"]["session_key"] = "old-key"
    server._sessions["sid"]["pending_title"] = "stale title"

    def _compress(session, focus_topic=None, **_kw):
        _queue_context_engine_compression_notification(
            session["agent"],
            new_session_id="rotated-id",
            old_session_id="old-key",
        )
        return 2, {"total": 42}

    monkeypatch.setattr(server, "_compress_session_history", _compress)
    monkeypatch.setattr(server, "_session_info", lambda _agent, *a: {"model": "x"})
    restart_calls = []
    monkeypatch.setattr(
        server,
        "_restart_slash_worker",
        lambda sid, s: (restart_calls.append(s), events.append("sync")),
    )

    try:
        with patch("tui_gateway.server._emit"):
            server.handle_request(
                {
                    "id": "1",
                    "method": "session.compress",
                    "params": {"session_id": "sid"},
                }
            )

        assert server._sessions["sid"]["session_key"] == "rotated-id"
        assert server._sessions["sid"]["pending_title"] is None
        assert len(restart_calls) == 1
        assert events == ["sync", "notify"]
    finally:
        server._sessions.pop("sid", None)


def test_session_compress_sync_failure_discards_lcm_notification(monkeypatch):
    from agent.conversation_compression import (
        _queue_context_engine_compression_notification,
    )

    events = []
    agent = types.SimpleNamespace(
        session_id="rotated-id",
        context_compressor=types.SimpleNamespace(
            on_session_start=lambda *_args, **_kwargs: events.append("notify")
        ),
    )
    server._sessions["sid"] = _session(agent=agent)
    server._sessions["sid"]["session_key"] = "old-key"

    def _compress(session, focus_topic=None, **_kw):
        _queue_context_engine_compression_notification(
            session["agent"],
            new_session_id="rotated-id",
            old_session_id="old-key",
        )
        return 2, {"total": 42}

    monkeypatch.setattr(server, "_compress_session_history", _compress)
    monkeypatch.setattr(
        server,
        "_session_info",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("finalization failed")),
    )

    try:
        with patch("tui_gateway.server._emit"):
            resp = server.handle_request(
                {
                    "id": "1",
                    "method": "session.compress",
                    "params": {"session_id": "sid"},
                }
            )
        assert resp["error"]["code"] == 5005
        assert events == []
    finally:
        server._sessions.pop("sid", None)


def test_slash_exec_r7_read_commands_use_metadata_mirror_flag_on(monkeypatch):
    class _ExplodingWorker:
        def __init__(self, *args, **kwargs):
            raise AssertionError("slash worker should not run for isolated read commands")

    history_from_db = [
        {"role": "user", "content": "live question from state db"},
        {"role": "assistant", "content": "live answer from state db"},
    ]

    class _DB:
        def get_session(self, key):
            assert key == "session-key"
            return {
                "title": "Live title",
                "started_at": 1_700_000_000,
                "updated_at": 1_700_000_060,
                "pinned": True,
            }

        def get_resume_conversations(self, session_id):
            return (
                self.get_messages_as_conversation(session_id, repair_alternation=True),
                self.get_messages_as_conversation(session_id, include_ancestors=True),
            )

        def get_ancestor_display_prefix(self, _sid):
            return []

        def get_messages_as_conversation(self, key, include_ancestors=True, repair_alternation=False, **_kwargs):
            assert key == "session-key"
            assert include_ancestors is True
            return list(history_from_db)

    server._sessions["sid"] = _session(
        agent=None,
        history=[{"role": "user", "content": "stale parent mirror"}],
        _compute_host_active=True,
        _metadata_mirror={
            "model": "host-model",
            "provider": "host-provider",
            "system_prompt": "host system prompt",
            "tools": {"core": ["terminal", "read_file"]},
            "usage": {
                "model": "host-model",
                "input": 100,
                "output": 20,
                "reasoning": 5,
                "prompt": 120,
                "completion": 20,
                "total": 140,
                "calls": 2,
                "context_used": 80,
                "context_max": 1000,
                "context_percent": 8,
                "compressions": 1,
            },
        },
        _metadata_message_count=2,
    )
    monkeypatch.setattr(server, "_SlashWorker", _ExplodingWorker)
    monkeypatch.setattr(server, "_get_db", lambda: _DB())

    def read_conversation(key, request):
        assert key == "session-key"
        assert request.include_lineage is True
        return tuple(ConversationMessage(role=m["role"], content=m["content"], db_persisted=False)
                     for m in history_from_db)

    _route_store(monkeypatch, messages=types.SimpleNamespace(read_conversation=read_conversation))
    monkeypatch.setattr(server, "_load_cfg", lambda: {"dashboard": {"turn_isolation": True}})

    cases = {
        "usage": "140",
        "history": "live question from state db",
        "status": "140",
        "context": "Context usage: 80 / 1,000 tokens",
        "tools": "terminal",
        "help": "/status",
    }

    try:
        for command, expected in cases.items():
            resp = server.handle_request(
                {
                    "id": command,
                    "method": "slash.exec",
                    "params": {"command": command, "session_id": "sid"},
                }
            )
            assert "result" in resp, (command, resp)
            assert expected in resp["result"]["output"]
            assert "stale parent mirror" not in resp["result"]["output"]
            assert "(._.)" not in resp["result"]["output"]
        mirrored_usage = server._sessions["sid"]["_metadata_mirror"]["usage"]
        for estimated in (True, False):
            mirrored_usage["context_estimated"] = estimated
            mirrored_usage["context_source"] = "local_estimate" if estimated else "provider_usage"
            response = server.handle_request({
                "id": "context-provenance", "method": "slash.exec",
                "params": {"command": "context", "session_id": "sid"},
            })
            mark = "~" if estimated else ""
            assert f"Context usage: {mark}80 / 1,000 tokens ({mark}8.0%)" in response["result"]["output"]
    finally:
        server._sessions.pop("sid", None)


def test_prompt_submit_sets_approval_session_key(monkeypatch):
    from approval.gate import get_current_session_key

    captured = {}

    class _Agent:
        def run_conversation(self, prompt, conversation_history=None, stream_callback=None, **_kwargs):
            captured["session_key"] = get_current_session_key(default="")
            return {
                "final_response": "ok",
                "messages": [{"role": "assistant", "content": "ok"}],
            }

    class _ImmediateThread:
        def __init__(self, target=None, daemon=None, **_thread_options):
            self._target = target

        def start(self):
            self._target()

    server._sessions["sid"] = _session(agent=_Agent())
    monkeypatch.setattr(server.threading, "Thread", _ImmediateThread)
    monkeypatch.setattr(server, "_emit", lambda *args, **kwargs: None)
    monkeypatch.setattr(server, "make_stream_renderer", lambda cols: None)
    monkeypatch.setattr(server, "render_message", lambda raw, cols: None)

    resp = server.handle_request(
        {
            "id": "1",
            "method": "prompt.submit",
            "params": {"session_id": "sid", "text": "ping"},
        }
    )

    assert resp["result"]["status"] == "streaming"
    assert captured["session_key"] == "session-key"


def test_prompt_submit_expands_context_refs(monkeypatch):
    captured = {}

    class _Agent:
        model = "test/model"
        base_url = ""
        api_key = ""

        def run_conversation(self, prompt, conversation_history=None, stream_callback=None, **_kwargs):
            captured["prompt"] = prompt
            return {
                "final_response": "ok",
                "messages": [{"role": "assistant", "content": "ok"}],
            }

    class _ImmediateThread:
        def __init__(self, target=None, daemon=None, **_thread_options):
            self._target = target

        def start(self):
            self._target()

    fake_ctx = types.ModuleType("agent.context_references")
    fake_ctx.preprocess_context_references = (
        lambda message, **kwargs: types.SimpleNamespace(
            blocked=False,
            message="expanded prompt",
            warnings=[],
            references=[],
            injected_tokens=0,
        )
    )
    fake_meta = types.ModuleType("agent.model_metadata")
    fake_meta.get_model_context_length = lambda *args, **kwargs: 100000

    server._sessions["sid"] = _session(agent=_Agent())
    monkeypatch.setattr(server.threading, "Thread", _ImmediateThread)
    monkeypatch.setattr(server, "_emit", lambda *args, **kwargs: None)
    monkeypatch.setattr(server, "make_stream_renderer", lambda cols: None)
    monkeypatch.setattr(server, "render_message", lambda raw, cols: None)
    monkeypatch.setitem(sys.modules, "agent.context_references", fake_ctx)
    monkeypatch.setitem(sys.modules, "agent.model_metadata", fake_meta)

    server.handle_request(
        {
            "id": "1",
            "method": "prompt.submit",
            "params": {"session_id": "sid", "text": "@diff"},
        }
    )

    assert captured["prompt"] == "expanded prompt"


@pytest.mark.parametrize("config, expands", [("", True), ("context_references:\n  enabled: false\n", False)],
                         ids=["setting-unset", "disabled"])
def test_prompt_submit_reads_context_refs_setting_of_the_session_profile(monkeypatch, tmp_path, config, expands):
    """The session's own profile decides: its scope is bound before the references are read."""
    from agent import model_metadata
    from tests.waiting import wait_until

    captured = {}

    class _Agent:
        model = "test/model"
        base_url = ""
        api_key = ""

        def run_conversation(self, prompt, conversation_history=None, stream_callback=None, **_kwargs):
            captured["prompt"] = prompt
            return {"final_response": "ok", "messages": [{"role": "assistant", "content": "ok"}]}

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("NOTES-MARKER\n", encoding="utf-8")
    home = tmp_path / "profiles" / "members"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text(config, encoding="utf-8")

    server._sessions["sid"] = _session(agent=_Agent(), profile_home=str(home), cwd=str(workspace))
    monkeypatch.setattr(server, "_emit", lambda *args, **kwargs: None)
    monkeypatch.setattr(server, "make_stream_renderer", lambda cols: None)
    monkeypatch.setattr(server, "render_message", lambda raw, cols: None)
    monkeypatch.setattr(model_metadata, "get_model_context_length", lambda *args, **kwargs: 100000)

    try:
        # Real turn threads: the expansion reads the setting off its event loop.
        server.handle_request(
            {"id": "1", "method": "prompt.submit", "params": {"session_id": "sid", "text": "read @file:notes.txt"}})
        wait_until(lambda: "prompt" in captured, what="the turn's prompt")
    finally:
        server._sessions.pop("sid", None)

    assert "read @file:notes.txt" in captured["prompt"]
    assert ("NOTES-MARKER" in captured["prompt"]) is expands


def test_image_attach_appends_local_image(monkeypatch):
    fake_cli = types.ModuleType("cli")
    fake_cli._IMAGE_EXTENSIONS = {".png"}
    fake_cli._detect_file_drop = lambda raw: {
        "path": Path("/tmp/cat.png"),
        "is_image": True,
        "remainder": "",
    }
    fake_cli._split_path_input = lambda raw: (raw, "")
    fake_cli._resolve_attachment_path = lambda raw: Path("/tmp/cat.png")

    server._sessions["sid"] = _session()
    monkeypatch.setitem(sys.modules, "cli", fake_cli)

    resp = server.handle_request(
        {
            "id": "1",
            "method": "image.attach",
            "params": {"session_id": "sid", "path": "/tmp/cat.png"},
        }
    )

    assert resp["result"]["attached"] is True
    assert resp["result"]["name"] == "cat.png"
    assert len(server._sessions["sid"]["attached_images"]) == 1


def test_image_attach_accepts_unquoted_screenshot_path_with_spaces(monkeypatch):
    screenshot = Path("/tmp/Screenshot 2026-04-21 at 1.04.43 PM.png")
    fake_cli = types.ModuleType("cli")
    fake_cli._IMAGE_EXTENSIONS = {".png"}
    fake_cli._detect_file_drop = lambda raw: {
        "path": screenshot,
        "is_image": True,
        "remainder": "",
    }
    fake_cli._split_path_input = lambda raw: (
        "/tmp/Screenshot",
        "2026-04-21 at 1.04.43 PM.png",
    )
    fake_cli._resolve_attachment_path = lambda raw: None

    server._sessions["sid"] = _session()
    monkeypatch.setitem(sys.modules, "cli", fake_cli)

    resp = server.handle_request(
        {
            "id": "1",
            "method": "image.attach",
            "params": {"session_id": "sid", "path": str(screenshot)},
        }
    )

    assert resp["result"]["attached"] is True
    assert resp["result"]["path"] == str(screenshot)
    assert resp["result"]["remainder"] == ""
    assert len(server._sessions["sid"]["attached_images"]) == 1


def test_file_attach_uploads_remote_file_into_session_workspace(monkeypatch, tmp_path):
    """Remote case: client path doesn't exist on gateway → decode data_url bytes.

    Staged into the session home's ``attachments/`` dir (bind-mounted into
    container backends) rather than the workspace (#76577).
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home = tmp_path / "home"
    fake_cli = types.ModuleType("cli")
    fake_cli._detect_file_drop = lambda raw: None
    fake_cli._split_path_input = lambda raw: (raw, "")
    fake_cli._resolve_attachment_path = lambda raw: None

    server._sessions["sid"] = _session(cwd=str(workspace), profile_home=str(home))
    monkeypatch.setitem(sys.modules, "cli", fake_cli)

    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "file.attach",
                "params": {
                    "session_id": "sid",
                    "path": "/Users/alice/Downloads/report.txt",
                    "name": "report.txt",
                    "data_url": "data:text/plain;base64,aGVsbG8gd29ybGQ=",
                },
            }
        )

        stored = home / "attachments" / "report.txt"
        assert resp["result"]["attached"] is True
        assert resp["result"]["uploaded"] is True
        assert resp["result"]["path"] == str(stored)
        assert resp["result"]["ref_text"] == f"@file:{stored}"
        assert stored.read_text(encoding="utf-8-sig") == "hello world"
    finally:
        server._sessions.pop("sid", None)


def test_file_attach_copies_gateway_visible_file_outside_workspace(monkeypatch, tmp_path):
    """Local case: gateway can see the file but it's outside the workspace → copy in."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    home = tmp_path / "home"
    source = tmp_path / "outside.txt"
    source.write_text("outside workspace", encoding="utf-8")
    fake_cli = types.ModuleType("cli")
    fake_cli._detect_file_drop = lambda raw: None
    fake_cli._split_path_input = lambda raw: (raw, "")
    fake_cli._resolve_attachment_path = lambda raw: source

    server._sessions["sid"] = _session(cwd=str(workspace), profile_home=str(home))
    monkeypatch.setitem(sys.modules, "cli", fake_cli)

    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "file.attach",
                "params": {"session_id": "sid", "path": str(source)},
            }
        )

        stored = home / "attachments" / "outside.txt"
        assert resp["result"]["attached"] is True
        assert resp["result"]["uploaded"] is True
        assert resp["result"]["ref_text"] == f"@file:{stored}"
        assert stored.read_text(encoding="utf-8-sig") == "outside workspace"
    finally:
        server._sessions.pop("sid", None)


def test_file_attach_uses_in_workspace_file_without_copying(monkeypatch, tmp_path):
    """Local case: file already inside the workspace → ref it directly, no copy."""
    workspace = tmp_path / "workspace"
    (workspace / "data").mkdir(parents=True)
    source = workspace / "data" / "exam.csv"
    source.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    fake_cli = types.ModuleType("cli")
    fake_cli._detect_file_drop = lambda raw: None
    fake_cli._split_path_input = lambda raw: (raw, "")
    fake_cli._resolve_attachment_path = lambda raw: source

    server._sessions["sid"] = _session(cwd=str(workspace))
    monkeypatch.setitem(sys.modules, "cli", fake_cli)

    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "file.attach",
                "params": {"session_id": "sid", "path": str(source)},
            }
        )

        assert resp["result"]["attached"] is True
        assert resp["result"]["uploaded"] is False
        assert resp["result"]["ref_text"] == "@file:data/exam.csv"
        # No copy: nothing staged under desktop-attachments or the home
        # attachments dir.
        assert not (workspace / ".hermes" / "desktop-attachments").exists()
        assert not (tmp_path / "home" / "attachments").exists()
    finally:
        server._sessions.pop("sid", None)


def test_file_attach_errors_when_unresolvable_and_no_bytes(monkeypatch, tmp_path):
    """Remote path not on gateway and no data_url → actionable error, not a stage."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    fake_cli = types.ModuleType("cli")
    fake_cli._detect_file_drop = lambda raw: None
    fake_cli._split_path_input = lambda raw: (raw, "")
    fake_cli._resolve_attachment_path = lambda raw: None

    server._sessions["sid"] = _session(cwd=str(workspace))
    monkeypatch.setitem(sys.modules, "cli", fake_cli)

    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "file.attach",
                "params": {"session_id": "sid", "path": "/Users/alice/missing.txt"},
            }
        )

        assert "error" in resp
    finally:
        server._sessions.pop("sid", None)


def test_file_attach_quotes_ref_with_spaces(monkeypatch, tmp_path):
    """Staged names with spaces must be backtick-quoted so the @file: ref parses."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    fake_cli = types.ModuleType("cli")
    fake_cli._detect_file_drop = lambda raw: None
    fake_cli._split_path_input = lambda raw: (raw, "")
    fake_cli._resolve_attachment_path = lambda raw: None

    server._sessions["sid"] = _session(cwd=str(workspace), profile_home=str(tmp_path / "home"))
    monkeypatch.setitem(sys.modules, "cli", fake_cli)

    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "file.attach",
                "params": {
                    "session_id": "sid",
                    "name": "my exam schedule.csv",
                    "data_url": "data:text/csv;base64,YSxiCg==",
                },
            }
        )

        stored = tmp_path / "home" / "attachments" / "my exam schedule.csv"
        assert resp["result"]["attached"] is True
        assert resp["result"]["ref_text"] == f"@file:`{stored}`"
        assert stored.read_text(encoding="utf-8-sig") == "a,b\n"
    finally:
        server._sessions.pop("sid", None)


def test_file_attach_workspace_storage_follows_the_owning_profiles_config(monkeypatch, tmp_path):
    """``attachments.storage: workspace`` is read from the SESSION's profile config.

    Opt-in profiles stage under ``<workspace>/.hermes/attachments`` (inside the
    allowed ref root, #110662); a profile without the opt-in keeps the
    bind-mounted ``<profile home>/attachments`` — one serve process, two homes,
    each session follows its own profile's config.
    """
    workspace_a = tmp_path / "work-a"
    workspace_a.mkdir()
    home_a = tmp_path / "home-a"
    home_a.mkdir()
    (home_a / "config.yaml").write_text("attachments:\n  storage: workspace\n", encoding="utf-8")

    def fake_resolve(raw):
        return None

    fake_cli = types.ModuleType("cli")
    fake_cli._detect_file_drop = lambda raw: None
    fake_cli._split_path_input = lambda raw: (raw, "")
    fake_cli._resolve_attachment_path = fake_resolve
    monkeypatch.setitem(sys.modules, "cli", fake_cli)

    def attach(sid: str, params: dict) -> dict:
        return server.handle_request(
            {"id": "1", "method": "file.attach", "params": {"session_id": sid, **params}}
        )

    try:
        server._sessions["sid-a"] = _session(cwd=str(workspace_a), profile_home=str(home_a))
        resp = attach(
            "sid-a",
            {
                "path": "/Users/alice/Downloads/report.txt",
                "name": "report.txt",
                "data_url": "data:text/plain;base64,aGVsbG8=",
            },
        )

        staged_a = workspace_a / ".hermes" / "attachments" / "report.txt"
        assert resp["result"]["attached"] is True
        assert resp["result"]["path"] == str(staged_a)
        assert staged_a.read_text(encoding="utf-8") == "hello"
        # Workspace staging lands inside the allowed ref root: the ref is
        # workspace-relative, not an absolute out-of-workspace path.
        assert resp["result"]["ref_text"] == "@file:.hermes/attachments/report.txt"
        assert not (home_a / "attachments").exists()

        # Same serve process, second profile WITHOUT the opt-in: staging stays
        # on that profile's hermes-home attachments dir.
        workspace_b = tmp_path / "work-b"
        workspace_b.mkdir()
        home_b = tmp_path / "home-b"
        home_b.mkdir()
        server._sessions["sid-b"] = _session(cwd=str(workspace_b), profile_home=str(home_b))
        resp = attach(
            "sid-b",
            {
                "path": "/Users/alice/Downloads/report.txt",
                "name": "report.txt",
                "data_url": "data:text/plain;base64,aGVsbG8=",
            },
        )

        staged_b = home_b / "attachments" / "report.txt"
        assert resp["result"]["path"] == str(staged_b)
        assert staged_b.read_text(encoding="utf-8") == "hello"
        assert not (workspace_b / ".hermes").exists()
    finally:
        server._sessions.pop("sid-a", None)
        server._sessions.pop("sid-b", None)


def test_file_attach_workspace_storage_falls_back_for_non_local_workspace(monkeypatch, tmp_path):
    """Workspace storage only applies to a workspace on THIS host.

    A session bound to a remote cwd (ssh profile) can't be written from the
    gateway; those attachments keep the bind-mounted ``<profile home>/attachments``
    so container/remote backends still receive them (#76577).
    """
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("attachments:\n  storage: workspace\n", encoding="utf-8")
    remote_cwd = str(tmp_path / "remote-host" / "agent-a")  # does not exist here
    fake_cli = types.ModuleType("cli")
    fake_cli._detect_file_drop = lambda raw: None
    fake_cli._split_path_input = lambda raw: (raw, "")
    fake_cli._resolve_attachment_path = lambda raw: None
    monkeypatch.setitem(sys.modules, "cli", fake_cli)

    server._sessions["sid"] = _session(cwd=remote_cwd, profile_home=str(home))

    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "file.attach",
                "params": {
                    "session_id": "sid",
                    "path": "/Users/alice/Downloads/report.txt",
                    "name": "report.txt",
                    "data_url": "data:text/plain;base64,aGVsbG8=",
                },
            }
        )

        stored = home / "attachments" / "report.txt"
        assert resp["result"]["attached"] is True
        assert resp["result"]["path"] == str(stored)
        assert stored.read_text(encoding="utf-8") == "hello"
    finally:
        server._sessions.pop("sid", None)


@pytest.mark.parametrize("link", [".hermes", ".hermes/attachments"])
def test_file_attach_workspace_storage_stays_inside_the_workspace(monkeypatch, tmp_path, link):
    """A workspace whose ``.hermes`` or ``.hermes/attachments`` is a link leading out of it
    (e.g. a checked-out repository) does not receive the store: the attachment falls back to
    ``<profile home>/attachments`` and nothing is written at the link's target. A link that
    stays inside the workspace keeps the workspace store."""
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("attachments:\n  storage: workspace\n", encoding="utf-8")
    workspace = tmp_path / "work"
    (workspace / ".hermes").mkdir(parents=True)
    elsewhere, inside = tmp_path / "elsewhere", workspace / "kept"
    elsewhere.mkdir()
    inside.mkdir()
    if link == ".hermes":
        (workspace / ".hermes").rmdir()
    fake_cli = types.ModuleType("cli")
    fake_cli._detect_file_drop = lambda raw: None
    fake_cli._split_path_input = lambda raw: (raw, "")
    fake_cli._resolve_attachment_path = lambda raw: None
    monkeypatch.setitem(sys.modules, "cli", fake_cli)

    def attach() -> dict:
        return server.handle_request({"id": "1", "method": "file.attach", "params": {
            "session_id": "sid", "path": "/Users/alice/Downloads/report.txt", "name": "report.txt",
            "data_url": "data:text/plain;base64,aGVsbG8="}})

    server._sessions["sid"] = _session(cwd=str(workspace), profile_home=str(home))
    try:
        (workspace / link).symlink_to(elsewhere, target_is_directory=True)
        resp = attach()
        stored = home / "attachments" / "report.txt"
        assert resp["result"]["path"] == str(stored)
        assert stored.read_text(encoding="utf-8") == "hello"
        assert list(elsewhere.iterdir()) == []

        (workspace / link).unlink()
        (workspace / link).symlink_to(inside, target_is_directory=True)
        resp = attach()
        assert resp["result"]["path"] == str(inside / ("attachments" if link == ".hermes" else "") / "report.txt")
    finally:
        server._sessions.pop("sid", None)


def test_commands_catalog_surfaces_quick_commands(monkeypatch):
    monkeypatch.setattr(
        server,
        "_load_cfg",
        lambda: {
            "quick_commands": {
                "build": {"type": "exec", "command": "npm run build"},
                "git": {"type": "alias", "target": "/shell git"},
                "notes": {
                    "type": "exec",
                    "command": "cat NOTES.md",
                    "description": "Open design notes",
                },
            }
        },
    )

    resp = server.handle_request(
        {"id": "1", "method": "commands.catalog", "params": {}}
    )

    pairs = dict(resp["result"]["pairs"])
    assert "npm run build" in pairs["/build"]
    assert pairs["/git"].startswith("alias →")
    assert pairs["/notes"] == "Open design notes"

    user_cat = next(
        c for c in resp["result"]["categories"] if c["name"] == "User commands"
    )
    user_pairs = dict(user_cat["pairs"])
    assert set(user_pairs) == {"/build", "/git", "/notes"}

    assert resp["result"]["canon"]["/build"] == "/build"
    assert resp["result"]["canon"]["/notes"] == "/notes"


def test_commands_catalog_ranks_skill_commands_by_recorded_usage(monkeypatch):
    """Skill entries carry the usage + origin the `/` menu ranks on.

    Without it the menu is alphabetical, so a bundled skill the user has never
    opened outranks the one they invoke daily.
    """
    monkeypatch.setattr(
        "tui_gateway.command_discovery._skill_usage_lookup",
        lambda: (
            lambda name: {"research": 60, "work": 172}.get(name, 0),
            lambda name: "bundled" if name == "research-paper-writing" else "local",
        ),
    )
    monkeypatch.setattr(
        "agent.skill_commands.scan_skill_commands",
        lambda: {
            "/research": {"name": "research", "description": "Look it up"},
            "/research-paper-writing": {
                "name": "research-paper-writing",
                "description": "Write a paper",
            },
            "/work": {"name": "work", "description": "Fresh worktree"},
        },
    )

    resp = server.handle_request(
        {"id": "1", "method": "commands.catalog", "params": {}}
    )

    skills = resp["result"]["skills"]
    assert skills["/work"] == {"usage": 172, "origin": "local"}
    assert skills["/research"] == {"usage": 60, "origin": "local"}
    assert skills["/research-paper-writing"] == {"usage": 0, "origin": "bundled"}

    # Every advertised skill command is rankable — a missing entry silently
    # sorts that skill to the bottom of the menu.
    advertised = {name for name, _ in resp["result"]["pairs"]}
    assert set(skills) <= advertised
    assert resp["result"]["skill_count"] == len(skills)


def test_commands_catalog_survives_an_unreadable_usage_sidecar(monkeypatch):
    """A broken/absent .usage.json degrades to no ranking, never a broken menu."""
    monkeypatch.setattr(
        "tools.skill_usage.load_usage",
        lambda: (_ for _ in ()).throw(OSError("sidecar is gone")),
    )

    resp = server.handle_request(
        {"id": "1", "method": "commands.catalog", "params": {}}
    )

    assert "error" not in resp
    assert all(
        entry == {"usage": 0, "origin": "local"}
        for entry in resp["result"]["skills"].values()
    )


def test_commands_catalog_has_no_duplicate_or_alias_colliding_names():
    """No command may be advertised twice, and no advertised command may
    shadow an alias of a different command (e.g. the historical /compact
    collision where the registry aliased compact -> compress while the TUI
    also registered its own /compact display toggle; see #57133)."""
    resp = server.handle_request(
        {"id": "1", "method": "commands.catalog", "params": {}}
    )

    names = [name for name, _ in resp["result"]["pairs"]]
    dupes = {n for n in names if names.count(n) > 1}
    assert not dupes, f"duplicate commands advertised in catalog: {sorted(dupes)}"

    canon = resp["result"]["canon"]
    colliding = {
        name
        for name in names
        if canon.get(name.lower(), name) != name
    }
    assert not colliding, (
        f"catalog commands shadow aliases of other commands: {sorted(colliding)}"
    )


def test_commands_catalog_filters_gateway_only_commands_and_keeps_status_visible():
    resp = server.handle_request(
        {"id": "1", "method": "commands.catalog", "params": {}}
    )

    pairs = dict(resp["result"]["pairs"])
    canon = resp["result"]["canon"]

    assert "/status" in pairs
    assert canon["/status"] == "/status"
    assert "/approvals" in pairs

    assert "/topic" not in pairs
    assert "/approve" not in pairs
    assert "/deny" not in pairs
    assert "/sethome" not in pairs

    assert "/update" in pairs
    assert canon["/update"] == "/update"

    assert "/topic" not in canon
    assert "/approve" not in canon
    assert "/deny" not in canon
    assert "/set-home" not in canon


def test_commands_catalog_includes_desktop_meta_without_skills():
    resp = server.handle_request(
        {"id": "1", "method": "commands.catalog", "params": {}}
    )

    commands = resp["result"]["commands"]
    assert commands["/compact"]["argument_mode"] == commands["/compress"]["argument_mode"]

    for skill in resp["result"]["skills"]:
        assert skill not in commands


def test_commands_catalog_includes_plugin_commands(monkeypatch):
    monkeypatch.setattr(
        "hermes_cli.plugins.get_plugin_commands",
        lambda: {
            "lcm": {
                "description": "Latent consistency",
                "args_hint": "<prompt>",
                "argument_mode": "text",
            }
        },
    )

    resp = server.handle_request(
        {"id": "1", "method": "commands.catalog", "params": {}}
    )

    assert resp["result"]["commands"]["/lcm"] == {
        "argument_mode": "text",
        "desktop": None,
    }
    pairs = dict(resp["result"]["pairs"])
    assert "/lcm" in pairs
    plugin_cat = next(
        c for c in resp["result"]["categories"] if c["name"] == "Plugin commands"
    )
    assert "/lcm" in dict(plugin_cat["pairs"])


def test_plugin_slash_command_runs_under_the_session_env(monkeypatch):
    # TUI/Desktop sibling of #108698: command.dispatch and slash.exec ran plugin handlers on the RPC
    # thread with no HERMES_SESSION_* binding, so a handler reading get_session_env() saw "" (or the
    # launch process's inherited values) instead of the session it was invoked from.
    from gateway.session_context import get_session_env

    seen = {}

    def handler(arg):
        seen["key"] = get_session_env("HERMES_SESSION_KEY")
        return f"ok:{arg}"

    monkeypatch.setattr("hermes_cli.plugins.get_plugin_command_handler",
                        lambda name: handler if name == "whoami" else None)
    monkeypatch.setattr(server, "_sessions", {"sid-p": {"session_key": "agent:tui:key-p", "cwd": ""}})

    res = server._methods["command.dispatch"]("d", {"name": "whoami", "arg": "x", "session_id": "sid-p"})

    assert res["result"] == {"type": "plugin", "output": "ok:x"}
    assert seen["key"] == "agent:tui:key-p"
    # Nothing leaks past the RPC.
    assert get_session_env("HERMES_SESSION_KEY") in ("", None)


def test_session_status_reads_live_gateway_agent(monkeypatch):
    agent = types.SimpleNamespace(
        model="live-model",
        provider="live-provider",
        session_total_tokens=1234,
    )
    server._sessions["sid"] = _session(agent=agent, running=True)

    class _DB(_HandleRepositories):
        def get(self, key):
            assert key == "session-key"
            return _stored({
                "title": "Live TUI",
                "started_at": 1_700_000_000,
                "updated_at": 1_700_000_060,
            })

    monkeypatch.setattr(server, "_get_db", lambda: _DB())
    _fakes_are_handles(monkeypatch, _DB)
    try:
        resp = server.handle_request(
            {"id": "1", "method": "session.status", "params": {"session_id": "sid"}}
        )
    finally:
        server._sessions.pop("sid", None)

    out = resp["result"]["output"]
    for value in ("session-key", "Live TUI", "live-model", "live-provider", "1,234"):
        assert value in out


def test_session_status_reads_live_compute_host_metadata(monkeypatch):
    agent = types.SimpleNamespace(
        model="stale-gateway-model",
        provider="stale-gateway-provider",
    )
    server._sessions["sid"] = _session(
        agent=agent,
        _compute_host_active=True,
        _metadata_mirror={
            "model": "live-host-model",
            "provider": "live-host-provider",
        },
    )
    monkeypatch.setattr(server, "_get_db", lambda: None)

    try:
        resp = server.handle_request(
            {"id": "1", "method": "session.status", "params": {"session_id": "sid"}}
        )
    finally:
        server._sessions.pop("sid", None)

    assert "Model: live-host-model (live-host-provider)" in resp["result"]["output"]


def test_session_status_falls_back_to_agent_before_first_host_frame(monkeypatch):
    agent = types.SimpleNamespace(model="live-model", provider="live-provider")
    server._sessions["sid"] = _session(agent=agent, _compute_host_active=True)
    monkeypatch.setattr(server, "_get_db", lambda: None)

    try:
        resp = server.handle_request(
            {"id": "1", "method": "session.status", "params": {"session_id": "sid"}}
        )
    finally:
        server._sessions.pop("sid", None)

    assert "Model: live-model (live-provider)" in resp["result"]["output"]


def test_skills_reload_runs_in_gateway_process(monkeypatch):
    from agent import skill_commands

    called = {}
    monkeypatch.setattr(
        skill_commands,
        "reload_skills",
        lambda: called.setdefault(
            "result",
            {
                "added": [{"name": "new-skill", "description": "demo"}],
                "removed": [],
                "total": 42,
            },
        ),
    )

    resp = server.handle_request({"id": "1", "method": "skills.reload", "params": {}})

    assert "new-skill" in resp["result"]["output"]


def test_snapshot_restore_is_blocked_from_tui_worker():
    server._sessions["sid"] = _session()
    try:
        worker_resp = server.handle_request(
            {
                "id": "1",
                "method": "slash.exec",
                "params": {"command": "backup snapshot restore latest", "session_id": "sid"},
            }
        )
        dispatch_resp = server.handle_request(
            {
                "id": "2",
                "method": "command.dispatch",
                "params": {
                    "arg": "snapshot restore latest",
                    "name": "backup",
                    "session_id": "sid",
                },
            }
        )
    finally:
        server._sessions.pop("sid", None)

    assert worker_resp["error"]["code"] == 4018
    assert (
        "snapshot restore mutates live config/state" in worker_resp["error"]["message"]
    )
    assert dispatch_resp["result"]["type"] == "exec"
    assert (
        "/backup snapshot restore is blocked in the TUI" in dispatch_resp["result"]["output"]
    )


def test_command_dispatch_exec_nonzero_surfaces_error(monkeypatch):
    monkeypatch.setattr(
        server,
        "_load_cfg",
        lambda: {"quick_commands": {"boom": {"type": "exec", "command": "boom"}}},
    )
    monkeypatch.setattr(
        server.subprocess,
        "run",
        lambda *args, **kwargs: types.SimpleNamespace(
            returncode=1, stdout="", stderr="failed"
        ),
    )

    resp = server.handle_request(
        {"id": "1", "method": "command.dispatch", "params": {"name": "boom"}}
    )

    assert "error" in resp
    assert "failed" in resp["error"]["message"]


def test_input_detect_drop_path_with_spaces(tmp_path):
    """input.detect_drop correctly handles image paths containing spaces."""
    # Create a minimal PNG file with a space in its name
    img = tmp_path / "screenshot with spaces.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")  # valid PNG header

    server._sessions["sid"] = _session()

    resp = server.handle_request(
        {
            "id": "2",
            "method": "input.detect_drop",
            "params": {"session_id": "sid", "text": str(img)},
        }
    )

    assert resp["result"]["matched"] is True
    assert resp["result"]["is_image"] is True
    assert resp["result"]["path"] == str(img)
    assert resp["result"]["text"] == f"[User attached image: {img.name}]"
    # Verify attachment was recorded in the session
    assert len(server._sessions["sid"]["attached_images"]) == 1
    assert server._sessions["sid"]["attached_images"][0] == str(img)


def test_input_detect_drop_path_with_spaces_and_remainder(tmp_path):
    """input.detect_drop splits remainder when path contains spaces."""
    img = tmp_path / "photo with space.jpg"
    img.write_bytes(b"\xff\xd8\xff" + b"fakejpeg")  # minimal-ish JPEG header

    server._sessions["sid"] = _session()

    user_input = f"{img} describe this image"
    resp = server.handle_request(
        {
            "id": "3",
            "method": "input.detect_drop",
            "params": {"session_id": "sid", "text": user_input},
        }
    )

    assert resp["result"]["matched"] is True
    assert resp["result"]["is_image"] is True
    assert resp["result"]["path"] == str(img)
    # Remainder becomes the text sent to the model
    assert resp["result"]["text"] == "describe this image"
    assert server._sessions["sid"]["attached_images"][0] == str(img)


def test_rollback_restore_resolves_number_and_file_path():
    calls = {}

    class _Mgr:
        enabled = True
        unsupported_backend_reason = staticmethod(lambda task_id="default": None)

        def list_checkpoints(self, cwd):
            return [{"hash": "aaa111"}, {"hash": "bbb222"}]

        def restore(self, cwd, target, file_path=None, safe=False):
            calls["args"] = (cwd, target, file_path)
            return {"success": True, "message": "done"}

    server._sessions["sid"] = _session(
        agent=types.SimpleNamespace(_checkpoint_mgr=_Mgr()), history=[]
    )
    resp = server.handle_request(
        {
            "id": "1",
            "method": "rollback.restore",
            "params": {"session_id": "sid", "hash": "2", "file_path": "src/app.tsx"},
        }
    )

    assert resp["result"]["success"] is True
    assert calls["args"][1] == "bbb222"
    assert calls["args"][2] == "src/app.tsx"


def test_rollback_list_carries_checkpoint_reason_as_message():
    reason = "before write_file: a.py [nested git repos not captured: tool]"

    class _Mgr:
        enabled = True

        def list_checkpoints(self, cwd):
            return [{"hash": "aaa111", "short_hash": "aaa", "timestamp": "2026-09-29T10:00:00+00:00",
                     "reason": reason, "files_changed": 1}]

    server._sessions["sid"] = _session(
        agent=types.SimpleNamespace(_checkpoint_mgr=_Mgr()), history=[]
    )
    resp = server.handle_request(
        {"id": "1", "method": "rollback.list", "params": {"session_id": "sid"}}
    )

    row = resp["result"]["checkpoints"][0]
    assert row["hash"] == "aaa111"
    assert row["message"] == reason


def test_rollback_restore_truncates_from_real_user_turn_not_marker(monkeypatch):
    """rollback.restore must truncate from the last *real* user turn,
    not a display_kind timeline marker (same bug class as /undo).
    """
    from pathlib import Path as _Path

    class _Mgr:
        enabled = True
        unsupported_backend_reason = staticmethod(lambda task_id="default": None)

        def list_checkpoints(self, cwd):
            return [{"hash": "abc123"}]

        def restore(self, cwd, target, file_path=None, safe=False):
            return {"success": True, "message": "restored"}

    history = [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second question"},
        {"role": "assistant", "content": "second answer"},
        {
            "role": "user",
            "content": "background agent finished",
            "display_kind": "async_delegation_complete",
        },
    ]
    server._sessions["sid"] = _session(
        agent=types.SimpleNamespace(_checkpoint_mgr=_Mgr()),
        history=list(history),
        session_key="",
    )
    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "rollback.restore",
                "params": {"session_id": "sid", "hash": "abc123"},
            }
        )

        assert resp["result"]["success"] is True
        assert resp["result"]["history_removed"] == 3  # q2 + a2 + marker
        # Only first exchange remains
        remaining = server._sessions["sid"]["history"]
        assert [m["content"] for m in remaining] == ["first question", "first answer"]
    finally:
        server._sessions.pop("sid", None)


def test_rollback_restore_skips_legacy_compaction_handoff(monkeypatch):
    """rollback.restore must not truncate from a legacy standalone compaction
    handoff — a durable role=user row persisted pre-#80622 with NO
    display_kind. Same bug class as the display_kind marker above, caught
    only by the is_user_originated_turn predicate.
    """
    from agent.context_compressor import (
        COMPRESSED_SUMMARY_METADATA_KEY,
        HISTORICAL_TASK_HEADING,
        SUMMARY_PREFIX,
        _SUMMARY_END_MARKER,
    )

    class _Mgr:
        enabled = True
        unsupported_backend_reason = staticmethod(lambda task_id="default": None)

        def list_checkpoints(self, cwd):
            return [{"hash": "abc123"}]

        def restore(self, cwd, target, file_path=None, safe=False):
            return {"success": True, "message": "restored"}

    handoff = {
        "role": "user",
        "content": (
            f"{SUMMARY_PREFIX}\n{HISTORICAL_TASK_HEADING}\n"
            f"User asked: 'old task'\n\n{_SUMMARY_END_MARKER}"
        ),
        COMPRESSED_SUMMARY_METADATA_KEY: True,
        # NOTE: no display_kind — the legacy-persistence shape (#80622).
    }
    history = [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second question"},
        {"role": "assistant", "content": "second answer"},
        handoff,
    ]
    server._sessions["sid"] = _session(
        agent=types.SimpleNamespace(_checkpoint_mgr=_Mgr()),
        history=list(history),
        session_key="",
    )
    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "rollback.restore",
                "params": {"session_id": "sid", "hash": "abc123"},
            }
        )

        assert resp["result"]["success"] is True
        # Truncation lands on "second question", not the handoff row.
        assert resp["result"]["history_removed"] == 3  # q2 + a2 + handoff
        remaining = server._sessions["sid"]["history"]
        assert [m["content"] for m in remaining] == ["first question", "first answer"]
    finally:
        server._sessions.pop("sid", None)


def test_rollback_restore_preserves_composite_carrier_scaffold(monkeypatch, tmp_path):
    """A checkpoint restore drops the live ask but keeps compacted context."""
    from agent.context_compressor import (
        HISTORICAL_TASK_HEADING,
        SUMMARY_PREFIX,
        _SUMMARY_END_MARKER,
    )

    class _Mgr:
        enabled = True
        unsupported_backend_reason = staticmethod(lambda task_id="default": None)

        def list_checkpoints(self, cwd):
            return [{"hash": "abc123"}]

        def restore(self, cwd, target, file_path=None, safe=False):
            return {"success": True, "message": "restored"}

    carrier = {
        "role": "user",
        "content": (
            f"{SUMMARY_PREFIX}\n{HISTORICAL_TASK_HEADING}\nold task\n\n"
            f"{_SUMMARY_END_MARKER}\n\nREAL ASK"
        ),
    }
    db = storage_handle(tmp_path)
    seed_session(db, "rollback-carrier", "tui")
    seed_messages(db, "rollback-carrier", {"role": "user", "content": carrier["content"]},
                  {"role": "assistant", "content": "answer"})
    durable = conversation(db, "rollback-carrier")
    agent = types.SimpleNamespace(
        _checkpoint_mgr=_Mgr(),
        _session_messages=list(durable),
        _last_flushed_db_idx=len(durable),
        _db_flush_scan_prefix=list(durable),
    )
    server._sessions["sid"] = _session(
        agent=agent,
        history=list(durable),
        session_key="rollback-carrier",
    )
    monkeypatch.setattr(server, "_get_db", lambda: db)
    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "rollback.restore",
                "params": {"session_id": "sid", "hash": "abc123"},
            }
        )

        assert "result" in resp, resp
        assert resp["result"]["success"] is True
        assert resp["result"]["history_removed"] == 2
        remaining = server._sessions["sid"]["history"]
        assert len(remaining) == 1
        assert remaining[0]["display_kind"] == "hidden"
        assert SUMMARY_PREFIX in remaining[0]["content"]
        assert "REAL ASK" not in remaining[0]["content"]
        cold = conversation(
            db, "rollback-carrier", ConversationRequest(include_row_ids=True)
        )
        assert len(cold) == 1
        assert cold[0]["content"] == remaining[0]["content"]
        assert cold[0]["display_kind"] == "hidden"
        assert cold[0]["_row_id"] == remaining[0]["_row_id"]
        assert agent._session_messages == remaining
        assert agent._last_flushed_db_idx == 1
        assert agent._db_flush_scan_prefix == remaining
        inactive = conversation(
            db, "rollback-carrier", ConversationRequest(view=TranscriptView.ALL)
        )
        assert any("REAL ASK" in str(message.get("content")) for message in inactive)
        assert any(message.get("content") == "answer" for message in inactive)
    finally:
        server._sessions.pop("sid", None)
        db.close()


def test_session_steer_calls_agent_steer_when_agent_supports_it():
    """The TUI RPC method must call agent.steer(text) and return a
    queued status without touching interrupt state.
    """
    calls = {}

    class _Agent:
        def steer(self, text):
            calls["steer_text"] = text
            return True

        def interrupt(self, *args, **kwargs):
            calls["interrupt_called"] = True

    server._sessions["sid"] = _session(agent=_Agent(), running=True)
    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "session.steer",
                "params": {"session_id": "sid", "text": "also check auth.log"},
            }
        )
    finally:
        server._sessions.pop("sid", None)

    assert "result" in resp, resp
    assert resp["result"]["status"] == "queued"
    assert resp["result"]["text"] == "also check auth.log"
    assert calls["steer_text"] == "also check auth.log"
    assert "interrupt_called" not in calls  # must NOT interrupt


class _RecordingSteerAgent:
    def __init__(self):
        self.steered = []

    def steer(self, text):
        self.steered.append(text)
        return True


def test_session_steer_on_idle_session_is_rejected_not_parked():
    """#64578: with no live turn a steer has no tool call to ride. Accepting it parked the text in
    the agent's pending-steer slot, where the next turn's pre-API drain spliced it after an OLD tool
    row. It must come back 'rejected' (clients then send it as a normal prompt) and never reach
    agent.steer()."""
    agent = _RecordingSteerAgent()
    server._sessions["sid"] = _session(agent=agent, running=False)
    try:
        resp = server.handle_request(
            {"id": "1", "method": "session.steer", "params": {"session_id": "sid", "text": "check the logs"}}
        )
    finally:
        server._sessions.pop("sid", None)

    assert resp["result"]["status"] == "rejected", resp
    assert agent.steered == []


def test_steer_slash_on_idle_session_sends_as_next_turn():
    """#64578: idle `/steer <text>` via command.dispatch must go out as a normal next-turn message
    with a notice saying so, not claim "Steer queued" while stashing the text on the agent."""
    agent = _RecordingSteerAgent()
    server._sessions["sid"] = _session(agent=agent, running=False)
    try:
        res = server._methods["command.dispatch"](
            "1", {"name": "steer", "arg": "check the logs", "session_id": "sid"})
    finally:
        server._sessions.pop("sid", None)

    result = res["result"]
    assert result["type"] == "send"
    assert result["message"] == "check the logs"
    assert result.get("notice")
    assert agent.steered == []


def test_steer_slash_during_live_turn_still_steers():
    agent = _RecordingSteerAgent()
    server._sessions["sid"] = _session(agent=agent, running=True)
    try:
        res = server._methods["command.dispatch"](
            "1", {"name": "steer", "arg": "check the logs", "session_id": "sid"})
    finally:
        server._sessions.pop("sid", None)

    assert res["result"]["type"] == "exec"
    assert agent.steered == ["check the logs"]


def test_session_steer_rejects_empty_text():
    server._sessions["sid"] = _session(
        agent=types.SimpleNamespace(steer=lambda t: True)
    )
    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "session.steer",
                "params": {"session_id": "sid", "text": "   "},
            }
        )
    finally:
        server._sessions.pop("sid", None)

    assert "error" in resp, resp
    assert resp["error"]["code"] == 4002


def test_session_steer_errors_when_agent_has_no_steer_method():
    server._sessions["sid"] = _session(agent=types.SimpleNamespace())  # no steer()
    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "session.steer",
                "params": {"session_id": "sid", "text": "hi"},
            }
        )
    finally:
        server._sessions.pop("sid", None)

    assert "error" in resp, resp
    assert resp["error"]["code"] == 4010


def test_session_redirect_calls_capable_core_agent(monkeypatch):
    calls = []
    agent = types.SimpleNamespace(
        _supports_active_turn_redirect=True,
        redirect=lambda text: calls.append(text) or True,
    )
    session = _session(agent=agent)
    session["inflight_turn"] = {"user": "original request", "assistant": "partial reply"}
    server._sessions["sid"] = session
    try:
        before = session.get("last_active")
        resp = server.handle_request(
            {
                "id": "1",
                "method": "session.redirect",
                "params": {"session_id": "sid", "text": "use Postgres"},
            }
        )
    finally:
        server._sessions.pop("sid", None)

    assert resp["result"] == {
        "status": "redirected",
        "text": "use Postgres",
    }
    assert calls == ["use Postgres"]
    # The correction is recorded alongside the prompt that started the turn,
    # never over it — resume must be able to rebuild both bubbles.
    assert session["inflight_turn"]["user"] == "original request"
    assert session["inflight_turn"]["corrections"] == ["use Postgres"]
    assert session.get("last_active") is not None
    assert before is None or session["last_active"] >= before


def test_session_redirect_rpc_drops_queued_duplicate_of_inflight_user():
    """#84417: Desktop ``session.redirect`` must purge stale self-duplicates.

    Production path: renderer steers via ``session.redirect`` (not
    ``prompt.submit``). A self-copy of the live original user text already in
    the server queue must not survive a successful redirect — otherwise
    post-turn ``_drain_queued_prompt`` restarts prompt P after Q is handled.
    Unrelated next-turn envelopes stay.
    """
    original = "deepseek released a new flash model — I changed all settings to flash"
    agent = types.SimpleNamespace(
        _supports_active_turn_redirect=True,
        redirect=lambda text: True,
    )
    session = _session(agent=agent, running=True)
    session["inflight_turn"] = {
        "user": original,
        "assistant": "partial",
        "streaming": True,
        "error": "",
    }
    session["queued_prompt"] = {"text": original, "transport": "ws-1"}
    session["queued_prompts"] = [
        {"text": original, "transport": "ws-1"},
        {"text": "unrelated later task", "transport": "ws-1"},
    ]
    server._sessions["sid"] = session
    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "session.redirect",
                "params": {
                    "session_id": "sid",
                    "text": "what about the pricing instead?",
                },
            }
        )
    finally:
        server._sessions.pop("sid", None)

    assert resp["result"]["status"] == "redirected"
    assert session["inflight_turn"]["user"] == original
    assert session["inflight_turn"]["corrections"] == [
        "what about the pricing instead?"
    ]
    # Self-duplicates of the live original are gone; legitimate follow-up kept.
    assert session.get("queued_prompt") == {
        "text": "unrelated later task",
        "transport": "ws-1",
    }
    assert not session.get("queued_prompts")


def test_session_redirect_build_window_scrubs_stale_p_when_queuing_q():
    """#84417: build-window queue of Q must not leave P ahead of Q."""
    original = "live original P"
    session = _session(running=True)
    session["agent"] = None  # async agent build window
    session["inflight_turn"] = {
        "user": original,
        "assistant": "",
        "streaming": True,
        "error": "",
    }
    session["queued_prompt"] = {"text": original, "transport": "ws-1"}
    server._sessions["sid"] = session
    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "session.redirect",
                "params": {"session_id": "sid", "text": "correction Q"},
            }
        )
    finally:
        server._sessions.pop("sid", None)

    assert resp["result"] == {"status": "queued", "text": "correction Q"}
    assert session["queued_prompt"]["text"] == "correction Q"
    assert not session.get("queued_prompts")


def test_session_redirect_records_correction_without_erasing_prompt():
    """A redirect must not overwrite the turn's original user text.

    The inflight snapshot is the only thing session.resume can replay, so
    overwriting ``user`` erased the prompt that started the turn and the
    client repainted the thread with the user's message missing.
    """
    session = {}
    server._start_inflight_turn(session, "remove the session counts")
    server._append_inflight_delta(session, "Moving.")
    server._record_inflight_correction(session, "hurry up")
    server._record_inflight_correction(session, "and the worktree ones")

    snapshot = server._inflight_snapshot(session)
    assert snapshot is not None

    assert snapshot["user"] == "remove the session counts"
    assert snapshot["corrections"] == ["hurry up", "and the worktree ones"]


def test_inflight_snapshot_carries_arrival_order_offsets():
    """Each correction records how much assistant text had already streamed.

    Resuming clients rebuild ARRIVAL order from these boundaries: the
    correction bubble lands after the output the user had already seen and
    before the output it redirected (#73793), instead of above the whole
    reply.
    """
    session = {}
    server._start_inflight_turn(session, "remove the session counts")
    server._append_inflight_delta(session, "Moving.")
    server._record_inflight_correction(session, "hurry up")
    server._append_inflight_delta(session, "Still.")
    server._record_inflight_correction(session, "and the worktree ones")
    server._append_inflight_delta(session, "Done soon.")

    snapshot = server._inflight_snapshot(session)
    assert snapshot is not None

    assert snapshot["corrections"] == ["hurry up", "and the worktree ones"]
    assert snapshot["correction_offsets"] == [len("Moving."), len("Moving.Still.")]


def test_turn_admission_carries_synthetic_display_metadata_into_inflight_snapshot(monkeypatch):
    """A reconnect must retain the typed synthetic user bubble (#112144)."""
    monkeypatch.setattr(server, "_ensure_active_session_slot", lambda *_args: None)
    agent = Mock()
    session = {"agent": agent, "attached_images": [], "history_lock": threading.RLock()}
    display_metadata = {"display_text": "Finished syncing the workspace"}

    assert server._admit_prompt_turn(
        "sid", session, "process completed", None, None, "process_complete", display_metadata,
    ) == ([], agent)

    snapshot = server._inflight_snapshot(session)

    assert snapshot is not None
    assert snapshot["display_kind"] == "process_complete"
    assert snapshot["display_metadata"] == {"display_text": "Finished syncing the workspace"}


def test_inflight_snapshot_omits_offsets_when_not_fully_recorded():
    """A pre-upgrade in-memory turn may carry corrections without offsets.

    The parallel list is only sent when every correction has one, so clients
    can trust the pairing and older snapshots degrade to the no-offset path.
    """
    session = {}
    server._start_inflight_turn(session, "prompt")
    turn = session["inflight_turn"]
    turn["corrections"] = ["legacy correction"]

    snapshot = server._inflight_snapshot(session)
    assert snapshot is not None

    assert snapshot["corrections"] == ["legacy correction"]
    assert "correction_offsets" not in snapshot


def test_inflight_snapshot_omits_corrections_when_none_recorded():
    session = {}
    server._start_inflight_turn(session, "just the prompt")

    snapshot = server._inflight_snapshot(session)
    assert snapshot is not None
    assert "corrections" not in snapshot


def test_new_turn_does_not_inherit_prior_turn_corrections():
    session = {}
    server._start_inflight_turn(session, "first prompt")
    server._record_inflight_correction(session, "first correction")
    server._start_inflight_turn(session, "second prompt")

    snapshot = server._inflight_snapshot(session)
    assert snapshot is not None

    assert snapshot["user"] == "second prompt"
    assert "corrections" not in snapshot


def test_session_redirect_queues_during_agent_build_window(monkeypatch):
    # A fresh turn flips running=True and builds the agent asynchronously, so
    # session["agent"] is briefly None. A correction landing here must queue
    # (lossless, reaches the model next turn), not hard-reject as unsupported.
    session = _session(running=True)
    session["agent"] = None
    server._sessions["sid"] = session
    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "session.redirect",
                "params": {"session_id": "sid", "text": "wait, use SQLite"},
            }
        )
    finally:
        server._sessions.pop("sid", None)

    assert resp["result"] == {"status": "queued", "text": "wait, use SQLite"}
    assert session["queued_prompt"]["text"] == "wait, use SQLite"


def test_session_redirect_rejects_when_idle_without_agent(monkeypatch):
    # No live turn and no agent: nothing to redirect, and we must not queue a
    # phantom turn — keep the explicit unsupported rejection.
    session = _session(running=False)
    session["agent"] = None
    server._sessions["sid"] = session
    try:
        resp = server.handle_request(
            {
                "id": "1",
                "method": "session.redirect",
                "params": {"session_id": "sid", "text": "hi"},
            }
        )
    finally:
        server._sessions.pop("sid", None)

    assert resp["error"]["code"] == 4010
    assert session.get("queued_prompt") is None


def test_session_info_includes_session_title(monkeypatch):
    class _FakeDB:
        pass

    class _FakeSessions:
        def get_title(self, key):
            assert key == "session-key"
            return "Dashboard title"

    persistence = types.SimpleNamespace(sessions=_FakeSessions())
    monkeypatch.setattr(server, "_get_db", lambda: _FakeDB())
    monkeypatch.setattr(
        server, "_persistence_for", lambda db: contextlib.nullcontext(persistence if isinstance(db, _FakeDB) else None))

    info = server._session_info(
        types.SimpleNamespace(tools=[], model="test/model", provider="openai-codex"),
        {"session_key": "session-key", "history": []},
    )

    assert info["title"] == "Dashboard title"


def test_session_info_reports_pending_model_switch(monkeypatch):
    """A model queued mid-turn shows as the session's model in session.info, so
    the end-of-turn settle doesn't blip the UI back to the still-live old model
    before the switch applies at the next turn start."""
    agent = types.SimpleNamespace(tools=[], model="old/model", provider="openai")
    session = {
        "session_key": "",
        "history": [],
        "pending_model_switch": {
            "raw": "new/model --provider anthropic",
            "display_model": "new/model",
            "display_provider": "anthropic",
        },
    }

    info = server._session_info(agent, session)
    assert info["model"] == "new/model"
    assert info["provider"] == "anthropic"

    # With nothing queued the live agent model wins, as before.
    session.pop("pending_model_switch")
    assert server._session_info(agent, session)["model"] == "old/model"


def test_session_info_includes_turn_started_at():
    agent = types.SimpleNamespace(tools=[], model="", provider="")
    session = {
        "history": [],
        "inflight_turn": {"started_at": 1_700_000_123.5},
        "running": True,
    }

    assert server._session_info(agent, session)["turn_started_at"] == 1_700_000_123.5

    session["inflight_turn"] = None
    session["running"] = False
    assert server._session_info(agent, session)["turn_started_at"] is None
