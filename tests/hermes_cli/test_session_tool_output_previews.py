"""Behavior contracts for opt-in SQL tool-output previews and on-demand full fetch (HADESK-352)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient as AioTestClient
from aiohttp.test_utils import TestServer as AioTestServer
from fastapi import FastAPI
from fastapi.testclient import TestClient

from gateway.config import PlatformConfig
from gateway.drain_control import RESTART_WAIT_REASON, restart_wait_read
from gateway.platforms.api_server import APIServerAdapter
from hermes_constants import get_hermes_home
from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_session


def _append_batch(store, session_id, messages):
    store.messages.append_batch(session_id, [NewMessage.from_live(m) for m in messages])


def _write_sql(store, sql, params=()):
    raw_holder(store)._execute_write(lambda conn: conn.execute(sql, params))


@pytest.fixture
def preview_client(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli.web_routers.sessions import manage_router

    app = FastAPI()
    app.include_router(manage_router)
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, "preview-sess", "desktop")
        with TestClient(app) as client:
            yield db, client, home


def test_default_messages_read_omits_truncation_for_older_clients(preview_client):
    """Omitting tool_preview_chars preserves full tool outputs and adds no truncation keys."""
    db, client, _ = preview_client
    big_output = "line\n" * 4000
    payload = json.dumps({"output": big_output, "exit_code": 0, "error": None})
    _append_batch(db, "preview-sess", [
        {"role": "user", "content": "run tests"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "call-1", "type": "function", "function": {"name": "terminal", "arguments": '{"command":"pytest"}'}}
        ]},
        {"role": "tool", "content": payload, "tool_call_id": "call-1", "tool_name": "terminal"},
    ])

    resp = client.get("/api/sessions/preview-sess/messages?limit=120&order=latest&include_compacted=true")
    assert resp.status_code == 200
    msgs = resp.json()["messages"]
    tool_msg = next(m for m in msgs if m["role"] == "tool")
    assert tool_msg["content"] == payload
    assert "content_truncated" not in tool_msg
    assert "content_bytes" not in tool_msg
    assert "content_chars" not in tool_msg


def test_opt_in_sql_preview_truncates_generic_tool_outputs_with_metadata(preview_client):
    """tool_preview_chars=2048 truncates long generic tool outputs while preserving JSON status fields."""
    db, client, _ = preview_client
    big_terminal = json.dumps({"output": "T" * 12000 + "END_MARKER", "exit_code": 1, "error": None})
    big_read = json.dumps({"content": "1|" + "R" * 12000 + "END_READ", "total_lines": 900, "file_size": 12050})
    big_plain = "P" * 10000 + "END_PLAIN"
    short_terminal = json.dumps({"output": "short ok", "exit_code": 0})
    big_user = "U" * 6000
    big_assistant = "A" * 6000

    _append_batch(db, "preview-sess", [
        {"role": "user", "content": big_user},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c-term", "type": "function", "function": {"name": "terminal", "arguments": '{"command":"pytest"}'}},
            {"id": "c-read", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}},
            {"id": "c-plain", "type": "function", "function": {"name": "web_extract", "arguments": '{"urls":["https://example.com"]}'}},
            {"id": "c-short", "type": "function", "function": {"name": "terminal", "arguments": '{"command":"echo hi"}'}},
        ]},
        {"role": "tool", "content": big_terminal, "tool_call_id": "c-term", "tool_name": "terminal"},
        {"role": "tool", "content": big_read, "tool_call_id": "c-read", "tool_name": "read_file"},
        {"role": "tool", "content": big_plain, "tool_call_id": "c-plain", "tool_name": "web_extract"},
        {"role": "tool", "content": short_terminal, "tool_call_id": "c-short", "tool_name": "terminal"},
        {"role": "assistant", "content": big_assistant},
    ])

    resp = client.get(
        "/api/sessions/preview-sess/messages?limit=120&order=latest&include_compacted=true&tool_preview_chars=2048"
    )
    assert resp.status_code == 200
    by_call = {m.get("tool_call_id"): m for m in resp.json()["messages"] if m["role"] == "tool"}

    # Terminal JSON: stays valid JSON with exit_code preserved, output sliced to <= 2048 chars.
    term = by_call["c-term"]
    assert term["content_truncated"] is True
    assert term["content_bytes"] == len(big_terminal.encode("utf-8"))
    assert term["content_chars"] == len(big_terminal)
    parsed_term = json.loads(term["content"])
    assert parsed_term["exit_code"] == 1
    assert len(parsed_term["output"]) == 2048
    assert "END_MARKER" not in term["content"]

    # read_file JSON: stays valid JSON with total_lines preserved, content sliced to <= 2048 chars.
    rf = by_call["c-read"]
    assert rf["content_truncated"] is True
    assert rf["content_bytes"] == len(big_read.encode("utf-8"))
    parsed_read = json.loads(rf["content"])
    assert parsed_read["total_lines"] == 900
    assert len(parsed_read["content"]) == 2048
    assert "END_READ" not in rf["content"]

    # Plain string tool output: sliced to 2048 chars.
    plain = by_call["c-plain"]
    assert plain["content_truncated"] is True
    assert plain["content_bytes"] == len(big_plain.encode("utf-8"))
    assert len(plain["content"]) == 2048
    assert "END_PLAIN" not in plain["content"]

    # Short tool output and non-tool roles stay untouched.
    short = by_call["c-short"]
    assert short["content"] == short_terminal
    assert "content_truncated" not in short

    roles = {m["role"]: m for m in resp.json()["messages"] if m["role"] in ("user", "assistant") and m["content"]}
    assert roles["user"]["content"] == big_user
    assert roles["assistant"]["content"] == big_assistant
    assert "content_truncated" not in roles["user"]
    assert "content_truncated" not in roles["assistant"]


def test_all_14_structured_card_tool_kinds_stay_whole(preview_client):
    """None of the 14 structured card tool-result kinds may be truncated by tool_preview_chars."""
    db, client, _ = preview_client
    pad = "X" * 4000

    card_cases = [
        ("c-edit", "edit_file", {"path": "a.py"}, json.dumps({"path": "a.py", "inline_diff": f"+{pad}"})),
        ("c-patch", "patch", {"path": "b.py"}, json.dumps({"path": "b.py", "diff": f"+{pad}"})),
        ("c-write", "write_file", {"path": "c.py"}, json.dumps({"path": "c.py", "inline_diff": f"+{pad}"})),
        ("c-clarify", "clarify", {"questions": [{"question": "Q?"}]}, json.dumps({"outcome": "submitted", "responses": [{"question": "Q?", "user_response": pad}]})),
        ("c-todo", "todo", {}, json.dumps({"todos": [{"id": "1", "content": pad, "status": "pending"}]})),
        ("c-todolist", "todo_list", {}, json.dumps({"todos": [{"id": "2", "content": pad, "status": "in_progress"}]})),
        ("c-img", "image_generate", {"prompt": "cat"}, json.dumps({"success": True, "host_image": f"/tmp/{pad}.png"})),
        ("c-delegate", "delegate_task", {"goal": "audit"}, json.dumps({"delegation_id": "d1", "results": [{"status": "ok", "summary": pad}]})),
        ("c-conn", "manage_connections", {"action": "display"}, json.dumps({"connected": ["github"], "detail": pad})),
        ("c-mcp", "setup_mcp", {"server": "linear"}, json.dumps({"targets": [{"name": "linear", "state": "connected", "note": pad}]})),
        ("c-catalog", "manage_catalog", {"action": "install"}, json.dumps({"installed": True, "detail": pad})),
        ("c-theme", "set_theme", {"picker": "accent"}, json.dumps({"applied": {"accent": "violet"}, "note": pad})),
        ("c-beat", "setup_beat", {"beat": "name"}, json.dumps({"answered": True, "note": pad})),
        ("c-bridge", "tool_call", {"calls": [{"name": "set_theme", "arguments": {}}]}, json.dumps({"results": [{"applied": {"layout": "focus"}, "pad": pad}]})),
        ("c-msg-agent", "message_agent", {"target": "scribe"}, json.dumps({"ok": True, "reply": pad})),
        ("c-delivery", "terminal", {"command": 'hermes -p scribe chat -q "Message from robot: hi"'}, json.dumps({"output": f"Reply body {pad}\nsession_id: s-2", "exit_code": 0})),
        ("c-media", "sfx_make", {"prompt": "boom"}, json.dumps({"path": "/tmp/boom.wav", "note": f"MEDIA:/tmp/boom.wav {pad}"})),
    ]

    tool_calls = [
        {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        for cid, name, args, _ in card_cases
    ]
    rows = [
        {"role": "user", "content": "exercise cards"},
        {"role": "assistant", "content": "", "tool_calls": tool_calls},
        *[
            {"role": "tool", "content": body, "tool_call_id": cid, "tool_name": name}
            for cid, name, _, body in card_cases
        ],
    ]
    _append_batch(db, "preview-sess", rows)

    resp = client.get(
        "/api/sessions/preview-sess/messages?limit=120&order=latest&include_compacted=true&tool_preview_chars=2048"
    )
    assert resp.status_code == 200
    by_call = {m["tool_call_id"]: m for m in resp.json()["messages"] if m["role"] == "tool"}

    for cid, name, _, expected in card_cases:
        row = by_call[cid]
        assert row["content"] == expected, f"structured card tool {name} ({cid}) was truncated"
        assert "content_truncated" not in row, f"structured card tool {name} ({cid}) set content_truncated"


def test_single_message_fetch_expands_full_output_and_enforces_isolation(preview_client):
    """GET /api/sessions/{id}/messages/{message_id} returns the full row and 404s foreign/rewound rows."""
    db, client, _ = preview_client
    seed_session(db, "other-sess", "desktop")

    full_body = json.dumps({"output": "H" * 10000 + "TAIL_SENTINEL", "exit_code": 0})
    _append_batch(db, "preview-sess", [
        {"role": "user", "content": "run"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c-1", "type": "function", "function": {"name": "terminal", "arguments": '{"command":"ls"}'}}
        ]},
        {"role": "tool", "content": full_body, "tool_call_id": "c-1", "tool_name": "terminal"},
        {"role": "tool", "content": "rewound secret", "tool_call_id": "c-rewound", "tool_name": "terminal"},
    ])
    _append_batch(db, "other-sess", [
        {"role": "user", "content": "other"},
        {"role": "tool", "content": "foreign secret", "tool_call_id": "c-other", "tool_name": "terminal"},
    ])

    all_rows = transcript_rows(db, "preview-sess")
    tool_id = all_rows[2]["id"]
    rewound_id = all_rows[3]["id"]
    foreign_id = transcript_rows(db, "other-sess")[1]["id"]
    _write_sql(db, "UPDATE messages SET active = 0, compacted = 0 WHERE id = ?", (rewound_id,))

    # Initial page truncates tool_id.
    page = client.get(
        "/api/sessions/preview-sess/messages?limit=120&order=latest&include_compacted=true&tool_preview_chars=2048"
    ).json()
    preview_row = next(m for m in page["messages"] if m["id"] == tool_id)
    assert preview_row["content_truncated"] is True
    assert "TAIL_SENTINEL" not in preview_row["content"]

    # On-demand single-message fetch returns the full untruncated payload.
    expanded = client.get(f"/api/sessions/preview-sess/messages/{tool_id}")
    assert expanded.status_code == 200
    data = expanded.json()
    assert data["session_id"] == "preview-sess"
    assert data["profile"] == "default"
    assert data["message"]["id"] == tool_id
    assert data["message"]["content"] == full_body
    assert "TAIL_SENTINEL" in data["message"]["content"]
    assert "content_truncated" not in data["message"]

    # Foreign and rewound rows must 404.
    assert client.get(f"/api/sessions/preview-sess/messages/{foreign_id}").status_code == 404
    assert client.get(f"/api/sessions/preview-sess/messages/{rewound_id}").status_code == 404
    assert client.get("/api/sessions/preview-sess/messages/9999999").status_code == 404


def test_messages_around_supports_opt_in_tool_preview_chars(preview_client):
    """Timeline jump route /messages/around honors opt-in tool_preview_chars without breaking default reads."""
    db, client, _ = preview_client
    big_output = json.dumps({"output": "Z" * 9000 + "AROUND_TAIL", "exit_code": 0})
    _append_batch(db, "preview-sess", [
        {"role": "user", "content": "anchor prompt"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c-a", "type": "function", "function": {"name": "terminal", "arguments": '{"command":"run"}'}}
        ]},
        {"role": "tool", "content": big_output, "tool_call_id": "c-a", "tool_name": "terminal"},
    ])
    anchor_id = transcript_rows(db, "preview-sess")[0]["id"]

    full_resp = client.get(f"/api/sessions/preview-sess/messages/around?row_id={anchor_id}&limit=10")
    assert full_resp.status_code == 200
    full_tool = next(m for m in full_resp.json()["messages"] if m["role"] == "tool")
    assert full_tool["content"] == big_output
    assert "content_truncated" not in full_tool

    prev_resp = client.get(
        f"/api/sessions/preview-sess/messages/around?row_id={anchor_id}&limit=10&tool_preview_chars=2048"
    )
    assert prev_resp.status_code == 200
    prev_tool = next(m for m in prev_resp.json()["messages"] if m["role"] == "tool")
    assert prev_tool["content_truncated"] is True
    assert prev_tool["content_bytes"] == len(big_output.encode("utf-8"))
    assert "AROUND_TAIL" not in prev_tool["content"]


def test_in_process_handler_calls_that_omit_tool_preview_chars_read_full_output(preview_client):
    """Called as plain coroutines, both page handlers default to no preview, like the HTTP routes."""
    from hermes_cli.web_routers import sessions

    db, _, _ = preview_client
    big_output = json.dumps({"output": "Q" * 9000 + "DIRECT_TAIL", "exit_code": 0})
    _append_batch(db, "preview-sess", [
        {"role": "user", "content": "direct prompt"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c-d", "type": "function", "function": {"name": "terminal", "arguments": '{"command":"run"}'}}
        ]},
        {"role": "tool", "content": big_output, "tool_call_id": "c-d", "tool_name": "terminal"},
    ])
    anchor_id = transcript_rows(db, "preview-sess")[0]["id"]

    async def read_both():
        page = await sessions.get_session_messages(
            "preview-sess", profile=None, limit=120, offset=0, order="latest", include_compacted=True)
        around = await sessions.get_session_messages_around(
            "preview-sess", row_id=anchor_id, profile=None, limit=10)
        return page, around

    for result in asyncio.run(read_both()):
        tool = next(m for m in result["messages"] if m["role"] == "tool")
        assert tool["content"] == big_output
        assert "content_truncated" not in tool


def test_multi_profile_scoping_for_preview_and_single_message_fetch(tmp_path, monkeypatch):
    """Profile scoping isolates preview reads and single-message expansion across profile DBs."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    default_home = tmp_path / ".hermes"
    work_home = default_home / "profiles" / "work"
    default_home.mkdir()
    work_home.mkdir(parents=True)
    (work_home / "config.yaml").write_text("model: test\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(default_home))

    from hermes_cli.web_routers.sessions import manage_router

    app = FastAPI()
    app.include_router(manage_router)

    default_body = json.dumps({"output": "D" * 5000 + "DEFAULT_ONLY", "exit_code": 0})
    work_body = json.dumps({"output": "W" * 5000 + "WORK_ONLY", "exit_code": 0})

    with open_persistence(profile_scope(home=default_home)) as default_db, \
         open_persistence(profile_scope(home=work_home)) as work_db:
        seed_session(default_db, "shared-id", "desktop")
        seed_session(work_db, "shared-id", "desktop")
        _append_batch(default_db, "shared-id", [
            {"role": "user", "content": "hi"},
            {"role": "tool", "content": default_body, "tool_call_id": "c1", "tool_name": "terminal"},
        ])
        _append_batch(work_db, "shared-id", [
            {"role": "user", "content": "hi"},
            {"role": "tool", "content": work_body, "tool_call_id": "c1", "tool_name": "terminal"},
        ])
        work_row_id = transcript_rows(work_db, "shared-id")[1]["id"]

        with TestClient(app) as client:
            work_page = client.get(
                "/api/sessions/shared-id/messages?profile=work&limit=120&order=latest&tool_preview_chars=2048"
            ).json()
            assert work_page["profile"] == "work"
            work_tool = next(m for m in work_page["messages"] if m["role"] == "tool")
            assert work_tool["content_truncated"] is True
            assert "W" * 100 in work_tool["content"]
            assert "D" * 100 not in work_tool["content"]

            expanded = client.get(f"/api/sessions/shared-id/messages/{work_row_id}?profile=work")
            assert expanded.status_code == 200
            assert expanded.json()["profile"] == "work"
            assert "WORK_ONLY" in expanded.json()["message"]["content"]
            assert "DEFAULT_ONLY" not in expanded.json()["message"]["content"]


@pytest.mark.asyncio
async def test_api_server_and_peer_relay_and_drain_parity(tmp_path, monkeypatch):
    """api_server honors tool_preview_chars and serves GET /messages/{id}; peer + drain allow it."""
    from hermes_cli.web_routers.peer import CONTROL, _route

    assert _route("GET", ["api", "sessions", "s1", "messages", "42"]) == ("api/sessions/*/messages/*", CONTROL)

    class _DrainingRunner:
        _draining = True
        _running = True
        session_runtime_descriptor = {"drain_reason": RESTART_WAIT_REASON}

    assert restart_wait_read(_DrainingRunner(), "GET", "/api/sessions/s1/messages/42") is True

    db = open_persistence(profile_scope(home=tmp_path))
    monkeypatch.setattr("gateway.platforms.api_server_store.adapter_persistence", lambda *_a, **_kw: db)
    try:
        seed_session(db, "api-sess", "api_server")
        full = json.dumps({"output": "A" * 8000 + "API_END", "exit_code": 0})
        _append_batch(db, "api-sess", [
            {"role": "user", "content": "run"},
            {"role": "tool", "content": full, "tool_call_id": "c-api", "tool_name": "terminal"},
        ])
        row_id = transcript_rows(db, "api-sess")[1]["id"]

        adapter = APIServerAdapter(PlatformConfig(enabled=True))
        adapter._home_stores[str(get_hermes_home())] = db
        app = web.Application()
        app.router.add_get("/api/sessions/{session_id}/messages", adapter._handle_session_messages)
        app.router.add_get("/api/sessions/{session_id}/messages/{message_id}", adapter._handle_session_message)

        async with AioTestClient(AioTestServer(app)) as cli:
            prev = await cli.get("/api/sessions/api-sess/messages?tool_preview_chars=2048")
            assert prev.status == 200
            prev_data = (await prev.json())["data"]
            tool_row = next(m for m in prev_data if m["role"] == "tool")
            assert tool_row["content_truncated"] is True
            assert "API_END" not in tool_row["content"]

            one = await cli.get(f"/api/sessions/api-sess/messages/{row_id}")
            assert one.status == 200
            one_body = await one.json()
            assert one_body["data"]["content"] == full
            assert "content_truncated" not in one_body["data"]
    finally:
        db.close()


def test_realistic_120_message_tool_heavy_payload_reduction(preview_client):
    """A realistic ~1.2 MB 120-message tool-heavy page drops below 250 KB with 2 KB previews."""
    db, client, _ = preview_client
    rows = []
    # 40 turns x 3 rows = 120 rows: user + assistant tool call + 30 KB tool output (~1.2 MB total).
    for i in range(40):
        rows.append({"role": "user", "content": f"Step {i}: inspect and verify module_{i}.py"})
        rows.append({
            "role": "assistant",
            "content": f"Checking module_{i}.py.",
            "tool_calls": [{
                "id": f"call-{i}",
                "type": "function",
                "function": {"name": "terminal" if i % 2 == 0 else "read_file", "arguments": json.dumps({"command": f"pytest test_{i}.py"} if i % 2 == 0 else {"path": f"src/module_{i}.py"})},
            }],
        })
        if i % 2 == 0:
            content = json.dumps({"output": f"test_{i} output line\n" * 1500, "exit_code": 0})
        else:
            content = json.dumps({"content": f"{i}|def fn_{i}(): return {i}\n" * 1200, "total_lines": 1200})
        rows.append({"role": "tool", "content": content, "tool_call_id": f"call-{i}", "tool_name": "terminal" if i % 2 == 0 else "read_file"})

    _append_batch(db, "preview-sess", rows)

    full_resp = client.get("/api/sessions/preview-sess/messages?limit=120&order=latest&include_compacted=true")
    prev_resp = client.get(
        "/api/sessions/preview-sess/messages?limit=120&order=latest&include_compacted=true&tool_preview_chars=2048"
    )
    assert full_resp.status_code == 200
    assert prev_resp.status_code == 200
    full_bytes = len(full_resp.content)
    prev_bytes = len(prev_resp.content)
    assert full_bytes > 1_000_000
    assert prev_bytes < 250_000
    assert prev_bytes < full_bytes * 0.25


def test_compacted_lineage_and_plugin_media_assistant_reference_stay_correct(preview_client):
    """Multi-segment lineages truncate generic tools, expand ancestor rows, and keep plugin media whole."""
    db, client, _ = preview_client
    pad = "M" * 5000
    seed_session(db, "parent-seg", "desktop")
    ancestor_term = json.dumps({"output": f"ANCESTOR_{pad}_END", "exit_code": 0})
    plugin_json = json.dumps({"path": "/tmp/synth.wav", "waveform": [1] * 2000})
    _append_batch(db, "parent-seg", [
        {"role": "user", "content": "segment 1"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c-anc", "type": "function", "function": {"name": "terminal", "arguments": '{"command":"ls"}'}},
            {"id": "c-plug", "type": "function", "function": {"name": "mcp__meshy__generate", "arguments": '{"prompt":"cube"}'}},
        ]},
        {"role": "tool", "content": ancestor_term, "tool_call_id": "c-anc", "tool_name": "terminal"},
        {"role": "tool", "content": plugin_json, "tool_call_id": "c-plug", "tool_name": "mcp__meshy__generate"},
        {"role": "assistant", "content": "Rendered your audio:\nMEDIA:/tmp/synth.wav"},
    ])
    _write_sql(db, "UPDATE sessions SET end_reason = 'compression' WHERE id = 'parent-seg'")
    seed_session(db, "child-seg", "desktop", parent_session_id="parent-seg")
    child_term = json.dumps({"output": f"CHILD_{pad}_END", "exit_code": 0})
    _append_batch(db, "child-seg", [
        {"role": "user", "content": "segment 2"},
        {"role": "tool", "content": child_term, "tool_call_id": "c-ch", "tool_name": "terminal"},
    ])
    ancestor_row_id = transcript_rows(db, "parent-seg")[2]["id"]

    page = client.get(
        "/api/sessions/child-seg/messages?limit=120&order=latest&include_compacted=true&tool_preview_chars=2048"
    )
    assert page.status_code == 200
    by_call = {m.get("tool_call_id"): m for m in page.json()["messages"] if m["role"] == "tool"}

    # Generic terminal outputs in both segments are truncated.
    assert by_call["c-anc"]["content_truncated"] is True
    assert "ANCESTOR_" in by_call["c-anc"]["content"]
    assert "_END" not in by_call["c-anc"]["content"]
    assert by_call["c-ch"]["content_truncated"] is True

    # Plugin media tool whose result has no MEDIA: prefix itself (assistant attaches MEDIA:) stays whole.
    assert by_call["c-plug"]["content"] == plugin_json
    assert "content_truncated" not in by_call["c-plug"]

    # Expanding the ancestor segment's tool row through the child session id succeeds with full output.
    expanded = client.get(f"/api/sessions/child-seg/messages/{ancestor_row_id}")
    assert expanded.status_code == 200
    assert expanded.json()["message"]["content"] == ancestor_term
    assert "content_truncated" not in expanded.json()["message"]



@pytest.mark.parametrize("gap", ["another_chat", "same_turn"])
def test_full_only_tool_results_are_found_by_their_turn_not_row_id_distance(preview_client, gap):
    """Row ids are global to the profile store, so other chats' rows (or a long turn) can sit between a
    result and the row that makes it full-only. An agent-delivery result whose call was issued earlier
    in its turn, and a plugin result whose MEDIA: reply comes later in its turn, stay whole on both
    backends; a MEDIA: reply in a later turn does not count."""
    from tests.contracts._reference.conversation._tool_preview import apply_tool_preview_python

    db, client, _ = preview_client
    seed_session(db, "busy-other", "desktop")
    pad = "W" * 5000
    delivery = json.dumps({"output": f"Reply body {pad}\nsession_id: s-2", "exit_code": 0})
    plugin_json = json.dumps({"path": "/tmp/synth.wav", "waveform": [1] * 2000})
    late_plugin = json.dumps({"path": "/tmp/late.wav", "waveform": [2] * 2000})

    def gap_rows(count):
        if gap == "another_chat":
            _append_batch(db, "busy-other", [{"role": "user", "content": f"other {i}"} for i in range(count)])
            return []
        return [{"role": "tool", "content": "{}", "tool_call_id": f"c-f{i}", "tool_name": "todo"} for i in range(count)]

    def call(cid, name, arguments):
        return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}

    _append_batch(db, "preview-sess", [
        {"role": "user", "content": "ask scribe, then render"},
        {"role": "assistant", "content": "", "tool_calls": [
            call("c-deliver", "terminal", {"command": 'hermes -p scribe chat -q "Message from robot: hi"'}),
            call("c-plug", "mcp__meshy__generate", {"prompt": "cube"}),
        ]},
    ])
    _append_batch(db, "preview-sess", [
        *gap_rows(70),
        {"role": "tool", "content": delivery, "tool_call_id": "c-deliver", "tool_name": "terminal"},
        {"role": "tool", "content": plugin_json, "tool_call_id": "c-plug", "tool_name": "mcp__meshy__generate"},
    ])
    _append_batch(db, "preview-sess", [
        *gap_rows(20),
        {"role": "assistant", "content": "Rendered your audio:\nMEDIA:/tmp/synth.wav"},
        {"role": "user", "content": "render another"},
        {"role": "assistant", "content": "", "tool_calls": [call("c-late", "mcp__meshy__generate", {"prompt": "ball"})]},
        {"role": "tool", "content": late_plugin, "tool_call_id": "c-late", "tool_name": "mcp__meshy__generate"},
        {"role": "user", "content": "and attach it"},
        {"role": "assistant", "content": "MEDIA:/tmp/late.wav"},
    ])

    resp = client.get("/api/sessions/preview-sess/messages?limit=500&order=latest&tool_preview_chars=2048")
    assert resp.status_code == 200
    sqlite_rows = {m["tool_call_id"]: m for m in resp.json()["messages"] if m["role"] == "tool"}
    reference_rows = {
        m["tool_call_id"]: m
        for m in apply_tool_preview_python(transcript_rows(db, "preview-sess"), limit=2048)
        if m["role"] == "tool"
    }

    for backend, by_call in (("sqlite", sqlite_rows), ("reference", reference_rows)):
        assert by_call["c-deliver"]["content"] == delivery, backend
        assert by_call["c-plug"]["content"] == plugin_json, backend
        assert "content_truncated" not in by_call["c-deliver"] and "content_truncated" not in by_call["c-plug"], backend
        assert by_call["c-late"]["content_truncated"] is True, backend


def test_tool_results_without_a_name_stay_whole(preview_client):
    """A row with no tool_name (written before results carried one) can't be told apart from a card such
    as a patch diff, which a raw-text cut would break, so both backends send it whole."""
    from tests.contracts._reference.conversation._tool_preview import apply_tool_preview_python

    db, client, _ = preview_client
    diff = json.dumps({"success": True, "diff": "+" + "x" * 6000, "files_modified": ["a.py"]})
    _append_batch(db, "preview-sess", [
        {"role": "user", "content": "edit"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c-patch", "type": "function", "function": {"name": "patch", "arguments": "{}"}}]},
        {"role": "tool", "content": diff, "tool_call_id": "c-patch"},
    ])

    resp = client.get("/api/sessions/preview-sess/messages?limit=120&order=latest&tool_preview_chars=2048")
    assert resp.status_code == 200
    sqlite_row = next(m for m in resp.json()["messages"] if m.get("tool_call_id") == "c-patch")
    reference_row = next(m for m in apply_tool_preview_python(transcript_rows(db, "preview-sess"), limit=2048)
                         if m.get("tool_call_id") == "c-patch")
    for backend, row in (("sqlite", sqlite_row), ("reference", reference_row)):
        assert not row.get("tool_name"), backend
        assert row["content"] == diff and "content_truncated" not in row, backend


@pytest.mark.parametrize(("delivery_ids", "deliver_id", "ls_id"), [
    ({"id": "c-deliver"}, "c-deliver", "c-ls"),
    ({"id": "call_10"}, "call_10", "call_1"),
    ({"id": "call_9|fc_9"}, "call_9", "call_90"),
    ({"call_id": "call_5", "id": "fc_5"}, "call_5", "fc"),
    ({"id": "call_ABC", "call_id": "call_ABC", "response_item_id": "fc_123"}, "fc_123", "call_AB"),
    ({"call_id": "call_7"}, "call_7|fc_7", "call_77"),
    ({"id": "call_3|"}, "call_3", "ls_3|"),
])
def test_agent_delivery_keeps_only_its_own_result_whole(preview_client, delivery_ids, deliver_id, ls_id):
    """A delivery issued beside an ordinary terminal call in one assistant message keeps only the
    delivery's result whole; the ordinary command's long output is still previewed, on both backends.
    The call is found by its pairing ids (``call_id``, ``id``, ``response_item_id`` and either half of a
    bridged ``call_id|response_item_id``), so one id that prefixes another (``call_1`` and ``call_10``)
    never borrows the delivery's exemption."""
    from tests.contracts._reference.conversation._tool_preview import apply_tool_preview_python

    db, client, _ = preview_client
    delivery = json.dumps({"output": "Reply " + "R" * 5000 + "\nsession_id: s-2", "exit_code": 0})
    listing = json.dumps({"output": "L" * 5000, "exit_code": 0})

    def call(ids, command):
        return {**ids, "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"command": command})}}

    _append_batch(db, "preview-sess", [
        {"role": "user", "content": "ask scribe and list files"},
        {"role": "assistant", "content": "", "tool_calls": [
            call(delivery_ids, 'hermes -p scribe chat -q "Message from robot: hi"'), call({"id": ls_id}, "ls -R")]},
        {"role": "tool", "content": delivery, "tool_call_id": deliver_id, "tool_name": "terminal"},
        {"role": "tool", "content": listing, "tool_call_id": ls_id, "tool_name": "terminal"},
    ])

    resp = client.get("/api/sessions/preview-sess/messages?limit=120&order=latest&tool_preview_chars=2048")
    assert resp.status_code == 200
    sqlite_rows = {m["tool_call_id"]: m for m in resp.json()["messages"] if m["role"] == "tool"}
    reference_rows = {
        m["tool_call_id"]: m
        for m in apply_tool_preview_python(transcript_rows(db, "preview-sess"), limit=2048)
        if m["role"] == "tool"
    }
    for backend, by_call in (("sqlite", sqlite_rows), ("reference", reference_rows)):
        assert by_call[deliver_id]["content"] == delivery and "content_truncated" not in by_call[deliver_id], backend
        assert by_call[ls_id]["content_truncated"] is True, backend


def test_reference_backend_previews_every_tool_envelope_like_sqlite(preview_client):
    """The in-memory reference is the storage contract's oracle, so its preview of a row must equal the
    SQLite one: the same envelope families sliced in place, every other tool cut as raw text."""
    from tests.contracts._reference.conversation._tool_preview import apply_tool_preview_python

    db, client, _ = preview_client
    long = "L" * 6000
    cases = {
        "c-term-extra": ("terminal", json.dumps({"output": long, "exit_code": 0, "command": "ls -R", "path": "/r"})),
        "c-term-std": ("terminal", json.dumps({"stdout": long, "stderr": long, "exit_code": 1})),
        "c-term-short-body": ("terminal", json.dumps({"output": "ok", "data": long, "exit_code": 0})),
        "c-term-newline": ("terminal", "\n" + json.dumps({"output": long, "exit_code": 0})),
        "c-term-text": ("execute_code", long),
        "c-read": ("read_file", json.dumps({"content": long, "total_lines": 9, "path": "a.py", "url": "u"})),
        "c-read-no-text": ("read_file", json.dumps({"content": ["line"] * 1500, "path": "b.py"})),
        "c-search": ("search_files", json.dumps({"matches_text": long, "total_count": 3, "path": "src"})),
        "c-snap": ("browser_snapshot", json.dumps({"snapshot": long, "url": "https://x", "title": "T"})),
        "c-web": ("web_extract", json.dumps({"url": "https://x", "title": "T", "content": long})),
        "c-generic": ("skill_view", json.dumps({"text": long, "success": True})),
    }
    _append_batch(db, "preview-sess", [
        {"role": "user", "content": "envelopes"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": name, "arguments": "{}"}}
            for cid, (name, _) in cases.items()
        ]},
        *[{"role": "tool", "content": body, "tool_call_id": cid, "tool_name": name} for cid, (name, body) in cases.items()],
    ])

    def comparable(row):
        try:
            content = json.loads(row["content"])
        except ValueError:
            content = row["content"]
        return content, row.get("content_truncated"), row.get("content_bytes"), row.get("content_chars")

    resp = client.get("/api/sessions/preview-sess/messages?limit=120&order=latest&tool_preview_chars=2048")
    assert resp.status_code == 200
    sqlite_rows = {m["tool_call_id"]: comparable(m) for m in resp.json()["messages"] if m["role"] == "tool"}
    reference_rows = {
        m["tool_call_id"]: comparable(m)
        for m in apply_tool_preview_python(transcript_rows(db, "preview-sess"), limit=2048)
        if m["role"] == "tool"
    }

    assert set(sqlite_rows) == set(cases)
    for cid in cases:
        assert sqlite_rows[cid][1] is True, cid
        assert reference_rows[cid] == sqlite_rows[cid], cid
