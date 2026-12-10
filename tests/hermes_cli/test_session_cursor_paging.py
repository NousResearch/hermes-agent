"""Behavior contracts for cursor-paged older chat messages (HADESK-354)."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient as AioTestClient
from aiohttp.test_utils import TestServer as AioTestServer
from fastapi import FastAPI
from fastapi.testclient import TestClient

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session


def _ts(i: int) -> float:
    return datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC).timestamp() + i


def _append_messages(store, session_id: str, count: int, *, prefix: str = "msg", start: int = 0) -> None:
    store.messages.append_batch(
        session_id,
        [
            NewMessage.from_live({
                "role": "user" if (start + i) % 2 == 0 else "assistant",
                "content": f"{prefix}-{start + i}",
                "timestamp": _ts(start + i),
            })
            for i in range(count)
        ],
    )


@pytest.fixture
def cursor_client(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli.web_routers.sessions import manage_router

    app = FastAPI()
    app.include_router(manage_router)
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, "cursor-sess", "desktop")
        with TestClient(app) as client:
            yield db, client, home


def test_latest_page_advertises_cursor_and_walks_without_shift_during_live_appends(cursor_client):
    """Cursor-paged older reads stay exact with zero skips or duplicates while live turns append."""
    db, client, _ = cursor_client
    _append_messages(db, "cursor-sess", 25, prefix="turn")

    p1 = client.get("/api/sessions/cursor-sess/messages?limit=10&order=latest&include_compacted=true")
    assert p1.status_code == 200
    b1 = p1.json()
    assert [m["content"] for m in b1["messages"]] == [f"turn-{i}" for i in range(15, 25)]
    assert b1["pagination"]["has_more"] is True
    c1 = b1["pagination"]["next_cursor"]
    assert isinstance(c1, str) and c1

    # Append 7 live rows between page 1 and page 2: offset paging would shift and duplicate 7 rows.
    _append_messages(db, "cursor-sess", 7, prefix="live", start=25)

    p2 = client.get(
        f"/api/sessions/cursor-sess/messages?limit=10&order=latest&include_compacted=true&before_cursor={c1}"
    )
    assert p2.status_code == 200
    b2 = p2.json()
    assert [m["content"] for m in b2["messages"]] == [f"turn-{i}" for i in range(5, 15)]
    assert b2["pagination"]["has_more"] is True
    c2 = b2["pagination"]["next_cursor"]
    assert isinstance(c2, str) and c2 and c2 != c1

    # Append another 4 live rows before the final oldest page.
    _append_messages(db, "cursor-sess", 4, prefix="live", start=32)

    p3 = client.get(
        f"/api/sessions/cursor-sess/messages?limit=10&order=latest&include_compacted=true&before_cursor={c2}"
    )
    assert p3.status_code == 200
    b3 = p3.json()
    assert [m["content"] for m in b3["messages"]] == [f"turn-{i}" for i in range(5)]
    assert b3["pagination"]["has_more"] is False
    assert b3["pagination"]["next_cursor"] is None


def test_exact_multiple_page_sets_has_more_false_with_no_extra_empty_roundtrip(cursor_client):
    """When total messages is an exact multiple of limit, the oldest page sets has_more=False immediately."""
    db, client, _ = cursor_client
    _append_messages(db, "cursor-sess", 20, prefix="exact")

    p1 = client.get("/api/sessions/cursor-sess/messages?limit=10&order=latest&include_compacted=true").json()
    assert [m["content"] for m in p1["messages"]] == [f"exact-{i}" for i in range(10, 20)]
    assert p1["pagination"]["has_more"] is True
    assert p1["pagination"]["next_cursor"]

    p2 = client.get(
        "/api/sessions/cursor-sess/messages?limit=10&order=latest&include_compacted=true"
        f"&before_cursor={p1['pagination']['next_cursor']}"
    ).json()
    assert [m["content"] for m in p2["messages"]] == [f"exact-{i}" for i in range(10)]
    assert p2["pagination"]["has_more"] is False
    assert p2["pagination"]["next_cursor"] is None


def test_compacted_three_segment_lineage_cursor_walk_is_exact_with_live_appends(cursor_client):
    """Walking backward by cursor across 3 rotated compacted segments matches full display order exactly."""
    db, client, _ = cursor_client
    # Segment 1 (root)
    _append_messages(db, "cursor-sess", 8, prefix="seg1", start=0)
    # Segment 2 (compaction rotation 1 carrying tail of seg1 + new turns)
    seg1_rows = db.messages.read_transcript("cursor-sess")
    carried_1 = seg1_rows[-2:]
    db.lineage.publish_compression_child(
        "cursor-sess",
        CompressionChild(
            session_id="cursor-seg2",
            source="desktop",
            model="mock-model",
        ),
        [
            NewMessage.from_live({"role": r.role, "content": r.content, "timestamp": r.timestamp, "message_uid": r.message_uid})
            for r in carried_1
        ],
        require_compression_lease=False,
    )
    _append_messages(db, "cursor-seg2", 6, prefix="seg2", start=10)

    # Segment 3 (compaction rotation 2 carrying tail of seg2 + new turns)
    seg2_rows = db.messages.read_transcript("cursor-seg2")
    carried_2 = seg2_rows[-2:]
    db.lineage.publish_compression_child(
        "cursor-seg2",
        CompressionChild(
            session_id="cursor-seg3",
            source="desktop",
            model="mock-model",
        ),
        [
            NewMessage.from_live({"role": r.role, "content": r.content, "timestamp": r.timestamp, "message_uid": r.message_uid})
            for r in carried_2
        ],
        require_compression_lease=False,
    )
    _append_messages(db, "cursor-seg3", 6, prefix="seg3", start=20)

    full = client.get("/api/sessions/cursor-sess/messages?limit=500&order=latest&include_compacted=true").json()
    expected = [(m["id"], m["content"]) for m in full["messages"]]
    assert len(expected) == 20  # 8 + 6 + 6 unique logical messages (carried tails deduped)

    collected: list[list[tuple[int, str]]] = []
    cursor = None
    live_counter = 30
    while True:
        url = "/api/sessions/cursor-sess/messages?limit=6&order=latest&include_compacted=true"
        if cursor is not None:
            url += f"&before_cursor={cursor}"
        resp = client.get(url)
        assert resp.status_code == 200
        body = resp.json()
        collected.append([(m["id"], m["content"]) for m in body["messages"]])
        if not body["pagination"]["has_more"]:
            assert body["pagination"]["next_cursor"] is None
            break
        cursor = body["pagination"]["next_cursor"]
        assert isinstance(cursor, str) and cursor
        # Live turn appends to tip segment between pages; must never shift older cursor pages.
        _append_messages(db, "cursor-seg3", 3, prefix="live", start=live_counter)
        live_counter += 3

    reconstructed = [item for chunk in reversed(collected) for item in chunk]
    assert reconstructed == expected


def test_cursor_paged_older_page_preserves_tool_output_previews_and_expansion(cursor_client):
    """C1 tool_preview_chars=2048 stays intact on cursor-paged older pages and expands via single-row GET."""
    db, client, _ = cursor_client
    big_terminal = json.dumps({"output": "Z" * 10000 + "OLDER_PAGE_TAIL", "exit_code": 0})
    big_patch = json.dumps({"path": "a.py", "inline_diff": "+" + ("D" * 4000) + "PATCH_TAIL"})

    # Older turn with large terminal output + whole patch diff
    db.messages.append_batch(
        "cursor-sess",
        [
            NewMessage.from_live({"role": "user", "content": "older prompt", "timestamp": _ts(1)}),
            NewMessage.from_live({
                "role": "assistant",
                "content": "",
                "timestamp": _ts(2),
                "tool_calls": [
                    {"id": "call-old-term", "type": "function", "function": {"name": "terminal", "arguments": '{"command":"ls"}'}},
                    {"id": "call-old-patch", "type": "function", "function": {"name": "patch", "arguments": '{"path":"a.py"}'}},
                ],
            }),
            NewMessage.from_live({"role": "tool", "content": big_terminal, "tool_call_id": "call-old-term", "tool_name": "terminal", "timestamp": _ts(3)}),
            NewMessage.from_live({"role": "tool", "content": big_patch, "tool_call_id": "call-old-patch", "tool_name": "patch", "timestamp": _ts(4)}),
            NewMessage.from_live({"role": "assistant", "content": "older done", "timestamp": _ts(5)}),
        ],
    )
    # Newer messages that push the tool turn onto page 2
    _append_messages(db, "cursor-sess", 8, prefix="newer", start=10)

    p1 = client.get(
        "/api/sessions/cursor-sess/messages?limit=8&order=latest&include_compacted=true&tool_preview_chars=2048"
    ).json()
    assert p1["pagination"]["has_more"] is True
    c1 = p1["pagination"]["next_cursor"]

    p2 = client.get(
        "/api/sessions/cursor-sess/messages?limit=8&order=latest&include_compacted=true"
        f"&tool_preview_chars=2048&before_cursor={c1}"
    ).json()
    by_call = {m.get("tool_call_id"): m for m in p2["messages"] if m["role"] == "tool"}
    term_row = by_call["call-old-term"]
    patch_row = by_call["call-old-patch"]

    assert term_row["content_truncated"] is True
    assert term_row["content_bytes"] == len(big_terminal.encode("utf-8"))
    assert "OLDER_PAGE_TAIL" not in term_row["content"]
    assert "content_truncated" not in patch_row
    assert "PATCH_TAIL" in patch_row["content"]

    expanded = client.get(f"/api/sessions/cursor-sess/messages/{term_row['id']}").json()
    assert expanded["message"]["content"] == big_terminal
    assert "content_truncated" not in expanded["message"]


def test_invalid_or_cross_session_before_cursor_returns_400(cursor_client):
    """Malformed, cross-session, wrong-view, or offset-conflicting before_cursor requests return 400."""
    db, client, _ = cursor_client
    seed_session(db, "other-sess", "desktop")
    _append_messages(db, "cursor-sess", 10, prefix="a")
    _append_messages(db, "other-sess", 10, prefix="b")

    p1 = client.get("/api/sessions/cursor-sess/messages?limit=5&order=latest&include_compacted=true").json()
    valid_cursor = p1["pagination"]["next_cursor"]
    assert valid_cursor

    import base64
    import json

    forged_null_tag = base64.urlsafe_b64encode(
        json.dumps(["m1", 5, 5, "display", None], separators=(",", ":")).encode("utf-8")
    ).decode("ascii").rstrip("=")
    assert client.get(f"/api/sessions/cursor-sess/messages?limit=5&order=latest&include_compacted=true&before_cursor={forged_null_tag}").status_code == 400
    assert client.get("/api/sessions/cursor-sess/messages?limit=5&order=latest&before_cursor=not-a-cursor").status_code == 400
    assert client.get(f"/api/sessions/other-sess/messages?limit=5&order=latest&include_compacted=true&before_cursor={valid_cursor}").status_code == 400
    assert client.get(f"/api/sessions/cursor-sess/messages?limit=5&order=latest&include_compacted=false&before_cursor={valid_cursor}").status_code == 400
    assert client.get(f"/api/sessions/cursor-sess/messages?limit=5&order=oldest&include_compacted=true&before_cursor={valid_cursor}").status_code == 400
    assert client.get(f"/api/sessions/cursor-sess/messages?limit=5&order=latest&offset=5&include_compacted=true&before_cursor={valid_cursor}").status_code == 400


def test_cursor_paging_uses_indexed_seek_on_display_order(cursor_client, monkeypatch):
    """The real SQL statement executed for a before_cursor display read seeks idx_messages_display_page on display_order < ?."""
    import sqlite3

    db, client, _ = cursor_client
    _append_messages(db, "cursor-sess", 40, prefix="row")
    p1 = client.get("/api/sessions/cursor-sess/messages?limit=10&order=latest&include_compacted=true").json()
    cursor = p1["pagination"]["next_cursor"]
    assert cursor

    traced: list[str] = []
    orig_connect = sqlite3.connect

    def _traced_connect(*args, **kwargs):
        conn = orig_connect(*args, **kwargs)
        conn.set_trace_callback(traced.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", _traced_connect)
    resp = client.get(
        f"/api/sessions/cursor-sess/messages?limit=10&order=latest&include_compacted=true&before_cursor={cursor}"
    )
    assert resp.status_code == 200
    assert [m["content"] for m in resp.json()["messages"]] == [f"row-{i}" for i in range(20, 30)]

    page_queries = [stmt for stmt in traced if "WITH page AS" in stmt and "display_order <" in stmt]
    assert page_queries, f"expected keyset display_order query in traced statements: {traced}"
    with raw_holder(db)._read_ctx() as conn:
        plan_lines = [str(r[-1]) for r in conn.execute(f"EXPLAIN QUERY PLAN {page_queries[0]}").fetchall()]
    assert any("idx_messages_display_page" in line and "display_order<" in line for line in plan_lines), plan_lines


def test_profile_scoped_cursor_reads_isolate_secondary_profile(tmp_path, monkeypatch):
    """Cursor paging routes ?profile= reads strictly to that profile's state.db without leaking the default profile."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    default_home = tmp_path / ".hermes"
    work_home = default_home / "profiles" / "work"
    default_home.mkdir(parents=True)
    work_home.mkdir(parents=True)
    (work_home / "profile.yaml").write_text("name: work\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(default_home))

    from hermes_cli.web_routers.sessions import manage_router

    app = FastAPI()
    app.include_router(manage_router)

    with open_persistence(profile_scope(home=default_home)) as default_db, open_persistence(
        profile_scope(home=work_home)
    ) as work_db:
        seed_session(default_db, "shared-id", "desktop")
        seed_session(work_db, "shared-id", "desktop")
        _append_messages(default_db, "shared-id", 12, prefix="default")
        _append_messages(work_db, "shared-id", 12, prefix="work")

        with TestClient(app) as client:
            w1 = client.get(
                "/api/sessions/shared-id/messages?profile=work&limit=5&order=latest&include_compacted=true"
            ).json()
            assert w1["profile"] == "work"
            assert [m["content"] for m in w1["messages"]] == [f"work-{i}" for i in range(7, 12)]
            assert w1["pagination"]["has_more"] is True

            w2 = client.get(
                "/api/sessions/shared-id/messages?profile=work&limit=5&order=latest&include_compacted=true"
                f"&before_cursor={w1['pagination']['next_cursor']}"
            ).json()
            assert w2["profile"] == "work"
            assert [m["content"] for m in w2["messages"]] == [f"work-{i}" for i in range(2, 7)]
            assert w2["pagination"]["has_more"] is True


def test_api_server_messages_route_supports_before_cursor_and_emits_next_cursor(tmp_path, monkeypatch):
    """The gateway api_server /api/sessions/{id}/messages route (also used by peer relay) supports before_cursor."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    async def _run():
        with open_persistence(profile_scope(home=home)) as db:
            seed_session(db, "api-cursor-sess", "api_server")
            _append_messages(db, "api-cursor-sess", 15, prefix="api")

            adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"host": "127.0.0.1", "port": 0}))
            adapter._session_db = db
            app = web.Application()
            app.router.add_get("/api/sessions/{session_id}/messages", adapter._handle_session_messages)

            async with AioTestClient(AioTestServer(app)) as cli:
                r1 = await cli.get("/api/sessions/api-cursor-sess/messages?limit=6&order=latest&include_compacted=true")
                assert r1.status == 200
                p1 = await r1.json()
                assert [m["content"] for m in p1["data"]] == [f"api-{i}" for i in range(9, 15)]
                assert p1["pagination"]["has_more"] is True
                c1 = p1["pagination"]["next_cursor"]
                assert isinstance(c1, str) and c1

                _append_messages(db, "api-cursor-sess", 4, prefix="live", start=15)

                r2 = await cli.get(
                    f"/api/sessions/api-cursor-sess/messages?limit=6&order=latest&include_compacted=true&before_cursor={c1}"
                )
                assert r2.status == 200
                p2 = await r2.json()
                assert [m["content"] for m in p2["data"]] == [f"api-{i}" for i in range(3, 9)]
                assert p2["pagination"]["has_more"] is True

                bad = await cli.get(
                    "/api/sessions/api-cursor-sess/messages?limit=6&order=latest&include_compacted=true&before_cursor=garbage"
                )
                assert bad.status == 400

    asyncio.run(_run())


def test_legacy_readonly_store_without_display_order_supports_before_cursor(tmp_path, monkeypatch):
    """A read-only store whose rows have NULL display_order/display_identity still pages accurately by cursor."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli.web_routers.sessions import manage_router

    app = FastAPI()
    app.include_router(manage_router)

    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, "legacy-ro-sess", "desktop")
        _append_messages(db, "legacy-ro-sess", 14, prefix="legacy")
        raw_holder(db)._execute_write(
            lambda conn: conn.execute(
                "UPDATE messages SET display_order = NULL, display_identity = NULL WHERE session_id = ?",
                ("legacy-ro-sess",),
            )
        )

        with TestClient(app) as client:
            p1 = client.get(
                "/api/sessions/legacy-ro-sess/messages?limit=5&order=latest&include_compacted=true"
            ).json()
            assert [m["content"] for m in p1["messages"]] == [f"legacy-{i}" for i in range(9, 14)]
            assert p1["pagination"]["has_more"] is True
            c1 = p1["pagination"]["next_cursor"]
            assert isinstance(c1, str) and c1

            _append_messages(db, "legacy-ro-sess", 3, prefix="live", start=14)

            p2 = client.get(
                "/api/sessions/legacy-ro-sess/messages?limit=5&order=latest&include_compacted=true"
                f"&before_cursor={c1}"
            ).json()
            assert [m["content"] for m in p2["messages"]] == [f"legacy-{i}" for i in range(4, 9)]
            assert p2["pagination"]["has_more"] is True

            p3 = client.get(
                "/api/sessions/legacy-ro-sess/messages?limit=5&order=latest&include_compacted=true"
                f"&before_cursor={p2['pagination']['next_cursor']}"
            ).json()
            assert [m["content"] for m in p3["messages"]] == [f"legacy-{i}" for i in range(4)]
            assert p3["pagination"]["has_more"] is False
            assert p3["pagination"]["next_cursor"] is None




def test_pages_place_each_row_where_the_transcript_shows_it(cursor_client):
    """An in-place compaction re-saves the opening ask as a newer row shown first: every page says so."""
    from persistence.conversation.messages import ConversationRequest

    db, client, _ = cursor_client
    _append_messages(db, "cursor-sess", 12, prefix="turn")
    loaded = db.messages.read_conversation("cursor-sess", ConversationRequest(include_row_ids=True))
    head = NewMessage.from_live(loaded[0].as_openai_message())
    tail = [NewMessage.from_live(m.as_openai_message()) for m in loaded[-2:]]
    watermark = db.messages.active_watermark("cursor-sess")
    db.messages.compact("cursor-sess", [head, NewMessage("user", "[CONTEXT COMPACTION] summary"), *tail],
                        watermark=watermark, carried_tail_count=len(tail))

    whole = client.get("/api/sessions/cursor-sess/messages?limit=500&order=latest&include_compacted=true").json()
    rows = whole["messages"]
    positions = [m["display_position"] for m in rows]
    assert positions == sorted(positions) and len(set(positions)) == len(positions)
    assert rows[0]["content"] == "turn-0" and rows[0]["id"] > rows[0]["display_position"]
    assert [m["id"] for m in rows] != sorted(m["id"] for m in rows)

    placed = {m["id"]: m["display_position"] for m in rows}
    newest = client.get("/api/sessions/cursor-sess/messages?limit=4&order=latest&include_compacted=true").json()
    cursor = newest["pagination"]["next_cursor"]
    older = client.get(
        f"/api/sessions/cursor-sess/messages?limit=4&order=latest&include_compacted=true&before_cursor={cursor}"
    ).json()
    for page in (newest, older):
        assert page["messages"]
        assert all(m["display_position"] == placed[m["id"]] for m in page["messages"])
