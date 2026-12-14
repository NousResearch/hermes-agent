"""Targeted backend tests for the v1.4 ``GET /ro-inbox`` endpoint (RO-INBOX-API).

Run: ``python test_plugin_api_ro_inbox.py`` from this directory (stdlib only,
same convention as ``test_plugin_api_bots.py`` / ``test_plugin_api_hist.py``).

Everything runs against TEMP board databases (``kb.list_boards``,
``kb.kanban_db_path`` and ``kbc.connect_closing`` are patched and restored);
the real boards are never opened nor written. The clock is injected
(``plugin_api._inbox_now``) so every age/ordering expectation is deterministic.

Covers the audit ``t_3fa58df5`` contract for v1 (read-only, GET-only):
- structured, fail-closed classification from ``block_kind`` / lane /
  ``scheduled_until`` only (no free text is ever read; a NULL block_kind lands
  in the explicit ``other`` bucket);
- strict whitelist: no ``body``/``result``/``comments``/``payload``/
  ``metadata``/``summary``/``error``/free text, no secret marker, title capped
  at 90 chars;
- per-board error isolation, ``all_failed`` only when every board fails, and
  the audit error envelope keys ``{board, detail_court}``;
- deterministic lexicographic ordering (tier, actionable, waiting_age,
  impact_children, priority, board, id);
- candidate cap 200 skips the board whole (never partially aggregated);
- todo and future-scheduled excluded, overdue scheduled included with
  ``next_due`` from the structured column;
- v1 exposes no write route (no POST/PUT/PATCH/DELETE on the router).
"""

from __future__ import annotations

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import plugin_api
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc

FIXED_NOW = 1_800_000_000

# The item whitelist per audit comment 218 + the exposed ``tier`` used by the
# documented ranking rule (the audit's own ranking_rule sorts on ``tier``).
ALLOWED_ITEM_KEYS = {
    "board", "id", "title", "assignee", "status", "priority", "reason_kind",
    "reason_label_fr", "recommended_action", "actionable", "tier",
    "waiting_since", "waiting_age_s", "last_activity_at", "parents_open",
    "parents_total", "impact_children", "next_due", "failure_class",
    "block_kind", "sources_used",
}

SECRET_SAMPLE = (
    "sk-abcDEF123 token=SHOULD_NOT_LEAK base_url=http://internal.example "
    "C:/secret/path metadata {\"session\": \"s-1\"}"
)


# --------------------------------------------------------------------------
# Harness: temp boards, patched kernel reads, frozen clock, FastAPI route
# --------------------------------------------------------------------------

class InboxHarness:
    """Installs fake boards + a frozen clock around one GET /ro-inbox call."""

    def __init__(self, boards: dict[str, Path | None], now: int = FIXED_NOW):
        self._board_map = dict(boards)
        self._real_list_boards = kb.list_boards
        self._real_kanban_db_path = kb.kanban_db_path
        self._real_connect_closing = kbc.connect_closing
        self._real_now = plugin_api._inbox_now

        kb.list_boards = lambda include_archived=False: [
            {"slug": s} for s in sorted(self._board_map, key=str.lower)]
        kb.kanban_db_path = lambda slug: (
            self._board_map.get(slug) or Path("/nonexistent-ro-inbox.db"))

        real_connect = kbc.connect_closing

        def fake_connect_closing(db_path=None, *, board=None):
            target = self._board_map.get(board)
            if target is None:
                raise RuntimeError(f"simulated unreadable board {board!r}")
            return real_connect(db_path=target)

        kbc.connect_closing = fake_connect_closing
        plugin_api._inbox_now = lambda: now

        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        app = FastAPI()
        app.include_router(plugin_api.router)
        self.client = TestClient(app)

    def json(self) -> dict[str, Any]:
        resp = self.client.get("/ro-inbox")
        assert resp.status_code == 200, f"/ro-inbox {resp.status_code}: {resp.text[:300]}"
        return resp.json()

    def close(self) -> None:
        kb.list_boards = self._real_list_boards
        kb.kanban_db_path = self._real_kanban_db_path
        kbc.connect_closing = self._real_connect_closing
        plugin_api._inbox_now = self._real_now


@contextmanager
def inbox(boards: dict[str, Path | None], now: int = FIXED_NOW):
    harness = InboxHarness(boards, now=now)
    try:
        yield harness
    finally:
        harness.close()


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

def task(tid: str, *, status: str = "blocked", title: str | None = None,
         body: str = "", assignee: str = "alpha", priority: int = 3,
         block_kind: str | None = None, created_at: int = FIXED_NOW - 100_000,
         scheduled_until: int | None = None) -> dict[str, Any]:
    return {
        "id": tid, "title": title or f"task {tid}", "body": body,
        "assignee": assignee, "status": status, "priority": priority,
        "created_at": created_at, "block_kind": block_kind,
        "scheduled_until": scheduled_until,
    }


def run(tid: str, *, outcome: str, status: str | None = None,
        started_at: int = FIXED_NOW - 200_000,
        ended_at: int | None = FIXED_NOW - 100_000,
        error: str | None = None) -> dict[str, Any]:
    return {
        "task_id": tid, "profile": "alpha",
        "status": status or ("done" if ended_at is not None else "running"),
        "outcome": outcome, "started_at": started_at, "ended_at": ended_at,
        "error": error,
    }


def event(tid: str, kind: str, payload: Any,
          created_at: int = FIXED_NOW - 50_000) -> dict[str, Any]:
    return {"task_id": tid, "kind": kind,
            "payload": payload if isinstance(payload, str) else json.dumps(payload),
            "created_at": created_at}


def comment(tid: str, body: str,
            created_at: int = FIXED_NOW - 40_000) -> dict[str, Any]:
    return {"task_id": tid, "author": "tester", "body": body,
            "created_at": created_at}


def board(slug: str, *, tasks=(), runs=(), events=(), comments=(), links=()) -> Path:
    """Create an isolated board DB; return its path."""
    root = Path(tempfile.mkdtemp(prefix=f"mc_roinbox_{slug}_"))
    db_path = kbc.init_db(root / f"{slug}.db")
    with kbc.connect_closing(db_path=db_path) as conn:
        for t in tasks:
            conn.execute(
                "INSERT INTO tasks (id, title, body, assignee, status, priority,"
                " created_at, block_kind, scheduled_until)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (t["id"], t["title"], t["body"], t["assignee"], t["status"],
                 t["priority"], t["created_at"], t["block_kind"],
                 t["scheduled_until"]))
        for r in runs:
            conn.execute(
                "INSERT INTO task_runs (task_id, profile, status, outcome,"
                " started_at, ended_at, error)"
                " VALUES (?,?,?,?,?,?,?)",
                (r["task_id"], r["profile"], r["status"], r["outcome"],
                 r["started_at"], r["ended_at"], r["error"]))
        for e in events:
            conn.execute(
                "INSERT INTO task_events (task_id, kind, payload, created_at)"
                " VALUES (?,?,?,?)",
                (e["task_id"], e["kind"], e["payload"], e["created_at"]))
        for c in comments:
            conn.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at)"
                " VALUES (?,?,?,?)",
                (c["task_id"], c["author"], c["body"], c["created_at"]))
        for parent_id, child_id in links:
            conn.execute(
                "INSERT INTO task_links (parent_id, child_id) VALUES (?,?)",
                (parent_id, child_id))
        conn.commit()
    return db_path


def item(payload: dict[str, Any], tid: str) -> dict[str, Any]:
    return next(i for i in payload["items"] if i["id"] == tid)


# --------------------------------------------------------------------------
# Structured classification: block_kind + lane + scheduled_until, never text
# --------------------------------------------------------------------------

def test_structured_classification_maps_block_kind_and_lane():
    boards = {
        "b-cap": board("b-cap", tasks=[task("t_cap", block_kind="capability")]),
        "b-ans": board("b-ans", tasks=[task("t_ans", block_kind="needs_input")]),
        "b-dep": board("b-dep", tasks=[task("t_dep", block_kind="dependency")]),
        "b-tra": board("b-tra", tasks=[task("t_tra", block_kind="transient")]),
        "b-oth": board("b-oth", tasks=[task("t_oth")]),
        "b-rev": board("b-rev", tasks=[task("t_rev", status="review")]),
        "b-ext": board("b-ext", tasks=[task("t_ext", status="scheduled",
                                            scheduled_until=FIXED_NOW + 100_000)]),
        "b-over": board("b-over", tasks=[task("t_over", status="scheduled",
                                              scheduled_until=FIXED_NOW - 1_000)]),
        "b-todo": board("b-todo", tasks=[task("t_todo", status="todo")]),
        "b-tri": board("b-tri", tasks=[task("t_tri", status="triage"),
                                       task("t_tri_cap", status="triage",
                                            block_kind="capability")]),
    }
    with inbox(boards) as h:
        data = h.json()
        by_id = {i["id"]: i for i in data["items"]}

        assert by_id["t_cap"]["reason_kind"] == "needs_decision"
        assert by_id["t_cap"]["actionable"] is True
        assert by_id["t_cap"]["reason_label_fr"] == "à décider"
        assert by_id["t_cap"]["tier"] == 1

        assert by_id["t_ans"]["reason_kind"] == "needs_answer"
        assert by_id["t_ans"]["reason_label_fr"] == "à répondre"
        assert by_id["t_ans"]["recommended_action"] == "comment_then_unblock_v2"

        assert by_id["t_dep"]["reason_kind"] == "technical_blocked"
        assert by_id["t_tra"]["reason_kind"] == "technical_blocked"
        assert by_id["t_dep"]["actionable"] is False
        assert by_id["t_dep"]["tier"] == 5

        # blocked without a block_kind: explicit "other" bucket, never guessed
        assert by_id["t_oth"]["reason_kind"] == "other"
        assert by_id["t_oth"]["actionable"] is False
        assert by_id["t_oth"]["reason_label_fr"] == "Autres"
        assert by_id["t_oth"]["recommended_action"] == "open_card"
        assert by_id["t_oth"]["tier"] == 6

        assert by_id["t_rev"]["reason_kind"] == "needs_review"
        assert by_id["t_rev"]["reason_label_fr"] == "à relire"
        assert by_id["t_rev"]["actionable"] is True

        assert by_id["t_ext"]["reason_kind"] == "external_wait"
        assert by_id["t_ext"]["actionable"] is False
        assert by_id["t_ext"]["next_due"] == FIXED_NOW + 100_000

        assert by_id["t_over"]["reason_kind"] == "technical_blocked"
        assert by_id["t_over"]["next_due"] == FIXED_NOW - 1_000

        assert "t_todo" not in by_id
        assert "t_tri" not in by_id
        assert by_id["t_tri_cap"]["reason_kind"] == "needs_decision"


def test_free_text_never_changes_the_classification():
    """Measured 2026-12-14: a substring cascade over the whole card history put a
    live card blocked on Google Play into technical_blocked because a sweep
    comment said "worker libry". Free text must not move a card's tier."""
    boards = {
        "b-x": board(
            "b-x",
            tasks=[task("t_ans", block_kind="needs_input",
                        body="capability headless décision ro arbitrage"),
                   task("t_oth", body="capability headless décision ro arbitrage")],
            events=[event("t_ans", "blocked", {"kind": "capability",
                                               "reason": "écriture protégée"}),
                    event("t_oth", "blocked", {"reason": "initial_status"})],
            comments=[comment("t_ans", "sérialisation globale : un seul worker libry"),
                      comment("t_oth", "sérialisation globale : un seul worker libry")]),
    }
    with inbox(boards) as h:
        by_id = {i["id"]: i for i in h.json()["items"]}
    # needs_input stays needs_answer even when comments shout serialization/decision
    assert by_id["t_ans"]["reason_kind"] == "needs_answer"
    # a NULL block_kind stays "other" even when the body cites capability/headless
    assert by_id["t_oth"]["reason_kind"] == "other"


def test_scheduled_without_deadline_lands_in_other():
    boards = {"b-x": board("b-x", tasks=[task("t_nodue", status="scheduled")])}
    with inbox(boards) as h:
        assert item(h.json(), "t_nodue")["reason_kind"] == "other"


# --------------------------------------------------------------------------
# Parent gating / actionable
# --------------------------------------------------------------------------

def test_parent_gate_makes_item_non_actionable():
    boards = {"b-gate": board(
        "b-gate",
        tasks=[task("t_parent", status="todo"), task("t_child", block_kind="needs_input")],
        events=[event("t_child", "blocked", {"kind": "capability",
                                            "reason": "écriture protégée"})],
        links=[("t_parent", "t_child")])}
    with inbox(boards) as h:
        data = h.json()
        it = item(data, "t_child")
        assert it["reason_kind"] == "needs_answer"
        assert it["actionable"] is False
        assert (it["parents_open"], it["parents_total"]) == (1, 1)
        assert it["recommended_action"] == "open_card"
        assert it["impact_children"] == 0


def test_actionable_needs_decision_and_sorts_first():
    boards = {
        "b-act": board(
            "b-act",
            tasks=[task("t_parent", status="done"),
                   task("t_child", block_kind="needs_input")],
            events=[event("t_child", "blocked", {"kind": "capability",
                                                "reason": "headless"})],
            links=[("t_parent", "t_child")]),
        "b-tec": board(
            "b-tec",
            tasks=[task("t_tec", priority=99)],
            comments=[comment("t_tec", "sérialisation globale")]),
    }
    with inbox(boards) as h:
        data = h.json()
        child = item(data, "t_child")
        assert child["actionable"] is True
        assert child["recommended_action"] == "comment_then_unblock_v2"
        assert (child["parents_open"], child["parents_total"]) == (0, 1)
        assert [i["id"] for i in data["items"]] == ["t_child", "t_tec"]
        assert data["counts"]["actionable"] == 1


# --------------------------------------------------------------------------
# Whitelist / secrecy / title bound
# --------------------------------------------------------------------------

def test_item_whitelist_is_exact():
    boards = {"b-x": board(
        "b-x",
        tasks=[task("t_x", block_kind="needs_input")],
        events=[event("t_x", "blocked", {"kind": "capability",
                                        "reason": "écriture protégée"})],
        comments=[comment("t_x", SECRET_SAMPLE)])}
    with inbox(boards) as h:
        data = h.json()
        assert data["items"], "fixture must produce at least one item"
        for it in data["items"]:
            assert set(it) == ALLOWED_ITEM_KEYS, set(it) ^ ALLOWED_ITEM_KEYS
            assert it["reason_kind"] in plugin_api._INBOX_REASON_KINDS
            assert it["reason_label_fr"] == plugin_api._INBOX_LABEL_FR[it["reason_kind"]]
            assert it["tier"] == plugin_api._INBOX_TIER[it["reason_kind"]]
            assert it["recommended_action"] in {
                plugin_api._INBOX_RECOMMENDED[k] for k in plugin_api._INBOX_REASON_KINDS
            } | {"open_card"}


def test_no_forbidden_keys_no_secret_no_free_text():
    boards = {"b-x": board(
        "b-x",
        tasks=[task("t_x", body="SECRET_BODY " + SECRET_SAMPLE)],
        comments=[comment("t_x", "comment " + SECRET_SAMPLE)],
        events=[event("t_x", "blocked", {"reason": "initial_status",
                                        "path": "C:/secret/path",
                                        "session": "s-1",
                                        "token": "zzz"})],
        runs=[run("t_x", outcome="completed")],
        links=[("t_x", "t_child")])}
    with inbox(boards) as h:
        data = h.json()
    blob = json.dumps(data, ensure_ascii=False).lower()
    for forbidden in (
        "should_not_leak", "sk-abcdef123", "base_url", "internal.example",
        "c:/secret", "s-1", "zzz", "metadata", "payload", "summary",
        "result", "body", "secret_body", "comment sk-",
    ):
        assert forbidden not in blob, f"forbidden text/marker leaked: {forbidden!r}"
    # structural: no forbidden key at any depth, including inside items
    forbidden_keys = {"body", "result", "comments", "payload", "metadata",
                      "summary", "error", "log", "args", "stack",
                      "claim_lock", "worker_pid", "base_url", "token",
                      "secret", "password", "api_key"}

    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                assert k not in forbidden_keys, f"forbidden key {k}"
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(data)


def test_title_capped_at_90_chars():
    boards = {"b-x": board("b-x", tasks=[task("t_x", title="x" * 200)])}
    with inbox(boards) as h:
        it = item(h.json(), "t_x")
        assert it["title"] == "x" * 90


def test_waiting_fields_and_structured_next_due():
    boards = {"b-x": board(
        "b-x",
        tasks=[task("t_wait", created_at=FIXED_NOW - 5_000,
                   scheduled_until=FIXED_NOW - 1_000)],
        events=[event("t_wait", "blocked", {"reason": "initial_status"},
                       created_at=FIXED_NOW - 3_000)],
        comments=[comment("t_wait", "sérialisation")])}
    with inbox(boards) as h:
        it = item(h.json(), "t_wait")
        assert it["waiting_since"] == FIXED_NOW - 3_000
        assert it["waiting_age_s"] == 3_000
        assert it["last_activity_at"] == FIXED_NOW - 3_000
        assert it["next_due"] == FIXED_NOW - 1_000
        assert it["parents_open"] == 0 and it["parents_total"] == 0


# --------------------------------------------------------------------------
# Ordering / counts / candidate filtering
# --------------------------------------------------------------------------

def test_ordering_is_documented_lexicographic_order():
    boards = {
        "b-dec": board("b-dec", tasks=[task("t_dec", priority=0,
                                            block_kind="capability")]),
        "b-ext": board("b-ext", tasks=[task("t_ext", status="scheduled",
                                            scheduled_until=FIXED_NOW + 100_000,
                                            priority=50)]),
        "b-tec": board("b-tec", tasks=[task("t_tec", priority=99)]),
    }
    with inbox(boards) as h:
        data = h.json()

    def key(it):
        return (it["tier"], 0 if it["actionable"] else 1,
                -(it["waiting_age_s"] or 0), -it["impact_children"],
                -it["priority"], it["board"].lower(), it["id"])

    assert [i["id"] for i in data["items"]] == ["t_dec", "t_ext", "t_tec"]
    assert [key(i) for i in data["items"]] == sorted(key(i) for i in data["items"])


def test_counts_match_items_and_kind_enum_is_closed():
    boards = {
        "b-a": board("b-a", tasks=[task("t_a", block_kind="needs_input")],
                    events=[event("t_a", "blocked",
                                  {"kind": "capability",
                                   "reason": "écriture protégée"})]),
        "b-b": board("b-b", tasks=[task("t_b")],
                    comments=[comment("t_b", "sérialisation globale")]),
    }
    with inbox(boards) as h:
        data = h.json()
    assert set(data["counts"]["by_reason_kind"]) == set(plugin_api._INBOX_REASON_KINDS)
    assert sum(data["counts"]["by_reason_kind"].values()) == len(data["items"])
    assert data["counts"]["actionable"] == sum(1 for i in data["items"] if i["actionable"])


def test_todo_excluded_scheduled_parked_or_overdue_included():
    boards = {"b-x": board(
        "b-x",
        tasks=[task("t_todo", status="todo"),
               task("t_future", status="scheduled",
                    scheduled_until=FIXED_NOW + 100_000),
               task("t_over", status="scheduled",
                    scheduled_until=FIXED_NOW - 1_000)])}
    with inbox(boards) as h:
        by_id = {i["id"]: i for i in h.json()["items"]}
    assert "t_todo" not in by_id
    assert by_id["t_future"]["reason_kind"] == "external_wait"
    assert by_id["t_over"]["reason_kind"] == "technical_blocked"


# --------------------------------------------------------------------------
# Error isolation / all_failed / cap / GET-only
# --------------------------------------------------------------------------

def test_board_error_isolation_uses_audit_envelope_keys():
    good = board("b-good", tasks=[task("t_good")])
    with inbox({"b-good": good, "b-bad": None}) as h:
        data = h.json()
    assert [i["id"] for i in data["items"]] == ["t_good"]
    assert data["boards_read"] == ["b-good"]
    assert len(data["errors"]) == 1
    err = data["errors"][0]
    assert set(err) == {"board", "detail_court"}
    assert err["board"] == "b-bad"
    assert err["detail_court"]
    assert data["all_failed"] is False


def test_all_failed_only_when_every_board_fails():
    with inbox({"b1": None, "b2": None}) as h:
        data = h.json()
    assert data["items"] == []
    assert data["all_failed"] is True
    assert {e["board"] for e in data["errors"]} == {"b1", "b2"}


def test_candidate_cap_skips_board_whole_never_partial():
    tasks = [task(f"t{i:03d}") for i in range(201)]
    boards = {"b-big": board("b-big", tasks=tasks),
              "b-small": board("b-small", tasks=[task("t_ok")])}
    with inbox(boards) as h:
        data = h.json()
    assert "b-big" not in data["boards_read"]
    assert any(e["board"] == "b-big" and "more than 200" in e["detail_court"]
               for e in data["errors"])
    assert "t_ok" in {i["id"] for i in data["items"]}
    assert not any(i["id"].startswith("t0") for i in data["items"])


def test_impact_children_counts_only_open_descendants():
    boards = {"b-x": board(
        "b-x",
        tasks=[task("t_root", block_kind="needs_input"),
               task("t_child_open", status="todo"),
               task("t_child_done", status="done"),
               task("t_grandchild", status="todo"),
               task("t_parent_done", status="done")],
        comments=[comment("t_root", "sérialisation globale")],
        links=[("t_parent_done", "t_root"),
               ("t_root", "t_child_open"),
               ("t_root", "t_child_done"),
               ("t_child_open", "t_grandchild")])}
    with inbox(boards) as h:
        it = item(h.json(), "t_root")
        assert it["impact_children"] == 2  # child_open + grandchild; child_done closed
        assert (it["parents_open"], it["parents_total"]) == (0, 1)


def test_failure_class_comes_from_the_server_classifier():
    boards = {"b-x": board(
        "b-x",
        tasks=[task("t_timeout"), task("t_tech")],
        runs=[run("t_timeout", outcome="timed_out", status="timed_out",
                  error="elapsed 5411s > limit 5400s"),
              run("t_tech", outcome="completed")],
        comments=[comment("t_tech", "sérialisation globale")])}
    with inbox(boards) as h:
        data = h.json()
        by_id = {i["id"]: i for i in data["items"]}
        assert by_id["t_timeout"]["failure_class"] in plugin_api._FAILURE_CLASSES
        assert by_id["t_tech"]["failure_class"] is None


def test_router_exposes_no_write_route():
    write_methods = {"POST", "PUT", "PATCH", "DELETE"}
    write_routes = [
        r.path for r in plugin_api.router.routes
        if write_methods & set(getattr(r, "methods", set()) or set())
    ]
    assert write_routes == [], write_routes
    ro_inbox = [r for r in plugin_api.router.routes
                if getattr(r, "path", "") == "/ro-inbox"]
    assert len(ro_inbox) == 1 and ro_inbox[0].methods == {"GET"}


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # test harness
                failures += 1
                print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    total = sum(1 for n, f in globals().items()
                if n.startswith("test_") and callable(f))
    print(f"\nSUMMARY {total - failures}/{total} passed")
    raise SystemExit(1 if failures else 0)