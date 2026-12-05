"""Auto-decompose leaves ruled and held triage cards alone.

Regression for the 2026-12-05 C190/C191 incidents: the sweeper's aux prompt carries only
``task_id`` / ``title`` / ``body`` (comments are invisible to it), and a no-fan-out reply
falls back to the specify path, which replaces the title and body and promotes triage ->
todo. A card whose ruling lived in a comment was rewritten that way, and a held card was
fanned out into children that dispatched within seconds.
"""

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace

import pytest

from gateway import kanban_watchers_dispatcher as kwd
from gateway.kanban_watchers_common import _resolve_auto_decompose_skip, _to_thread_process_service


def _dispatcher():
    settings = kwd._DispatcherSettings(
        interval=60.0,
        max_spawn=None,
        max_in_progress=None,
        failure_limit=2,
        stale_timeout_seconds=0,
        reconcile_orphans=True,
        default_assignee=None,
        max_in_progress_per_profile=None,
    )
    return kwd._KanbanDispatcher(SimpleNamespace(DEFAULT_BOARD="default"), settings)


@pytest.fixture()
def board(monkeypatch, tmp_path):
    """The ``default`` board the tick sweeps (temp home under the suite's hermes_home)."""
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    # HERMES_KANBAN_DB overrides HERMES_HOME entirely. A suite run from inside a
    # kanban worker shell (or any Hermes session) inherits the live board path, so
    # without this the fixture seeds placeholder cards into the real board and the
    # auto-decompose sweeper then specifies and spawns workers on them.
    monkeypatch.delenv("HERMES_KANBAN_DB", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_WORKSPACE", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_WORKSPACES_ROOT", raising=False)
    # Same class of leak: a session-spawned shell carries the delegate guard, which
    # makes every board write raise PermissionError from inside the suite.
    monkeypatch.delenv("HERMES_DELEGATED_CHILD_CONTEXT", raising=False)
    monkeypatch.setattr(kwd, "_board_slugs", lambda kb_mod: ["default"])

    def make(title, comments=()):
        with kbc.connect_closing(board="default") as conn:
            tid = kb.create_task(conn, title=title, body="body", triage=True, assignee="default")
            for author in comments:
                kb.add_comment(conn, tid, author, "ruling text")
        return tid

    return make


def _patch_decompose(monkeypatch, ids):
    """Replace hermes_cli.kanban_decompose with a recorder; returns the call list."""
    import hermes_cli

    calls: list[str] = []

    def fake_decompose(task_id, author=None, timeout=None):
        calls.append(task_id)
        return SimpleNamespace(ok=True, fanout=False, child_ids=None, reason=None)

    fake = SimpleNamespace(list_triage_ids=lambda: list(ids), decompose_task=fake_decompose)
    monkeypatch.setitem(sys.modules, "hermes_cli.kanban_decompose", fake)
    monkeypatch.setattr(hermes_cli, "kanban_decompose", fake, raising=False)
    return calls


def test_hold_title_marker_is_skipped(monkeypatch, board):
    held = board("PERMANENT HOLD, DO NOT EXECUTE: recapture")
    plain = board("ordinary recapture card")
    calls = _patch_decompose(monkeypatch, [held, plain])
    assert asyncio.run(_to_thread_process_service(_dispatcher().auto_decompose_tick, 5)) == 1
    assert calls == [plain]


def test_ruling_comment_author_is_skipped(monkeypatch, board):
    ruled = board("recapture card", comments=("cortex",))
    plain = board("another card")
    calls = _patch_decompose(monkeypatch, [ruled, plain])
    assert asyncio.run(_to_thread_process_service(_dispatcher().auto_decompose_tick, 5)) == 1
    assert calls == [plain]


def test_skip_does_not_spend_the_per_tick_budget(monkeypatch, board):
    held_a = board("PERMANENT HOLD a")
    held_b = board("DO NOT EXECUTE b")
    plain = board("plain c")
    calls = _patch_decompose(monkeypatch, [held_a, held_b, plain])
    # per_tick=1 still reaches the first sweepable card past two held ones
    assert asyncio.run(_to_thread_process_service(_dispatcher().auto_decompose_tick, 1)) == 1
    assert calls == [plain]


def test_skip_policy_defaults_and_config_override():
    authors, patterns = _resolve_auto_decompose_skip(dict)
    assert {"cortex", "main", "brian"} <= authors
    assert any(p.search("PERMANENT HOLD") for p in patterns)
    assert any(p.search("do not execute") for p in patterns)
    assert any(p.search("DO-NOT-RUN") for p in patterns)

    authors2, patterns2 = _resolve_auto_decompose_skip(
        lambda: {
            "kanban": {
                "auto_decompose_skip_authors": "alice, Bob",
                "auto_decompose_hold_title_patterns": [r"^PARKED"],
            }
        }
    )
    assert authors2 == frozenset({"alice", "bob"})
    assert len(patterns2) == 1 and patterns2[0].search("PARKED card")


def test_policy_fails_safe_on_config_error():
    def boom():
        raise RuntimeError("config unreadable")

    authors, patterns = _resolve_auto_decompose_skip(boom)
    assert "cortex" in authors and patterns


def test_empty_skip_lists_disable_the_guards(monkeypatch, board):
    held = board("PERMANENT HOLD card")
    calls = _patch_decompose(monkeypatch, [held])
    tick = _dispatcher().auto_decompose_tick
    assert asyncio.run(
        _to_thread_process_service(
            lambda: tick(5, skip_authors=frozenset(), hold_patterns=())
        )
    ) == 1
    assert calls == [held]
