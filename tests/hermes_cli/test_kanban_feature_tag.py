"""Feature tag on kanban cards: nullable ``tasks.feature`` slug column, explicit
create, inheritance through ``--parent`` creates and triage decomposition,
conflicting-parents rejection, and the specifier/decomposer prompt surfaces.

Card t_50207eb5. Every card that builds one feature carries the same short
feature tag so code can group a feature's cards and PRs.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_graph as kbg


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


# ---------------------------------------------------------------------------
# Migration
# ---------------------------------------------------------------------------

def test_migration_adds_feature_column_to_legacy_board(tmp_path, monkeypatch):
    """A board created before the feature column gains it on open, and pre-
    existing rows survive with feature=None."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db = kb.kanban_db_path()
    db.parent.mkdir(parents=True, exist_ok=True)
    legacy = sqlite3.connect(db)
    # v1-shaped tasks table without the feature column (minimal column set).
    legacy.execute(
        "CREATE TABLE tasks ("
        "  id TEXT PRIMARY KEY,"
        "  title TEXT NOT NULL,"
        "  body TEXT,"
        "  assignee TEXT,"
        "  status TEXT NOT NULL,"
        "  priority INTEGER DEFAULT 0,"
        "  created_by TEXT,"
        "  created_at INTEGER NOT NULL,"
        "  workspace_kind TEXT NOT NULL DEFAULT 'scratch',"
        "  workspace_path TEXT,"
        "  claim_lock TEXT,"
        "  claim_expires INTEGER"
        ")"
    )
    legacy.execute(
        "INSERT INTO tasks (id, title, status, created_at) "
        "VALUES ('legacy01', 'old card', 'todo', 1)"
    )
    legacy.commit()
    legacy.close()

    with kbc.connect_closing() as conn:
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(tasks)")}
        assert "feature" in cols
        task = kb.get_task(conn, "legacy01")
    assert task is not None
    assert task.title == "old card"
    assert task.feature is None


# ---------------------------------------------------------------------------
# Create
# ---------------------------------------------------------------------------

def test_create_task_sets_and_normalizes_feature(kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="ship the tag", feature="ChangeLog ")
        plain = kb.create_task(conn, title="untagged")
    assert kb.get_task(conn, tid).feature == "changelog"
    assert kb.get_task(conn, plain).feature is None


@pytest.mark.parametrize("bad", ["two words", "UPPER CASE", "-leading", "x" * 65, "sl/ash"])
def test_create_task_rejects_bad_feature(kanban_home, bad):
    with kbc.connect() as conn:
        with pytest.raises(ValueError, match="feature"):
            kb.create_task(conn, title="nope", feature=bad)


# ---------------------------------------------------------------------------
# Inheritance through --parent creates
# ---------------------------------------------------------------------------

def test_child_inherits_parent_feature(kanban_home):
    with kbc.connect() as conn:
        parent = kb.create_task(conn, title="feature root", feature="changelog")
        child = kb.create_task(conn, title="child", parents=[parent])
        tagged_child = kb.create_task(
            conn, title="explicit child", parents=[parent], feature="other"
        )
    assert kb.get_task(conn, child).feature == "changelog"
    # Explicitly set on the child: the parent's tag does not override it.
    assert kb.get_task(conn, tagged_child).feature == "other"


def test_conflicting_parents_rejected(kanban_home):
    with kbc.connect() as conn:
        pa = kb.create_task(conn, title="alpha work", feature="alpha")
        pb = kb.create_task(conn, title="beta work", feature="beta")
    with kbc.connect() as conn:
        with pytest.raises(ValueError, match="alpha.*beta|beta.*alpha"):
            kb.create_task(conn, title="ambiguous child", parents=[pa, pb])
        # The ambiguous parents are the error even when a feature is given.
        with pytest.raises(ValueError, match="feature"):
            kb.create_task(conn, title="explicit too", parents=[pa, pb], feature="gamma")


def test_parents_agreeing_or_untagged_inherit(kanban_home):
    with kbc.connect() as conn:
        pa = kb.create_task(conn, title="a", feature="alpha")
        pb = kb.create_task(conn, title="b", feature="alpha")
        pc = kb.create_task(conn, title="c")  # untagged parent is no objection
        kid = kb.create_task(conn, title="kid", parents=[pa, pb, pc])
    assert kb.get_task(conn, kid).feature == "alpha"


# ---------------------------------------------------------------------------
# Inheritance through triage decomposition
# ---------------------------------------------------------------------------

def _fanout_reply():
    return (
        '{"fanout": true, "rationale": "two steps", "tasks": ['
        '{"title": "one", "body": "b1", "assignee": null, "parents": []},'
        '{"title": "two", "body": "b2", "assignee": null, "parents": [0]}'
        "]}"
    )


def _decompose(monkeypatch, conn, root_id, reply=_fanout_reply):
    from hermes_cli import kanban_decompose as kd
    monkeypatch.setattr(kd, "_build_roster", lambda: ([], set()))
    monkeypatch.setattr(kd, "_resolve_profile_from_cfg", lambda cfg, key, **kw: "worker")
    monkeypatch.setattr(kd, "_call_aux", lambda *a, **k: (reply(), ""))
    return kd.decompose_task(root_id)


def test_decompose_children_inherit_root_feature(monkeypatch, kanban_home):
    with kbc.connect() as conn:
        root = kb.create_task(conn, title="rough idea", assignee="worker", triage=True,
                              feature="changelog")
    outcome = _decompose(monkeypatch, None, root)
    assert outcome.ok, outcome.reason
    assert outcome.child_ids
    with kbc.connect() as conn:
        assert [kb.get_task(conn, cid).feature for cid in outcome.child_ids] == [
            "changelog", "changelog",
        ]


def test_decompose_kernel_child_can_override_feature(kanban_home):
    # The per-child override is the kernel contract (dashboard / orchestrator
    # callers); the LLM decomposer prompt deliberately never emits one.
    from hermes_cli.kanban_db_graph import decompose_triage_task
    with kbc.connect() as conn:
        root = kb.create_task(conn, title="rough", triage=True, feature="changelog")
        kids = decompose_triage_task(
            conn, root, root_assignee="worker",
            children=[
                {"title": "one", "feature": "other"},
                {"title": "two", "parents": [0]},
            ],
        )
        assert kids
        feats = {kb.get_task(conn, cid).feature for cid in kids}
    assert feats == {"other", "changelog"}
    # A malformed override aborts the whole fan-out atomically (root untouched).
    with kbc.connect() as conn:
        root2 = kb.create_task(conn, title="rough2", triage=True, feature="changelog")
        with pytest.raises(ValueError, match="feature"):
            decompose_triage_task(
                conn, root2, root_assignee="worker",
                children=[{"title": "ok"}, {"title": "bad", "feature": "Two Words!"}],
            )
        root2_task = kb.get_task(conn, root2)
        assert root2_task.status == "triage"
        assert root2_task.feature == "changelog"


def test_decompose_without_feature_stays_untagged(monkeypatch, kanban_home):
    with kbc.connect() as conn:
        root = kb.create_task(conn, title="rough", assignee="worker", triage=True)
    outcome = _decompose(monkeypatch, None, root)
    assert outcome.ok, outcome.reason
    assert outcome.child_ids
    with kbc.connect() as conn:
        assert [kb.get_task(conn, cid).feature for cid in outcome.child_ids] == [None, None]


# ---------------------------------------------------------------------------
# Specifier: sets the tag when absent, keeps an existing one
# ---------------------------------------------------------------------------

def _specify(monkeypatch, task_id, reply: str):
    from hermes_cli import kanban_specify as ks
    monkeypatch.setattr(ks, "_call_aux", lambda *a, **k: (reply, ""))
    return ks.specify_task(task_id)


def test_specifier_sets_feature_when_card_has_none(monkeypatch, kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="rough idea", triage=True)
    outcome = _specify(
        monkeypatch, tid,
        '{"title": "Tight", "body": "**Goal**\\nDo it.", "feature": "Changelog"}',
    )
    assert outcome.ok, outcome.reason
    with kbc.connect() as conn:
        assert kb.get_task(conn, tid).feature == "changelog"


def test_specifier_keeps_existing_feature(monkeypatch, kanban_home):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="rough idea", triage=True, feature="alpha")
    outcome = _specify(
        monkeypatch, tid,
        '{"title": "Tight", "body": "**Goal**\\nDo it.", "feature": "beta"}',
    )
    assert outcome.ok, outcome.reason
    with kbc.connect() as conn:
        assert kb.get_task(conn, tid).feature == "alpha"


def test_specifier_ignores_invalid_feature(monkeypatch, kanban_home):
    """A malformed LLM slug must not sink the whole specify pass."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="rough idea", triage=True)
    outcome = _specify(
        monkeypatch, tid,
        '{"title": "Tight", "body": "**Goal**\\nDo it.", "feature": "Two Words!"}',
    )
    assert outcome.ok, outcome.reason
    with kbc.connect() as conn:
        assert kb.get_task(conn, tid).feature is None


# ---------------------------------------------------------------------------
# Prompt surfaces: both aux prompts see the card's current feature
# ---------------------------------------------------------------------------

def test_prompt_fields_carry_current_feature(kanban_home):
    from hermes_cli.kanban_specify import _task_prompt_fields
    with kbc.connect() as conn:
        tagged = kb.get_task(conn, kb.create_task(conn, title="t", feature="alpha"))
        plain = kb.get_task(conn, kb.create_task(conn, title="t"))
    assert _task_prompt_fields(tagged)["feature"] == "alpha"
    assert _task_prompt_fields(plain)["feature"] == "(none)"


def test_decompose_user_prompt_shows_feature(monkeypatch, kanban_home):
    seen = {}

    def spy(*_a, **k):
        seen["user"] = k.get("user") or (_a[2] if len(_a) > 2 else "")
        return _fanout_reply(), ""

    with kbc.connect() as conn:
        root = kb.create_task(conn, title="rough", assignee="worker", triage=True,
                              feature="changelog")
    from hermes_cli import kanban_decompose as kd
    monkeypatch.setattr(kd, "_build_roster", lambda: ([], set()))
    monkeypatch.setattr(kd, "_resolve_profile_from_cfg", lambda cfg, key, **kw: "worker")
    monkeypatch.setattr(kd, "_call_aux", spy)
    assert kd.decompose_task(root).ok
    assert "changelog" in (seen.get("user") or "")


# ---------------------------------------------------------------------------
# List filter + CLI surface
# ---------------------------------------------------------------------------

def test_list_tasks_feature_filter(kanban_home):
    with kbc.connect() as conn:
        a = kb.create_task(conn, title="a", feature="alpha")
        kb.create_task(conn, title="b", feature="beta")
        kb.create_task(conn, title="c")
        got = kb.list_tasks(conn, feature="alpha")
    assert [t.id for t in got] == [a]


def test_cli_parser_accepts_feature_flags():
    import argparse

    from hermes_cli.kanban_parser import build_parser

    root = argparse.ArgumentParser()
    sub = root.add_subparsers(dest="command")
    kb_parser = build_parser(sub)
    ns = kb_parser.parse_args(["create", "t", "--feature", "changelog"])
    assert ns.feature == "changelog"
    ns = kb_parser.parse_args(["list", "--feature", "changelog"])
    assert ns.feature == "changelog"
    assert kb_parser.parse_args(["create", "t"]).feature is None


# ---------------------------------------------------------------------------
# Graph-module unit: normalize_feature accepts the house slug shape
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ok,expected", [
    ("changelog", "changelog"), ("  Changelog  ", "changelog"),
    ("v2.beta-1", "v2.beta-1"), ("", None), ("   ", None), (None, None),
])
def test_normalize_feature_accepts_ok_slugs(ok, expected):
    assert kbg.normalize_feature(ok) == expected
