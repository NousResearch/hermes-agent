"""Preflight for a card's ``skills`` tag against the assignee's installed tree.

A phantom tag used to be a silent death sentence: the worker exited rc=1 with
empty output (the owner-gateway refuses the launch as ``unknown_skill``), the
dispatcher retried and gave up, and the board log named nothing. Create now
refuses a phantom tag; dispatch claims a pre-existing phantom card, writes a
visible ``worker_skill_missing`` event naming the skill, and refuses the spawn
when nothing listed resolves. Cards without a tag, or with a fully resolving
one, dispatch exactly as before (regression pins).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.fixture()
def isolated_kanban_home(tmp_path, monkeypatch):
    test_home = tmp_path / ".hermes"
    test_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(test_home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    from hermes_cli import kanban_db
    yield kanban_db, test_home


def _fake_spawn(*args, **kwargs):
    return 12345


def _capture_spawn(seen):
    def _spawn(task, workspace, **kwargs):
        seen.append(task)
        return 12345
    return _spawn


def _patch_resolver(monkeypatch, resolve):
    from hermes_cli import kanban_worker_preflight as preflight
    monkeypatch.setattr(preflight, "unresolved_profile_skills", resolve)


def _events(conn, task_id, kind):
    return [json.loads(row["payload"]) for row in conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = ?",
        (task_id, kind),
    )]


# -- create-time refusal ------------------------------------------------------

def test_create_refuses_phantom_skill_and_names_it(isolated_kanban_home, monkeypatch):
    kb, _home = isolated_kanban_home
    _patch_resolver(monkeypatch, lambda profile, skills: sorted(skills))
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        with pytest.raises(ValueError, match="ghost"):
            kb.create_task(conn, title="doomed", assignee="worker", skills=["ghost"])
        assert conn.execute("SELECT COUNT(*) AS n FROM tasks").fetchone()["n"] == 0


def test_create_refuses_partial_phantom_too(isolated_kanban_home, monkeypatch):
    """A tag half-phantom is still a card that will lose a skill silently at
    launch — create-time is the zero-cost moment to fix it."""
    kb, _home = isolated_kanban_home
    _patch_resolver(monkeypatch, lambda profile, skills: [s for s in skills if s == "ghost"])
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        with pytest.raises(ValueError, match="'ghost'"):
            kb.create_task(conn, title="half", assignee="worker", skills=["good", "ghost"])


def test_create_passes_valid_and_absent_tags(isolated_kanban_home, monkeypatch):
    """Regression pin: no tag never consults the resolver; all-resolving creates."""
    kb, _home = isolated_kanban_home
    def _never(profile, skills):
        raise AssertionError("resolver must not run without a skills tag")
    _patch_resolver(monkeypatch, _never)
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        none_id = kb.create_task(conn, title="no-tag", assignee="worker")
        assert conn.execute("SELECT skills FROM tasks WHERE id = ?", (none_id,)).fetchone()["skills"] is None
    _patch_resolver(monkeypatch, lambda profile, skills: [])
    with kbc.connect_closing() as conn:
        ok_id = kb.create_task(conn, title="valid", assignee="worker", skills=["github-pr-workflow"])
    with kbc.connect_closing() as conn:
        assert json.loads(conn.execute("SELECT skills FROM tasks WHERE id = ?", (ok_id,)).fetchone()["skills"]) == ["github-pr-workflow"]


# -- claim-time: no silent dispatch of a doomed worker ------------------------

def _phantom_card(kb, skills, monkeypatch, resolve=None):
    """Create a card with the resolver patched from the start — create-time
    validation would (correctly) refuse these cards otherwise."""
    if skills:
        _patch_resolver(monkeypatch, resolve or (lambda profile, tags: []))
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        return kb.create_task(conn, title="phantom-tag", assignee="default", skills=skills)


def test_claim_of_phantom_card_surfaces_named_reason_and_never_spawns(isolated_kanban_home, monkeypatch):
    kb, _home = isolated_kanban_home
    task_id = _phantom_card(kb, ["ghost-skill"], monkeypatch)
    _patch_resolver(monkeypatch, lambda profile, skills: sorted(skills))
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    seen = []
    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(conn, spawn_fn=_capture_spawn(seen), dry_run=False)
    assert seen == [] and res.spawned == []
    with kbc.connect_closing() as conn:
        evs = _events(conn, task_id, "worker_skill_missing")
        row = conn.execute(
            "SELECT claim_lock, consecutive_failures FROM tasks WHERE id = ?", (task_id,)).fetchone()
    assert evs == [{"skills": ["ghost-skill"], "fatal": True}]
    assert row["claim_lock"] is None          # claim released, not left dangling
    assert row["consecutive_failures"] == 1   # charged as a spawn failure, with the named error


def test_phantom_event_is_written_once_across_ticks(isolated_kanban_home, monkeypatch):
    kb, _home = isolated_kanban_home
    task_id = _phantom_card(kb, ["ghost-skill"], monkeypatch)
    _patch_resolver(monkeypatch, lambda profile, skills: sorted(skills))
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    for _ in range(2):
        with kbc.connect_closing() as conn:
            kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=False)
    with kbc.connect_closing() as conn:
        assert len(_events(conn, task_id, "worker_skill_missing")) == 1


def test_partial_miss_still_spawns_and_warns_by_name(isolated_kanban_home, monkeypatch):
    """One good tag among phantoms: the launch loads the good one and warns,
    as the CLI does — the card must dispatch, with the miss on the record."""
    kb, _home = isolated_kanban_home
    task_id = _phantom_card(kb, ["good-skill", "ghost-skill"], monkeypatch)
    _patch_resolver(monkeypatch, lambda profile, skills: [s for s in skills if s == "ghost-skill"])
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    seen = []
    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(conn, spawn_fn=_capture_spawn(seen), dry_run=False)
    assert [t[0] for t in res.spawned] == [task_id]
    assert [t.id for t in seen] == [task_id]
    with kbc.connect_closing() as conn:
        evs = _events(conn, task_id, "worker_skill_missing")
    assert evs == [{"skills": ["ghost-skill"], "fatal": False}]


def test_card_without_tag_dispatches_untouched(isolated_kanban_home, monkeypatch):
    """Regression pin: the resolver never runs and no event appears for a card
    with no skills tag."""
    kb, _home = isolated_kanban_home
    task_id = _phantom_card(kb, None, monkeypatch)

    def _never(profile, skills):
        raise AssertionError("resolver must not run for a card without a skills tag")
    _patch_resolver(monkeypatch, _never)
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=False)
    assert [t[0] for t in res.spawned] == [task_id]
    with kbc.connect_closing() as conn:
        assert _events(conn, task_id, "worker_skill_missing") == []


def test_valid_tags_dispatch_untouched(isolated_kanban_home, monkeypatch):
    kb, _home = isolated_kanban_home
    task_id = _phantom_card(kb, ["sdlc-review"], monkeypatch)
    _patch_resolver(monkeypatch, lambda profile, skills: [])
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli import kanban_db_dispatch as kbd
    with kbc.connect_closing() as conn:
        res = kbd.dispatch_once(conn, spawn_fn=_fake_spawn, dry_run=False)
    assert [t[0] for t in res.spawned] == [task_id]


# -- the review-lane sdlc-review injection moved into the guard: behavior pin --

def test_review_lane_still_force_loads_sdlc_review(isolated_kanban_home, monkeypatch):
    kb, _home = isolated_kanban_home
    _patch_resolver(monkeypatch, lambda profile, skills: [])
    from hermes_cli import kanban_db_connect as kbc
    with kbc.connect_closing() as conn:
        kb.create_board(slug="default", name="Test")
        task_id = kb.create_task(conn, title="review me", assignee="default", skills=["pdf"])
        claimed = kb.claim_task(conn, task_id)
    from hermes_cli import kanban_db_dispatch as kbd
    from hermes_cli.kanban_worker_preflight import guard_launch_skills
    result = kbd.DispatchResult()
    with kbc.connect_closing() as conn:
        refused = guard_launch_skills(conn, claimed, "review", result, board=None, failure_limit=3)
    assert refused is False
    assert claimed.skills == ["pdf", "sdlc-review"]
