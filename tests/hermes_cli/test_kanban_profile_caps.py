"""``kanban.max_in_progress_per_profile``: per-profile map and host-level counting.

The cap accepts an int (same cap for every profile) or ``{profile: int}`` with
an optional ``"*"`` default, and counts each profile's running tasks across
EVERY board, so it bounds a profile's total concurrent runs (cost control)
rather than its runs per board.
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_profile_caps as kpc
from hermes_cli.kanban_db_profile_caps import ProfileCaps


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture(autouse=True)
def _fresh_warnings(monkeypatch):
    monkeypatch.setattr(kpc, "_warned", set())


def _ready(conn: sqlite3.Connection, assignee: str, n: int) -> None:
    for i in range(n):
        kb.create_task(conn, title=f"{assignee}-{i}", assignee=assignee)


def _run(conn: sqlite3.Connection, assignee: str) -> str:
    tid = kb.create_task(conn, title=f"busy-{assignee}", assignee=assignee)
    assert kb.claim_task(conn, tid) is not None
    return tid


def _spawned_by(res) -> dict[str, int]:
    out: dict[str, int] = {}
    for _tid, who, _ws in res.spawned:
        out[who] = out.get(who, 0) + 1
    return out


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw, expected", [
    (None, None),
    (2, ProfileCaps(default=2)),
    ("3", ProfileCaps(default=3)),
    ({"coder": 2, "*": 4}, ProfileCaps(default=4, by_profile={"coder": 2})),
    ({"coder": 2}, ProfileCaps(by_profile={"coder": 2})),
    # ``default`` is a real profile name in every home, not a wildcard.
    ({"default": 1}, ProfileCaps(by_profile={"default": 1})),
])
def test_parse_accepts_int_and_mapping(raw, expected):
    assert kpc.parse_profile_caps(raw) == expected


def test_invalid_map_entries_are_dropped_with_a_warning(caplog):
    caplog.set_level(logging.WARNING, logger="hermes_cli.kanban_db")
    caps = kpc.parse_profile_caps(
        {"coder": 2, "bad": 0, "typo": True, "words": "lots", "": 3, "*": 1},
    )
    assert caps == ProfileCaps(default=1, by_profile={"coder": 2})
    assert caps is not None
    # A dropped entry falls back to the "*" cap, never to "uncapped".
    assert caps.cap_for("bad") == 1
    for key in ("bad", "typo", "words"):
        assert any(repr(key) in r.getMessage() for r in caplog.records), key


@pytest.mark.parametrize("raw", [0, -1, "lots", {"x": 0}, {}, {"*": "none"}])
def test_a_value_with_no_usable_cap_is_not_silently_uncapped(raw, caplog):
    with pytest.raises(ValueError):
        kpc.parse_profile_caps(raw)
    caplog.set_level(logging.WARNING, logger="hermes_cli.kanban_db")
    assert kpc.resolve_profile_caps(raw) is None
    assert any("no per-profile cap applies" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def test_int_cap_still_applies_to_every_profile(kanban_home, all_assignees_spawnable):
    with kbc.connect() as conn:
        _ready(conn, "alice", 3)
        _ready(conn, "bob", 3)
        res = kbd.dispatch_once(conn, dry_run=True, max_in_progress_per_profile=2)
    assert _spawned_by(res) == {"alice": 2, "bob": 2}
    assert sorted(who for _t, who, _n in res.skipped_per_profile_capped) == ["alice", "bob"]


def test_map_caps_named_profiles_and_star_covers_the_rest(kanban_home, all_assignees_spawnable):
    with kbc.connect() as conn:
        _ready(conn, "alice", 3)
        _ready(conn, "bob", 3)
        _ready(conn, "carol", 3)
        res = kbd.dispatch_once(
            conn, dry_run=True, max_in_progress_per_profile={"alice": 1, "*": 2},
        )
    assert _spawned_by(res) == {"alice": 1, "bob": 2, "carol": 2}


def test_map_without_star_leaves_unnamed_profiles_uncapped(kanban_home, all_assignees_spawnable):
    with kbc.connect() as conn:
        _ready(conn, "alice", 3)
        _ready(conn, "bob", 3)
        res = kbd.dispatch_once(conn, dry_run=True, max_in_progress_per_profile={"alice": 1})
    assert _spawned_by(res) == {"alice": 1, "bob": 3}


def test_a_profile_running_on_another_board_is_capped_here(kanban_home, all_assignees_spawnable):
    kb.create_board("second")
    with kbc.connect(board="second") as conn:
        _run(conn, "alice")
        _run(conn, "alice")
        _run(conn, "bob")

    with kbc.connect() as conn:
        _ready(conn, "alice", 2)
        _ready(conn, "bob", 2)
        res = kbd.dispatch_once(
            conn, dry_run=True, max_in_progress_per_profile={"alice": 2, "bob": 2},
        )

    # alice already uses both her slots on "second"; bob has one left.
    assert _spawned_by(res) == {"bob": 1}
    capped = {(who, current) for _tid, who, current in res.skipped_per_profile_capped}
    assert capped == {("alice", 2), ("bob", 2)}


def test_cross_board_cap_also_applies_to_the_int_form(kanban_home, all_assignees_spawnable):
    kb.create_board("second")
    with kbc.connect(board="second") as conn:
        _run(conn, "alice")
    with kbc.connect() as conn:
        _ready(conn, "alice", 2)
        res = kbd.dispatch_once(conn, dry_run=True, max_in_progress_per_profile=1)
    assert res.spawned == []


def test_review_reservation_sees_runs_on_other_boards(
    kanban_home, all_assignees_spawnable, monkeypatch,
):
    """A review row whose assignee is at cap via ANOTHER board's run cannot use the
    reserved slot, so the reservation must not starve the ready lane."""
    import hermes_cli.config as cfgmod
    monkeypatch.setattr(cfgmod, "load_config", lambda *a, **k: {"kanban": {"review_dispatch": True}})
    kb.create_board("second")
    with kbc.connect(board="second") as conn:
        _run(conn, "reviewer")

    with kbc.connect() as conn:
        ready_id = kb.create_task(conn, title="ready", assignee="alice")
        review_id = kb.create_task(conn, title="review-me", assignee="reviewer")
        conn.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (review_id,))
        res = kbd.dispatch_once(
            conn, dry_run=True, max_in_progress=2,
            max_in_progress_per_profile={"reviewer": 1, "*": 2},
        )

    # Host budget 2 minus the run on "second" leaves one slot: it goes to the ready card.
    assert [tid for tid, _w, _ws in res.spawned] == [ready_id]


def test_cli_dispatch_reports_the_resolved_cap(kanban_home, all_assignees_spawnable, monkeypatch, capsys):
    from hermes_cli import kanban_ops
    cfg = {"kanban": {"max_in_progress_per_profile": {"alice": 1, "*": 5}}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)
    with kbc.connect() as conn:
        _ready(conn, "alice", 2)

    kanban_ops._cmd_dispatch(argparse.Namespace(dry_run=True, max=None, failure_limit=2, json=True))

    out = json.loads(capsys.readouterr().out)
    assert [(e["assignee"], e["current"], e["cap"]) for e in out["skipped_per_profile_capped"]] == [
        ("alice", 1, 1),
    ]


def test_standalone_daemon_applies_the_per_profile_map(kanban_home, monkeypatch):
    import threading

    import hermes_cli.config as cfgmod
    monkeypatch.setattr(
        cfgmod, "load_config_readonly",
        lambda: {"kanban": {"max_in_progress_per_profile": {"alice": 1}}},
    )
    captured: dict = {}
    stop = threading.Event()

    def fake_dispatch_once(conn, **kwargs):
        captured.update(kwargs)
        return kb.DispatchResult()

    monkeypatch.setattr(kbd, "dispatch_once", fake_dispatch_once)
    kbd.run_daemon(interval=0.01, stop_event=stop, on_tick=lambda _res: stop.set())

    assert captured["max_in_progress_per_profile"] == ProfileCaps(by_profile={"alice": 1})
