"""Cumulative per-card spend cap for Kanban dispatch (``kanban.max_card_spend_usd``).

Every run records its estimated model spend on its ``worker_result`` event.
The dispatcher sums a card's reported spend before spawning another run and
holds the card when the total reaches the cap. The states covered here, one
test class per decision:

* first run with no prior spend,
* repeat run below / at / above the cap,
* cap disabled with 0 or null,
* prior run with a missing (unknown) cost,
* recorded operator sign-off, above and below the spend,
* the dispatcher fixture: a card over its cap holds before a second run,
  while below-cap and disabled-cap cards spawn normally.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_spend as kspend

CAP = 5.0


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home: Path):
    with kbc.connect() as c:
        yield c


def _card(conn: sqlite3.Connection, title: str = "card", assignee: str = "worker") -> str:
    return kb.create_task(conn, title=title, assignee=assignee)


def _prior_run(conn: sqlite3.Connection, task_id: str, *, spent_usd=None, outcome: str = "crashed") -> int:
    """Close one prior attempt, reporting ``spent_usd`` on its worker_result event."""
    claimed = kb.claim_task(conn, task_id, claimer="fixture")
    assert claimed is not None and claimed.current_run_id is not None
    run_id = int(claimed.current_run_id)
    payload = {"pid": 1, "claim_lock": claimed.claim_lock, "exit_code": 1, "last_output": ""}
    if spent_usd is not None:
        payload["spent_usd"] = spent_usd
    with kb.write_txn(conn):
        kb._append_event(conn, task_id, "worker_result", payload, run_id=run_id)
        kb._end_run(conn, task_id, outcome=outcome, status=outcome)
        conn.execute(
            "UPDATE tasks SET status = 'ready', claim_lock = NULL, claim_expires = NULL, "
            "worker_pid = NULL WHERE id = ?",
            (task_id,),
        )
    return run_id


def _set_cap(monkeypatch: pytest.MonkeyPatch, value) -> None:
    import hermes_cli.config as cfgmod

    monkeypatch.setattr(
        cfgmod, "load_config_readonly", lambda: {"kanban": {"max_card_spend_usd": value}},
    )


def _signoff(conn: sqlite3.Connection, task_id: str, body: str, author: str = "operator") -> None:
    kb.add_comment(conn, task_id, author=author, body=body)


# ---------------------------------------------------------------------------
# The decision function
# ---------------------------------------------------------------------------


def test_first_run_with_no_prior_spend_proceeds(conn):
    tid = _card(conn)

    verdict = kspend.evaluate_card_spend(conn, tid, cap_usd=CAP)

    assert verdict.allowed is True
    assert verdict.recorded_usd == 0
    assert verdict.run_count == 0


def test_repeat_run_below_cap_proceeds(conn):
    tid = _card(conn)
    _prior_run(conn, tid, spent_usd=2.00)

    verdict = kspend.evaluate_card_spend(conn, tid, cap_usd=CAP)

    assert verdict.allowed is True
    assert float(verdict.recorded_usd) == pytest.approx(2.0)


def test_repeat_run_at_cap_holds(conn):
    tid = _card(conn)
    _prior_run(conn, tid, spent_usd=5.00)

    verdict = kspend.evaluate_card_spend(conn, tid, cap_usd=CAP)

    assert verdict.allowed is False
    reason = kspend.hold_reason(verdict)
    assert "$5.00 recorded" in reason
    assert "$5.00 cumulative spend cap" in reason or "$5.00 cap" in reason


def test_repeat_run_above_cap_holds_and_names_spend_and_cap(conn):
    tid = _card(conn)
    for amount in (4.02, 3.24, 3.16):
        _prior_run(conn, tid, spent_usd=amount)

    verdict = kspend.evaluate_card_spend(conn, tid, cap_usd=CAP)

    assert verdict.allowed is False
    assert float(verdict.recorded_usd) == pytest.approx(10.42)
    assert verdict.run_count == 3
    reason = kspend.hold_reason(verdict)
    assert "$10.42" in reason
    assert "$5.00" in reason


@pytest.mark.parametrize("cap", [None, 0.0, -1.0])
def test_disabled_cap_never_holds(conn, cap):
    tid = _card(conn)
    _prior_run(conn, tid, spent_usd=100.00)

    verdict = kspend.evaluate_card_spend(conn, tid, cap_usd=cap)

    assert verdict.allowed is True
    assert verdict.effective_cap_usd is None


def test_unknown_prior_run_cost_is_not_counted(conn):
    """A run that ended without reporting a cost is unknown, not zero and not a hold."""
    tid = _card(conn)
    reported = _prior_run(conn, tid, spent_usd=2.00)
    unknown = _prior_run(conn, tid, spent_usd=None)

    verdict = kspend.evaluate_card_spend(conn, tid, cap_usd=CAP)

    assert verdict.allowed is True
    assert float(verdict.recorded_usd) == pytest.approx(2.0)
    assert verdict.reported_runs == (reported,)
    assert verdict.unknown_runs == (unknown,)
    # With a cap the recorded spend does trip, the reason still says the other
    # run's cost is unknown rather than pretending it spent nothing.
    reason = kspend.hold_reason(kspend.evaluate_card_spend(conn, tid, cap_usd=1.0))
    assert "$2.00" in reason
    assert "1 prior run reported no cost and is not counted" in reason


def test_operator_signoff_above_recorded_spend_proceeds(conn):
    tid = _card(conn)
    _prior_run(conn, tid, spent_usd=10.42)
    _signoff(conn, tid, "spend-override: 25")

    verdict = kspend.evaluate_card_spend(conn, tid, cap_usd=CAP)

    assert verdict.allowed is True
    assert float(verdict.signoff_usd) == pytest.approx(25.0)
    assert verdict.signoff_author == "operator"
    assert float(verdict.effective_cap_usd) == pytest.approx(25.0)


def test_operator_signoff_below_recorded_spend_still_holds(conn):
    tid = _card(conn)
    _prior_run(conn, tid, spent_usd=10.42)
    _signoff(conn, tid, "spend-override: 8")

    verdict = kspend.evaluate_card_spend(conn, tid, cap_usd=CAP)

    assert verdict.allowed is False
    assert "operator sign-off approves through $8.00" in kspend.hold_reason(verdict)


def test_newest_signoff_wins(conn):
    tid = _card(conn)
    _prior_run(conn, tid, spent_usd=10.42)
    _signoff(conn, tid, "spend-override: 25")
    _signoff(conn, tid, "spend-override: 5")

    verdict = kspend.evaluate_card_spend(conn, tid, cap_usd=CAP)

    assert verdict.allowed is False
    assert float(verdict.signoff_usd) == pytest.approx(5.0)


@pytest.mark.parametrize("body", [
    "please spend-override: 25",          # not the first line's only content
    "spend-override: 25 because tests",   # trailing prose
    "spend override 25",                  # not the directive syntax
    "spend-override: 0",                  # zero approves nothing
])
def test_non_directive_comments_do_not_grant_budget(conn, body):
    tid = _card(conn)
    _prior_run(conn, tid, spent_usd=10.42)
    _signoff(conn, tid, body)

    verdict = kspend.evaluate_card_spend(conn, tid, cap_usd=CAP)

    assert verdict.allowed is False
    assert verdict.signoff_usd is None


def test_machine_authored_signoff_is_ignored(conn):
    tid = _card(conn)
    _prior_run(conn, tid, spent_usd=10.42)
    _signoff(conn, tid, "spend-override: 25", author="dispatcher")

    verdict = kspend.evaluate_card_spend(conn, tid, cap_usd=CAP)

    assert verdict.allowed is False


# ---------------------------------------------------------------------------
# Config resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("configured", "expected"), [
    (5, 5.0),
    (3, 3.0),
    ("2.5", 2.5),
    (0, None),
    (-4, None),
    (None, None),
    ("lots", kspend.DEFAULT_MAX_CARD_SPEND_USD),
    (True, kspend.DEFAULT_MAX_CARD_SPEND_USD),
])
def test_configured_max_card_spend_usd_parsing(monkeypatch, configured, expected):
    _set_cap(monkeypatch, configured)

    assert kspend.configured_max_card_spend_usd() == expected


def test_missing_key_uses_the_shipped_default(monkeypatch):
    import hermes_cli.config as cfgmod

    monkeypatch.setattr(cfgmod, "load_config_readonly", lambda: {"kanban": {}})

    assert kspend.configured_max_card_spend_usd() == kspend.DEFAULT_MAX_CARD_SPEND_USD


@pytest.mark.parametrize(("yaml_text", "expected"), [
    ("", kspend.DEFAULT_MAX_CARD_SPEND_USD),
    ("kanban:\n  max_card_spend_usd: 2.5\n", 2.5),
    ("kanban:\n  max_card_spend_usd: 0\n", None),
    ("kanban:\n  max_card_spend_usd: null\n", None),
])
def test_config_file_value_reaches_the_reader(kanban_home, yaml_text, expected):
    """The real loader (DEFAULT_CONFIG merge + YAML) drives the reader, not a stub."""
    if yaml_text:
        (kanban_home / "config.yaml").write_text(yaml_text, encoding="utf-8")

    assert kspend.configured_max_card_spend_usd() == expected


# ---------------------------------------------------------------------------
# Dispatcher: the fixture card holds before its second run
# ---------------------------------------------------------------------------


def test_fixture_card_over_cap_holds_before_second_run(conn, all_assignees_spawnable):
    """The card's acceptance check: $10.42 already spent, no second worker.

    Uses the shipped default ($5.00) — no config override in this home.
    """
    spawns: list[str] = []
    tid = _card(conn, title="Rubik's cube guide")
    _prior_run(conn, tid, spent_usd=4.02)
    _prior_run(conn, tid, spent_usd=3.24)
    _prior_run(conn, tid, spent_usd=3.16)

    res = kbd.dispatch_once(conn, spawn_fn=lambda task, _ws: spawns.append(task.id) or 4242)

    assert spawns == []
    assert res.spawned == []
    assert [task_id for task_id, _reason in res.spend_capped] == [tid]
    reason = res.spend_capped[0][1]
    assert "$10.42" in reason and "$5.00" in reason
    assert kb.get_task(conn, tid).status == "ready"
    events = [e for e in kb.list_events(conn, tid) if e.kind == "spend_capped"]
    assert len(events) == 1
    assert events[0].payload["spent_usd"] == pytest.approx(10.42)
    assert events[0].payload["cap_usd"] == pytest.approx(CAP)
    assert events[0].payload["runs"] == 3
    assert "card_spend_cap=1" in kbd.describe_suppression([res])


def test_second_run_is_held_after_one_over_cap_run(conn, all_assignees_spawnable):
    """The minimal shape of the card's check: one $6.00 run, the second never starts."""
    spawns: list[str] = []
    tid = _card(conn)
    _prior_run(conn, tid, spent_usd=6.00)

    res = kbd.dispatch_once(conn, spawn_fn=lambda task, _ws: spawns.append(task.id) or 4242)

    assert spawns == []
    assert [task_id for task_id, _reason in res.spend_capped] == [tid]
    assert "$6.00" in res.spend_capped[0][1]


def test_below_cap_fixture_starts_its_second_run(conn, monkeypatch, all_assignees_spawnable):
    spawns: list[str] = []
    tid = _card(conn)
    _prior_run(conn, tid, spent_usd=2.00)
    _set_cap(monkeypatch, CAP)

    res = kbd.dispatch_once(conn, spawn_fn=lambda task, _ws: spawns.append(task.id) or 4242)

    assert spawns == [tid]
    assert [task_id for task_id, _who, _ws in res.spawned] == [tid]
    assert res.spend_capped == []


@pytest.mark.parametrize("disabled", [0, None])
def test_disabled_cap_fixture_starts_its_second_run(conn, monkeypatch, all_assignees_spawnable, disabled):
    spawns: list[str] = []
    tid = _card(conn)
    _prior_run(conn, tid, spent_usd=50.00)
    _set_cap(monkeypatch, disabled)

    res = kbd.dispatch_once(conn, spawn_fn=lambda task, _ws: spawns.append(task.id) or 4242)

    assert spawns == [tid]
    assert res.spend_capped == []


def test_review_lane_card_over_cap_is_held_too(conn, monkeypatch, all_assignees_spawnable):
    spawns: list[str] = []
    tid = _card(conn)
    _prior_run(conn, tid, spent_usd=6.00)
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (tid,))
    _set_cap(monkeypatch, CAP)

    res = kbd.dispatch_once(conn, spawn_fn=lambda task, _ws: spawns.append(task.id) or 4242)

    assert spawns == []
    assert [task_id for task_id, _reason in res.spend_capped] == [tid]
    assert kb.get_task(conn, tid).status == "review"


def test_spend_hold_event_is_not_rewritten_every_tick(conn, monkeypatch, all_assignees_spawnable):
    tid = _card(conn)
    _prior_run(conn, tid, spent_usd=10.42)
    _set_cap(monkeypatch, CAP)

    for _ in range(3):
        kbd.dispatch_once(conn, spawn_fn=lambda task, _ws: pytest.fail("spawned over cap"))

    events = [e for e in kb.list_events(conn, tid) if e.kind == "spend_capped"]
    assert len(events) == 1


def test_signoff_comment_lets_the_next_tick_spawn(conn, monkeypatch, all_assignees_spawnable):
    spawns: list[str] = []
    tid = _card(conn)
    _prior_run(conn, tid, spent_usd=10.42)
    _set_cap(monkeypatch, CAP)
    held = kbd.dispatch_once(conn, spawn_fn=lambda task, _ws: spawns.append(task.id) or 4242)
    assert held.spawned == []

    _signoff(conn, tid, "spend-override: 25")
    spawned = kbd.dispatch_once(conn, spawn_fn=lambda task, _ws: spawns.append(task.id) or 4242)

    assert spawns == [tid]
    assert [task_id for task_id, _who, _ws in spawned.spawned] == [tid]


def test_dry_run_reports_the_hold_without_writing(conn, monkeypatch, all_assignees_spawnable):
    tid = _card(conn)
    _prior_run(conn, tid, spent_usd=10.42)
    _set_cap(monkeypatch, CAP)

    res = kbd.dispatch_once(
        conn, dry_run=True, spawn_fn=lambda task, _ws: pytest.fail("dry run spawned"),
    )

    assert [task_id for task_id, _reason in res.spend_capped] == [tid]
    assert [e for e in kb.list_events(conn, tid) if e.kind == "spend_capped"] == []


# ---------------------------------------------------------------------------
# The ledger: a run records what it spent
# ---------------------------------------------------------------------------


def test_worker_result_event_carries_estimated_spend(kanban_home, conn):
    """The gateway owner writes the run's estimated spend on its attempt event."""
    from gateway import session_kanban

    tid = _card(conn)
    claimed = kb.claim_task(conn, tid, claimer="fixture")
    assert claimed is not None and claimed.current_run_id is not None
    run_id, lock = int(claimed.current_run_id), claimed.claim_lock
    with kb.write_txn(conn):
        kb._append_event(
            conn, tid, "worker_bound",
            {"pid": os.getpid(), "claim_lock": lock, "started_at": "x"},
            run_id=run_id,
        )
    context = {"db": str(kb.kanban_db_path()), "task_id": tid, "run_id": run_id, "claim_lock": lock}

    session_kanban._record_worker_result(context, 0, "done", spent_usd=1.75)

    result = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'worker_result' "
        "AND run_id = ?", (tid, run_id),
    ).fetchone()
    assert result is not None
    assert json.loads(result["payload"])["spent_usd"] == pytest.approx(1.75)


@pytest.mark.parametrize(("recorded", "expected"), [
    (3.5, 3.5),
    (0, 0.0),
    (None, 0.0),
    ("NaN", None),
    (-2.0, None),
    ("not-a-number", None),
])
def test_session_spend_reader(recorded, expected):
    from types import SimpleNamespace

    from gateway.session_kanban import _session_spend_usd

    assert _session_spend_usd(SimpleNamespace(session_estimated_cost_usd=recorded)) == expected
