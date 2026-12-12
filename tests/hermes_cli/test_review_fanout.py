"""Reviewer fan-out tests (kanban card t_1f2a243c).

Acceptance criteria proven here:

- a card entering review launches exactly FOUR reviewer runs from code,
  configured from YAML (not Python, not an LLM);
- never more than 2 reviews in flight (the cap queues a third);
- the review limit is its own budget — fan-out launches do not consume the
  ready-lane spawn budget (integration test with spawn_budget=1 proves the
  ready lane still spawned, and the fan-out still launched its seats);
- log lines match the specified fixed formats;
- ships dark: enabled defaults to False.

No real subprocesses are spawned: ``subprocess.Popen`` is replaced with a
fake that hands out fake pids (this also means the seats cannot touch any
board — these tests point HERMES_HOME at a temp dir).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import review_fanout as rf


@pytest.fixture
def kanban_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Isolated HERMES_HOME with an empty kanban DB (never the prod board)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def conn(kanban_home: Path):
    c = kbc.connect()
    yield c
    c.close()


class FakePopen:
    """Stand-in seat process: fake pid, controllable per-call failure."""

    pids = iter(range(50_000, 60_000))
    fail_on_call: int | None = None
    calls: list[list[str]] = []

    def __init__(self, argv, **kwargs):
        type(self).calls.append(list(argv))
        n = len(type(self).calls)
        if type(self).fail_on_call == n:
            raise OSError("fake spawn failure")
        self.pid = next(type(self).pids)
        self.returncode = None
        self._kwargs = kwargs

    def poll(self):
        return self.returncode

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


@pytest.fixture
def fake_spawn(monkeypatch: pytest.MonkeyPatch):
    FakePopen.pids = iter(range(50_000, 60_000))
    FakePopen.fail_on_call = None
    FakePopen.calls = []
    monkeypatch.setattr(rf.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(rf, "_restart_safe_seat_argv",
                        lambda t, r, a, argv: argv)
    monkeypatch.setattr(rf, "build_seat_env",
                        lambda **kw: {k: v for k, v in os.environ.items() if k == "PATH"})
    monkeypatch.setattr(rf, "prompt_version_ref",
                        lambda root, rel: "a" * 40)
    rf._live_procs.clear()
    return FakePopen


def _review_card(conn, title, assignee="code-monkey"):
    tid = kb.create_task(conn, title=title, assignee=assignee)
    conn.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (tid,))
    conn.commit()
    return tid


def _row(conn, tid):
    return conn.execute(
        "SELECT id, status, workspace_path, assignee FROM tasks WHERE id = ?", (tid,)
    ).fetchone()


CFG_ON = dict(rf.DEFAULTS, enabled=True)


# ---------------------------------------------------------------------------
# Ships dark + YAML configuration
# ---------------------------------------------------------------------------

def test_ships_dark_by_default():
    assert rf.DEFAULTS["enabled"] is False
    assert rf.fanout_enabled({"review_fanout": {}}) is False
    # rf.DEFAULTS is the single source of truth: an empty live config merges to
    # the dark defaults. The FILE_LINES no-growth ratchet keeps the block out
    # of config_defaults (a pointer comment marks the neighbour line).
    merged = rf.fanout_config({})
    assert merged["enabled"] is False
    assert merged["max_concurrent_reviews"] == 2
    assert merged["retry_base_delay_seconds"] == 180 and merged["retry_factor"] == 3
    from hermes_cli.config import DEFAULT_CONFIG
    assert "review_fanout" not in DEFAULT_CONFIG["kanban"]


def test_roles_come_from_yaml():
    roles = rf.load_roles({"reviewer_roles": {
        "correctness": {"profile": "correctness", "skills": ["correctness-review"],
                        "prompt_file": "docs/pipeline-prompts/reviewer-correctness.md"},
    }})
    assert roles["correctness"]["profile"] == "correctness"


def test_live_config_beats_file():
    roles = rf.load_roles({"reviewer_roles": {
        "x": {"profile": "x-pro", "skills": [], "prompt_file": "p.md"},
    }})
    assert set(roles) == {"x"}  # file's four seats not present


def test_inlined_prompt_rejected():
    with pytest.raises(ValueError, match="prompt_file"):
        rf.load_roles({"reviewer_roles": {
            "x": {"profile": "x", "skills": [], "prompt_file": "p.md", "prompt": "nope"},
        }})


def test_bundled_mapping_has_four_seats_and_decider():
    roles = rf.load_roles({})  # falls back to docs/reviewer-roles.yaml
    seats = dict(rf.reviewer_seats(roles))
    assert set(seats) == {"architect1", "architect2", "correctness", "test"}
    assert "principal-engineer" not in {s["profile"] for s in seats.values()}
    assert roles["decider"]["profile"] == "principal-engineer"
    assert roles["deployer"]["profile"] == "ops"
    # seat profiles provisioned by the parent card t_b1bf1bd3
    assert {s["profile"] for s in seats.values()} == {
        "architect-a", "architect-b", "correctness", "test-viewer",
    }


# ---------------------------------------------------------------------------
# Launch: four seats from code, log formats, all-or-nothing
# ---------------------------------------------------------------------------

def test_review_entry_launches_exactly_four_seats(conn, fake_spawn, kanban_home):
    tid = _review_card(conn, "fan me out")
    row = _row(conn, tid)
    assert rf.consider_review_row(conn, row, None, cfg=CFG_ON) is True
    rounds = rf.parse_fanout_log()
    hist = rounds[tid]
    assert len(hist) == 1
    launches = hist[0].launches
    assert {role for (role, _a) in launches} == {"architect1", "architect2", "correctness", "test"}
    assert all(a == 1 for (_r, a) in launches)
    # argv carries the seat profile, its skill, and the composed prompt file
    for argv in fake_spawn.calls:
        assert "-p" in argv and "chat" in argv and "--query-file" in argv
        assert any(a.endswith(("-review.md", ".md")) for a in argv)  # composed prompt
    # the card was NOT claimed as a reviewer task run: still in review, no run
    after = _row(conn, tid)
    assert after["status"] == "review"


def test_launch_line_format(conn, fake_spawn, kanban_home):
    from hermes_cli.review_launch_log import LAUNCH_LINE_RE
    tid = _review_card(conn, "format check")
    rf.consider_review_row(conn, _row(conn, tid), None, cfg=CFG_ON)
    lines = rf.fanout_log_path().read_text().splitlines()
    assert len(lines) == 4
    for line in lines:
        m = LAUNCH_LINE_RE.match(line)
        assert m is not None, line
        assert m["attempt"] == "1" and int(m["pid"]) >= 50_000
        assert m["sha"] == "a" * 40


def test_no_launch_when_disabled(conn, fake_spawn, kanban_home):
    tid = _review_card(conn, "dark")
    assert rf.consider_review_row(conn, _row(conn, tid), None,
                                  cfg=dict(rf.DEFAULTS)) is False
    assert fake_spawn.calls == []


def test_concurrency_cap_two_reviews(conn, fake_spawn, kanban_home):
    tids = [_review_card(conn, f"card {i}") for i in range(3)]
    for tid in tids:
        rf.consider_review_row(conn, _row(conn, tid), None, cfg=CFG_ON)
    rounds = rf.parse_fanout_log()
    launched = [t for t, hist in rounds.items() if hist and hist[0].launches]
    assert len(launched) == 2
    assert rf.active_review_count(rounds) == 2
    third = [t for t in tids if t not in launched]
    assert len(third) == 1  # queued for a later tick, not lost


def test_cap_is_separate_from_ready_lane_budget(conn, fake_spawn, kanban_home,
                                                monkeypatch: pytest.MonkeyPatch):
    """With spawn_budget=1, the ready lane still spawns its one worker AND
    the fan-out still launches its seats: the budgets are independent."""
    from hermes_cli import kanban_db_dispatch as kbd
    monkeypatch.setattr(rf, "fanout_enabled", lambda *a, **k: True)
    monkeypatch.setattr(rf, "fanout_config", lambda *a, **k: CFG_ON)
    ready = kb.create_task(conn, title="ready work", assignee="code-monkey")
    conn.execute("UPDATE tasks SET status = 'ready' WHERE id = ?", (ready,))
    conn.commit()
    review_tid = _review_card(conn, "needs review")
    spawned_ids = []

    def fake_dispatch_lane(conn_, row, assignee, result, *, lane, **kw):
        spawned_ids.append((row["id"], lane))
        return True

    orig = kbd._dispatch_lane_task
    kbd._dispatch_lane_task = fake_dispatch_lane
    try:
        kbd.dispatch_once(conn, max_spawn=1, board=None)
    finally:
        kbd._dispatch_lane_task = orig
    assert (ready, "ready") in spawned_ids
    # The fan-out must not route the review card through the legacy lane.
    assert not any(tid == review_tid for tid, _lane in spawned_ids)
    rounds = rf.parse_fanout_log()
    assert rounds[review_tid][0].launches  # fan-out launched despite max_spawn=1


def test_all_or_nothing_rollback(conn, fake_spawn, kanban_home):
    FakePopen.fail_on_call = 3  # third seat fails to start
    tid = _review_card(conn, "half start")
    assert rf.consider_review_row(conn, _row(conn, tid), None, cfg=CFG_ON) is False
    # no session at all: the auditor never sees a half-started round
    assert rf.parse_fanout_log().get(tid) in (None, [])
    # the two procs started before the failure were killed
    alive = [p for p in rf._live_procs.values() if p.returncode is None]
    assert alive == []


# ---------------------------------------------------------------------------
# Log line formats (the auditor's regex surface)
# ---------------------------------------------------------------------------

def test_fixed_log_line_formats(kanban_home):
    import logging as _logging
    rf.append_fanout_line(None, "review_exit task=t1 role=test attempt=1 pid=7 code=1 ts=100")
    rf.append_fanout_line(None, "review_retry task=t1 role=test attempt=1 delay_s=180 "
                                "reason=crash ts=101", level=_logging.WARNING)
    rf.append_fanout_line(None, "review_failed task=t1 role=test attempts=4 "
                                "last_reason=crash ts=102", level=_logging.ERROR)
    rf.append_fanout_line(None, "review_verdict task=t1 decision=no-go ts=103")
    rf.append_fanout_line(None, "review_blocked task=t1 no_go_rounds=3 ts=104")
    rounds = rf.parse_fanout_log()
    hist = rounds["t1"]
    # verdict + failed + blocked are terminal; each opened its own round
    assert any(r.exits and r.exits[("test", 1)]["code"] == 1 for r in hist)
    assert any(r.retries and r.retries[("test", 1)]["delay_s"] == 180 for r in hist)
    assert any(r.failures.get("test", {}).get("attempts") == 4 for r in hist)
    assert any(r.verdict == {"decision": "no-go", "ts": 103} for r in hist)
    assert any(r.blocked == {"no_go_rounds": 3, "ts": 104} for r in hist)


def test_rounds_split_at_terminal(kanban_home):
    from hermes_cli.review_launch_log import format_launch_line
    p = rf.fanout_log_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    def ln(role, attempt, pid):
        return format_launch_line(task="t9", role=role, profile="p-" + role,
                                  attempt=attempt, pid=pid,
                                  prompt_relpath="docs/x.md", prompt_sha="b" * 40,
                                  ts=100 + attempt)
    with open(p, "w") as fh:
        fh.write(ln("correctness", 1, 11) + "\n")
        fh.write("review_verdict task=t9 decision=no-go ts=200\n")
        fh.write(ln("correctness", 1, 12) + "\n")
    hist = rf.parse_fanout_log()["t9"]
    assert len(hist) == 2
    assert hist[0].verdict["ts"] == 200
    assert hist[1].round_start_ts == 200          # window opens at the verdict
    assert hist[1].launches[("correctness", 1)]["pid"] == 12
    assert rf.active_review_count({"t9": hist}) == 1  # new round holds a slot


def test_no_go_tail_rounds(kanban_home):
    p = rf.fanout_log_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as fh:
        fh.write("review_verdict task=t1 decision=no-go ts=10\n")
        fh.write("review_verdict task=t1 decision=no-go ts=20\n")
    hist = rf.parse_fanout_log()["t1"]
    assert rf.no_go_tail(hist) == 2
    with open(p, "a") as fh:
        fh.write("review_verdict task=t1 decision=go ts=30\n")
        fh.write("review_verdict task=t1 decision=no-go ts=40\n")
    hist = rf.parse_fanout_log()["t1"]
    assert rf.no_go_tail(hist) == 1  # the go reset the streak


# ---------------------------------------------------------------------------
# Escalation gate at review-lane entry
# ---------------------------------------------------------------------------

def test_escalated_card_is_held(kanban_home, conn, fake_spawn):
    p = rf.fanout_log_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as fh:
        fh.write("review_blocked task=t5 no_go_rounds=3 ts=10\n")
    tid = _review_card(conn, "fourth attempt")  # different id than t5
    with open(p, "a") as fh:
        fh.write(f"review_blocked task={tid} no_go_rounds=3 ts=11\n")
    assert rf.consider_review_row(conn, _row(conn, tid), None, cfg=CFG_ON) is False
    assert fake_spawn.calls == []


def test_fresh_round_after_no_go(kanban_home, conn, fake_spawn):
    p = rf.fanout_log_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tid = _review_card(conn, "round two")
    with open(p, "w") as fh:
        fh.write(f"review_verdict task={tid} decision=no-go ts=10\n")
    assert rf.consider_review_row(conn, _row(conn, tid), None, cfg=CFG_ON) is True
    hist = rf.parse_fanout_log()[tid]
    assert len(hist) == 2 and hist[1].launches


# ---------------------------------------------------------------------------
# Seat session source must be a session.create surface (t_58084f5a)
# ---------------------------------------------------------------------------

def test_seat_session_source_is_a_create_surface(kanban_home, tmp_path):
    """A seat runs ``chat --cli --oneshot``; its ``session.create`` validates
    the inherited ``HERMES_SESSION_SOURCE`` strictly against
    ``gateway.session_policy.SURFACES``. The label ``kanban`` is minted by the
    gateway for stored worker policies and is NOT a create surface, so the
    live fan-out flip died with ``invalid_params`` on every seat (card
    t_58084f5a). Pins membership, not the exact label: any future label must
    stay creatable by the seat's own CLI path."""
    from gateway.session_policy import SURFACES

    workspace = tmp_path / "seat-workspace"
    workspace.mkdir()
    env = rf.build_seat_env(profile="no-such-seat-profile",
                            task_id="t_seat_source", board="hermes-agent",
                            workspace=str(workspace))
    assert env["HERMES_SESSION_SOURCE"] in SURFACES
