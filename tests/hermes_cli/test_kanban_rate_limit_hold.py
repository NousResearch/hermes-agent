"""Regressions for the dispatcher's quota-wall hold (#quota-wall hold).

A worker that exits on a provider quota wall is requeued WITHOUT counting a failure, and the
respawn guard spaces the next attempt. A fixed cooldown alone let one card bounce off the same
weekly wall every few minutes for hours: 27+ ``rate_limited`` runs on one task, 266 board-wide.
These tests pin the two things that stop it:

* the provider's own "resets <when>" boundary, when the failed run recorded one, is honoured;
* otherwise the hold doubles per consecutive quota-wall run up to a ceiling, and the task stays
  ``ready`` so the ordinary dispatcher re-spawns it when the hold lapses.

They also pin what must NOT change: a crash or an unrelated transient error is never held as a
quota wall, and any non-rate-limited run ends the streak (so one throttle cannot inherit a
multi-hour hold).
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from agent.credential_pool import CredentialPool, PooledCredential
from gateway import session_kanban
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from tests.gateway.test_kanban_result_exit import _bound_claim

RATE_LIMIT = kb.KANBAN_RATE_LIMIT_EXIT_CODE
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _exited_status(code: int) -> int:
    """Raw wait-status for a WIFEXITED child with the given exit code."""
    return code << 8


def _reset_message(hours_ahead: int = 6) -> str:
    """The provider's weekly-wall sentence, in its real shape, relative to the test clock."""
    zone = ZoneInfo("Asia/Tokyo")
    when = datetime.now(zone) + timedelta(hours=hours_ahead)
    hour12 = when.hour % 12 or 12
    meridiem = "pm" if when.hour >= 12 else "am"
    return (f"You've hit your weekly limit · resets {_MONTHS[when.month - 1]} {when.day}, "
            f"{hour12}{meridiem} (Asia/Tokyo)")


def _seed_rate_limited_run(conn, tid: str, *, claimer: str, pid: int, last_output: str = "",
                           exit_code: int = RATE_LIMIT) -> int:
    """Claim, record the worker's own result, then let the crash sweep book the dead worker."""
    kb.claim_task(conn, tid, claimer=claimer)
    run_id = kb.get_task(conn, tid).current_run_id
    kb._append_event(
        conn, tid, "worker_result",
        {"pid": pid, "claim_lock": claimer, "exit_code": exit_code, "last_output": last_output},
        run_id=run_id,
    )
    conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (pid, tid))
    conn.commit()
    kbd._record_worker_exit(pid, _exited_status(exit_code))
    kbd.detect_crashed_workers(conn)
    return run_id


def _run_metadata(conn, run_id: int) -> dict:
    row = conn.execute("SELECT metadata FROM task_runs WHERE id=?", (run_id,)).fetchone()
    return json.loads(row["metadata"]) if row and row["metadata"] else {}


def _seed_history(conn, tid: str, outcomes: list[str], *, ended_at: int) -> None:
    """Insert closed runs (oldest first) so the newest one is ``outcomes[-1]``."""
    with kb.write_txn(conn):
        for index, outcome in enumerate(outcomes):
            conn.execute(
                "INSERT INTO task_runs (task_id, profile, status, outcome, started_at, ended_at) "
                "VALUES (?, 'a', ?, ?, ?, ?)",
                (tid, outcome, outcome, ended_at - (len(outcomes) - 1 - index) * 10,
                 ended_at - (len(outcomes) - 1 - index) * 10),
            )


def test_hold_honours_provider_reset_instant_instead_of_the_base_cooldown(
    kanban_home, monkeypatch,
):
    """A run that recorded the window's reopen instant is held to it, not re-probed at 5 minutes."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    monkeypatch.setattr(kbd, "_profile_exists_fn", lambda: None)

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="weekly wall", assignee="sophia")
        run_id = _seed_rate_limited_run(
            conn, tid, claimer=f"{host}:w", pid=71001, last_output=_reset_message(hours_ahead=6),
        )

        task = kb.get_task(conn, tid)
        assert task.status == "ready" and task.consecutive_failures == 0
        resets_at = _run_metadata(conn, run_id)["quota_resets_at"]
        assert resets_at > time.time() + 4 * 3600, "the provider's boundary must be persisted"

        # Well past the 5-minute cooldown, still before the boundary: no re-spawn.
        monkeypatch.setattr(kb.time, "time", lambda: resets_at - 3600)
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        held = kbd.dispatch_once(conn, dry_run=True)
        assert tid not in [task_id for task_id, *_ in held.spawned]
        assert dict(held.respawn_guarded).get(tid) == "rate_limit_cooldown"

        # The boundary passed: the ordinary dispatcher takes it again.
        monkeypatch.setattr(kb.time, "time", lambda: resets_at + 1)
        assert kbd.check_respawn_guard(conn, tid) is None
        released = kbd.dispatch_once(conn, dry_run=True)
        assert tid in [task_id for task_id, *_ in released.spawned]


def test_hold_without_a_reset_hint_doubles_up_to_the_ceiling(kanban_home, monkeypatch):
    """No reset instant — the wait widens per consecutive quota-wall run and then stops."""
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_MAX_COOLDOWN_SECONDS", "2400")
    ended_at = int(time.time()) - 1

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="no hint", assignee="a")
        _seed_history(conn, tid, ["rate_limited"] * 4, ended_at=ended_at)
        conn.execute(
            "UPDATE tasks SET last_failure_error=? WHERE id=?",
            ("pid 1 exited rate-limited (quota wall) — requeued without counting a failure", tid),
        )
        conn.commit()

        # streak 4 → 300 * 2^3 = 2400 (the ceiling).
        monkeypatch.setattr(kb.time, "time", lambda: ended_at + 300)
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        monkeypatch.setattr(kb.time, "time", lambda: ended_at + 2399)
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        monkeypatch.setattr(kb.time, "time", lambda: ended_at + 2401)
        assert kbd.check_respawn_guard(conn, tid) is None

        # A single wall still waits only the base cooldown: the streak is run history, not a flag.
        with kb.write_txn(conn):
            conn.execute("DELETE FROM task_runs WHERE task_id=?", (tid,))
        _seed_history(conn, tid, ["rate_limited"], ended_at=ended_at)
        monkeypatch.setattr(kb.time, "time", lambda: ended_at + 301)
        assert kbd.check_respawn_guard(conn, tid) is None


def test_hold_never_grows_without_a_ceiling_breach_across_many_walls(kanban_home, monkeypatch):
    """Twelve quota walls hold at the ceiling instead of re-probing at the base cooldown."""
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_MAX_COOLDOWN_SECONDS", "21600")
    ended_at = int(time.time()) - 1

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="many walls", assignee="a")
        _seed_history(conn, tid, ["rate_limited"] * 12, ended_at=ended_at)
        conn.execute(
            "UPDATE tasks SET last_failure_error=? WHERE id=?",
            ("pid 1 exited rate-limited (quota wall) — requeued without counting a failure", tid),
        )
        conn.commit()

        monkeypatch.setattr(kb.time, "time", lambda: ended_at + 5 * 3600)
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        monkeypatch.setattr(kb.time, "time", lambda: ended_at + 21601)
        assert kbd.check_respawn_guard(conn, tid) is None


@pytest.mark.parametrize("prior_outcome", ["completed", "crashed", "scheduled"])
def test_any_other_run_outcome_ends_the_streak(kanban_home, monkeypatch, prior_outcome):
    """A recovered / crashed / parked run resets the hold: history alone never parks a card."""
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    ended_at = int(time.time()) - 1

    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="recovered", assignee="a")
        _seed_history(conn, tid, ["rate_limited"] * 6 + [prior_outcome], ended_at=ended_at)
        conn.commit()

        monkeypatch.setattr(kb.time, "time", lambda: ended_at + 301)
        assert kbd.check_respawn_guard(conn, tid) != "rate_limit_cooldown"


def test_plain_crash_is_not_treated_as_a_quota_wall(kanban_home, monkeypatch):
    """An ordinary crash never picks up the quota hold, even when its output mentions a reset."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="crash", assignee="a")
        run_id = _seed_rate_limited_run(
            conn, tid, claimer=f"{host}:w", pid=71002,
            last_output=f"docker compose failed; the flag resets {_MONTHS[0]} 1, 3pm (Asia/Tokyo)",
            exit_code=1,
        )

        task = kb.get_task(conn, tid)
        assert task.status == "ready"
        assert "quota_resets_at" not in _run_metadata(conn, run_id)
        # Booked as a crash, so the breaker counts it — not a free retry.
        assert task.consecutive_failures >= 1
        assert kbd.check_respawn_guard(conn, tid) != "rate_limit_cooldown"


def test_reset_hint_is_read_only_from_the_failed_rate_limited_run(kanban_home, monkeypatch):
    """Evidence from another attempt does not park the current one."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="stale hint", assignee="a")
        _seed_rate_limited_run(
            conn, tid, claimer=f"{host}:w0", pid=71003, last_output=_reset_message(hours_ahead=6),
        )
        first = conn.execute(
            "SELECT id FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1", (tid,)).fetchone()
        assert "quota_resets_at" in _run_metadata(conn, first["id"])

        # The next attempt records no hint (e.g. a plain 429 without a window statement).
        run_id = _seed_rate_limited_run(
            conn, tid, claimer=f"{host}:w1", pid=71004,
            last_output="Provider said: HTTP 429: too many requests",
        )
        assert "quota_resets_at" not in _run_metadata(conn, run_id)


# ---------------------------------------------------------------------------
# The shapes production actually emits
# ---------------------------------------------------------------------------
# Both were read out of real rate_limited runs on this board, and both name a clock without a
# calendar day: the weekly Claude wall ("resets 3pm (Asia/Tokyo)") and the Codex five-hour wall
# ("Limit resets at 09:31 (in 38m)"). The dated-only grammar read neither, so the guard fell back
# to guessing a backoff while the provider had already said when it would reopen.


def _dateless_clock_message(hours_ahead: int = 6) -> str:
    """The weekly wall's production sentence: clock + zone, no month/day."""
    zone = ZoneInfo("Asia/Tokyo")
    when = datetime.now(zone) + timedelta(hours=hours_ahead)
    hour12 = when.hour % 12 or 12
    meridiem = "pm" if when.hour >= 12 else "am"
    return ("Provider said: HTTP 429: Incomplete upstream response (first upstream attempt: status "
            "429): This request would exceed your account's rate limit.): You've hit your weekly "
            f"limit \u00b7 resets {hour12}{meridiem} (Asia/Tokyo)")


def _delta_clock_message(minutes_ahead: int = 38) -> str:
    """The subscription wall's production sentence: clock plus the provider's own delta."""
    when = datetime.now(ZoneInfo("Asia/Tokyo")) + timedelta(minutes=minutes_ahead)
    return ("Provider said: HTTP 429: The usage limit has been reached\n\n"
            f"Limit resets at {when:%H:%M} (in {minutes_ahead}m).")


def test_hold_reads_the_dateless_weekly_wall(kanban_home, monkeypatch):
    """A clock-only weekly wall is still a boundary, not a reason to probe every few minutes."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="clock-only wall", assignee="a")
        run_id = _seed_rate_limited_run(
            conn, tid, claimer=f"{host}:w", pid=71005, last_output=_dateless_clock_message(6),
        )

        resets_at = _run_metadata(conn, run_id)["quota_resets_at"]
        assert resets_at > time.time() + 4 * 3600

        monkeypatch.setattr(kb.time, "time", lambda: resets_at - 3600)
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        monkeypatch.setattr(kb.time, "time", lambda: resets_at + 1)
        assert kbd.check_respawn_guard(conn, tid) is None


def test_hold_reads_a_clock_with_the_providers_delta(kanban_home, monkeypatch):
    """The provider's own "(in 38m)" is exact even when the clock is written elsewhere."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="delta wall", assignee="a")
        run_id = _seed_rate_limited_run(
            conn, tid, claimer=f"{host}:w", pid=71006, last_output=_delta_clock_message(38),
        )

        resets_at = _run_metadata(conn, run_id)["quota_resets_at"]
        assert abs(resets_at - (time.time() + 38 * 60)) <= 90


def test_guard_recovers_the_hint_the_run_metadata_missed(kanban_home, monkeypatch):
    """A run booked before the metadata carried the instant still holds to its own output."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_MAX_COOLDOWN_SECONDS", "21600")

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="old metadata", assignee="a")
        run_id = _seed_rate_limited_run(
            conn, tid, claimer=f"{host}:w", pid=71007, last_output=_dateless_clock_message(6),
        )
        resets_at = _run_metadata(conn, run_id)["quota_resets_at"]

        # Simulate a run booked by the older guard: the instant never reached the run row.
        with kb.write_txn(conn):
            conn.execute("UPDATE task_runs SET metadata=NULL WHERE id=?", (run_id,))
        conn.commit()

        monkeypatch.setattr(kb.time, "time", lambda: resets_at - 3600)
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"


# ---------------------------------------------------------------------------
# The sentence is read later than it was written
# ---------------------------------------------------------------------------
# Guard time is after the run died, and production showed what re-anchoring costs: a run that
# ended at 09:26 with "Limit resets at 09:31 (in 6m)" resolved to 09:32, then, read again at
# 10:04, to 10:10 — the boundary walked forward on every check, so the card could never come
# back to the dispatcher. The parse is anchored at the run's own end.


def test_a_stale_delta_is_not_re_added_to_the_current_clock(kanban_home, monkeypatch):
    """The provider's "(in 6m)" counts from the failed run, not from each later guard check."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="stale delta", assignee="a")
        run_id = _seed_rate_limited_run(
            conn, tid, claimer=f"{host}:w", pid=71008,
            last_output="Provider said: HTTP 429: The usage limit has been reached\n\n"
                        "Limit resets at 09:31 (in 6m).",
        )
        with kb.write_txn(conn):
            conn.execute("UPDATE task_runs SET metadata=NULL WHERE id=?", (run_id,))
            conn.execute(
                "UPDATE task_runs SET ended_at=ended_at-2400, started_at=started_at-2400 "
                "WHERE id=?", (run_id,),
            )
        conn.commit()

        # Run end + 6 minutes is 34 minutes in the past: the window reopened, and the single
        # wall's base cooldown lapsed with it, so the ordinary dispatcher gets the card back.
        assert kbd.check_respawn_guard(conn, tid) is None


def test_a_stale_clock_only_boundary_does_not_become_tomorrow(kanban_home, monkeypatch):
    """A clock-only wall that already passed is not re-read as the next day's occurrence."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="stale clock", assignee="a")
        ended_at = int(time.time()) - 7 * 3600
        zone = ZoneInfo("Asia/Tokyo")
        clock = datetime.fromtimestamp(ended_at, tz=zone) + timedelta(hours=6)
        hour12 = clock.hour % 12 or 12
        meridiem = "pm" if clock.hour >= 12 else "am"
        run_id = _seed_rate_limited_run(
            conn, tid, claimer=f"{host}:w", pid=71009,
            last_output="You've hit your weekly limit \u00b7 "
                        f"resets {hour12}{meridiem} (Asia/Tokyo)",
        )
        with kb.write_txn(conn):
            conn.execute("UPDATE task_runs SET metadata=NULL WHERE id=?", (run_id,))
            conn.execute(
                "UPDATE task_runs SET ended_at=?, started_at=? WHERE id=?",
                (ended_at, ended_at - 60, run_id),
            )
        conn.commit()

        # The named clock was six hours after that run's end, i.e. an hour ago. Read from the
        # current clock instead it would resolve to tomorrow and park the card for a day.
        assert kbd.check_respawn_guard(conn, tid) is None


def test_expired_provider_reset_overrides_long_quota_streak(kanban_home, monkeypatch):
    """An authoritative reset boundary that passed wins over a larger guessed backoff."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_MAX_COOLDOWN_SECONDS", "2400")

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="reset shorter than backoff", assignee="a")
        _seed_history(conn, tid, ["rate_limited"] * 3, ended_at=int(time.time()) - 20)
        run_id = _seed_rate_limited_run(
            conn, tid, claimer=f"{host}:w", pid=71010,
            last_output=_delta_clock_message(minutes_ahead=2),
        )
        resets_at = _run_metadata(conn, run_id)["quota_resets_at"]

        # At a four-run streak the fallback would be 40 minutes. The provider's 2-minute reset
        # wins over that guess, but a card that keeps hitting the limit still waits the base
        # cooldown: a reset seconds away on every 429 must not mean a worker on every tick.
        ended_at = conn.execute("SELECT ended_at FROM task_runs WHERE id=?", (run_id,)).fetchone()["ended_at"]
        monkeypatch.setattr(kb.time, "time", lambda: resets_at + 1)
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        monkeypatch.setattr(kb.time, "time", lambda: ended_at + 301)
        assert kbd.check_respawn_guard(conn, tid) is None


def test_current_worker_result_blocks_stale_worker_log_fallback(kanban_home, monkeypatch):
    """A managed result without a reset must not inherit a prior CLI attempt's log text."""
    from hermes_cli import kanban_db_respawn_guard as guard

    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="managed no-hint result", assignee="a")
        _seed_rate_limited_run(
            conn, tid, claimer=f"{host}:w", pid=71011,
            last_output="Provider said: HTTP 429: too many requests",
        )
        log_reads = []

        def stale_log(task_id, board=None):
            log_reads.append((task_id, board))
            return _reset_message(hours_ahead=6)

        monkeypatch.setattr(kbd, "_worker_final_output", stale_log)
        assert guard._rate_limit_reset_hint(conn, tid, board="other-board") is None
        assert log_reads == []


def test_reset_log_fallback_uses_the_dispatching_board(kanban_home, monkeypatch):
    """A legacy CLI log is read from the board whose dispatcher is checking the task."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="non-default board", assignee="a")
        run_id = _seed_rate_limited_run(
            conn, tid, claimer=f"{host}:w", pid=71012, last_output="",
        )
        with kb.write_txn(conn):
            conn.execute(
                "DELETE FROM task_events WHERE task_id=? AND run_id=? AND kind='worker_result'",
                (tid, run_id),
            )
            conn.execute("UPDATE task_runs SET metadata=NULL WHERE id=?", (run_id,))
        conn.commit()
        import os
        started_at = kb._to_epoch(
            conn.execute("SELECT started_at FROM task_runs WHERE id=?", (run_id,)).fetchone()["started_at"],
        )
        log_path = kanban_home / "current-run.log"
        log_path.touch()
        os.utime(log_path, (started_at + 1, started_at + 1))
        log_path_boards = []

        def current_path(task_id, board=None):
            log_path_boards.append((task_id, board))
            return log_path

        monkeypatch.setattr(kb, "worker_log_path", current_path)
        log_reads = []

        def current_log(task_id, board=None):
            log_reads.append((task_id, board))
            return _reset_message(hours_ahead=6)

        monkeypatch.setattr(kbd, "_worker_final_output", current_log)
        assert kbd.check_respawn_guard(conn, tid, board="other-board") == "rate_limit_cooldown"
        assert log_path_boards == [(tid, "other-board")]
        assert log_reads == [(tid, "other-board")]


def test_reset_hint_and_streak_share_the_latest_run_order(kanban_home, monkeypatch):
    """A higher run id with an older end time cannot donate a reset to the latest run."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="ordered run evidence", assignee="a")
        latest_run_id = _seed_rate_limited_run(
            conn, tid, claimer=f"{host}:w0", pid=71013,
            last_output="Provider said: HTTP 429: no reset supplied",
        )
        older_id = _seed_rate_limited_run(
            conn, tid, claimer=f"{host}:w1", pid=71014,
            last_output=_reset_message(hours_ahead=6),
        )
        assert older_id > latest_run_id
        latest_ended = int(time.time()) - 10
        with kb.write_txn(conn):
            conn.execute("UPDATE task_runs SET ended_at=?, metadata=NULL WHERE id=?",
                         (latest_ended, latest_run_id))
            conn.execute("UPDATE task_runs SET ended_at=?, metadata=NULL WHERE id=?",
                         (latest_ended - 3600, older_id))
        conn.commit()
        monkeypatch.setattr(kb.time, "time", lambda: latest_ended + 601)
        monkeypatch.setattr(kbd, "_worker_final_output", lambda _tid, board=None: "")

        # With no reset on the latest run, the two-run fallback (600s) has elapsed.
        # Reading by id DESC would incorrectly import the older run's future reset.
        assert kbd.check_respawn_guard(conn, tid) is None


def test_worker_log_fallback_rejects_output_from_a_prior_attempt(kanban_home, monkeypatch):
    """A log older than the failed run cannot provide its reset boundary."""
    from hermes_cli import kanban_db_respawn_guard as guard
    import os

    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="stale CLI output", assignee="a")
        run_id = _seed_rate_limited_run(
            conn, tid, claimer=f"{host}:w", pid=71015, last_output="",
        )
        with kb.write_txn(conn):
            conn.execute(
                "DELETE FROM task_events WHERE task_id=? AND run_id=? AND kind='worker_result'",
                (tid, run_id),
            )
            conn.execute("UPDATE task_runs SET metadata=NULL WHERE id=?", (run_id,))
        conn.commit()
        started_at = kb._to_epoch(
            conn.execute("SELECT started_at FROM task_runs WHERE id=?", (run_id,)).fetchone()["started_at"],
        )
        log_path = kanban_home / "previous-attempt.log"
        log_path.write_text(_reset_message(hours_ahead=6), encoding="utf-8")
        os.utime(log_path, (started_at - 60, started_at - 60))
        monkeypatch.setattr(kb, "worker_log_path", lambda _tid, board=None: log_path)
        log_reads = []

        def stale_log(task_id, board=None):
            log_reads.append((task_id, board))
            return log_path.read_text(encoding="utf-8")

        monkeypatch.setattr(kbd, "_worker_final_output", stale_log)
        assert guard._rate_limit_reset_hint(conn, tid, board="other-board") is None
        assert log_reads == []


# ---------------------------------------------------------------------------
# Review regressions (structured reset, route changes, temp errors, log offset)
# ---------------------------------------------------------------------------


def test_session_kanban_persists_failure_resets_at_reason_and_route(kanban_home, monkeypatch):
    """Managed worker_result saves failure_resets_at, failure_reason, provider, model, agent."""
    import os
    from types import SimpleNamespace
    from gateway import session_kanban as sk

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="managed nous limit", assignee="fixer")
        claimed = kb.claim_task(conn, tid, claimer=f"{host}:w")
        run_id = claimed.current_run_id
        with kb.write_txn(conn):
            kb._append_event(
                conn, tid, "worker_bound",
                {"pid": os.getpid(), "claim_lock": claimed.claim_lock}, run_id=run_id,
            )

    resets_at = 1_900_000_000.5
    monkeypatch.setattr(
        sk, "_run_task_turns",
        lambda *_a, **_kw: {
            "completed": False, "failed": True,
            "failure_reason": "billing", "failure_resets_at": resets_at,
            "final_response": "You've hit your daily limit \u00b7 resets 23:52",
        },
    )
    frame = {
        "policy": {
            "kanban_json": json.dumps({
                "db": str(kb.kanban_db_path()), "task_id": tid, "run_id": run_id,
                "claim_lock": claimed.claim_lock, "profile": "fixer", "skills": [],
            }),
        },
    }
    agent = SimpleNamespace(provider="nous", model="deepseek/deepseek-v4.1-flash-1214")
    sk._run_worker_turns(agent, frame, [])

    with kbc.connect() as conn:
        row = conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND run_id=? AND kind='worker_result'",
            (tid, run_id),
        ).fetchone()
    payload = json.loads(row["payload"])
    assert payload["exit_code"] == RATE_LIMIT
    assert payload["failure_reason"] == "billing"
    assert payload["failure_resets_at"] == resets_at
    assert payload["provider"] == "nous"
    assert payload["model"] == "deepseek/deepseek-v4.1-flash-1214"
    assert payload["agent"] == "fixer"


def test_past_structured_failure_resets_at_releases_instead_of_re_reading_tomorrow(
    kanban_home, monkeypatch,
):
    """A saved failure_resets_at that passed 61s ago releases immediately (never tomorrow)."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")

    base_now = int(time.time())
    announced = base_now - 61
    local_clock = datetime.fromtimestamp(announced).strftime("%H:%M")

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="61s late reap", assignee="fixer")
        kb.claim_task(conn, tid, claimer=f"{host}:w")
        run_id = kb.get_task(conn, tid).current_run_id
        kb._append_event(
            conn, tid, "worker_result",
            {
                "pid": 71020, "claim_lock": f"{host}:w", "exit_code": RATE_LIMIT,
                "failure_reason": "billing", "failure_resets_at": float(announced),
                "last_output": f"You've hit your daily limit \u00b7 resets {local_clock}",
            },
            run_id=run_id,
        )
        conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (71020, tid))
        conn.commit()
        monkeypatch.setattr(kb.time, "time", lambda: base_now)
        kbd._record_worker_exit(71020, _exited_status(RATE_LIMIT))
        kbd.detect_crashed_workers(conn)

        assert kbd.check_respawn_guard(conn, tid) is None
        # Even without cached run metadata, _rate_limit_reset_hint must not fall through to text.
        with kb.write_txn(conn):
            conn.execute("UPDATE task_runs SET metadata=NULL WHERE id=?", (run_id,))
        assert kbd.check_respawn_guard(conn, tid) is None


def test_structured_failure_resets_at_honours_multi_day_nous_limits(kanban_home, monkeypatch):
    """Multi-day limits whose display copy says 'Sat 12:00' still hold via failure_resets_at."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")

    now = int(time.time())
    resets_at = now + 48 * 3600

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="multi-day nous", assignee="fixer")
        kb.claim_task(conn, tid, claimer=f"{host}:w")
        run_id = kb.get_task(conn, tid).current_run_id
        kb._append_event(
            conn, tid, "worker_result",
            {
                "pid": 71021, "claim_lock": f"{host}:w", "exit_code": RATE_LIMIT,
                "failure_reason": "billing", "failure_resets_at": float(resets_at),
                "last_output": "You've hit your weekly limit \u00b7 resets Sat 12:00",
            },
            run_id=run_id,
        )
        conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (71021, tid))
        conn.commit()
        kbd._record_worker_exit(71021, _exited_status(RATE_LIMIT))
        kbd.detect_crashed_workers(conn)

        assert _run_metadata(conn, run_id)["quota_resets_at"] == resets_at
        monkeypatch.setattr(kb.time, "time", lambda: resets_at - 60)
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        monkeypatch.setattr(kb.time, "time", lambda: resets_at + 1)
        assert kbd.check_respawn_guard(conn, tid) is None


def test_text_only_reset_anchors_at_worker_result_event_time_when_reaped_late(
    kanban_home, monkeypatch,
):
    """When the gateway was down past the reset, text parses against worker_result.created_at."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")

    zone = ZoneInfo("Asia/Tokyo")
    event_time = int(time.time()) - 900  # 15m ago
    reset_clock = datetime.fromtimestamp(event_time, tz=zone) + timedelta(minutes=2)  # 13m ago
    hour12 = reset_clock.hour % 12 or 12
    meridiem = "pm" if reset_clock.hour >= 12 else "am"
    reap_time = event_time + 900

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="late reap text", assignee="fixer")
        kb.claim_task(conn, tid, claimer=f"{host}:w")
        run_id = kb.get_task(conn, tid).current_run_id
        kb._append_event(
            conn, tid, "worker_result",
            {
                "pid": 71022, "claim_lock": f"{host}:w", "exit_code": RATE_LIMIT,
                "failure_reason": "rate_limit",
                "last_output": (
                    f"You've hit your daily limit \u00b7 resets {hour12}:{reset_clock.minute:02d}"
                    f"{meridiem} (Asia/Tokyo)"
                ),
            },
            run_id=run_id,
        )
        conn.execute(
            "UPDATE task_events SET created_at=? WHERE task_id=? AND run_id=? AND kind='worker_result'",
            (event_time, tid, run_id),
        )
        conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (71022, tid))
        conn.commit()
        monkeypatch.setattr(kb.time, "time", lambda: reap_time)
        kbd._record_worker_exit(71022, _exited_status(RATE_LIMIT))
        kbd.detect_crashed_workers(conn)

        # Parsed against event_time (15m ago), +2m was 13m ago -> released immediately at reap_time.
        assert kbd.check_respawn_guard(conn, tid) is None


def test_set_model_override_and_assign_task_lift_rate_limit_hold(kanban_home, monkeypatch):
    """Switching provider, model, or agent lifts an active hold; re-pinning the same route does not."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")

    now = int(time.time())
    resets_at = now + 590 * 60

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        # 1. set_model_override to another provider lifts the 590m hold.
        tid1 = kb.create_task(
            conn, title="switch provider", assignee="fixer",
            provider_override="nous", model_override="deepseek/deepseek-v4.1-flash-1214",
        )
        kb.claim_task(conn, tid1, claimer=f"{host}:w1")
        r1 = kb.get_task(conn, tid1).current_run_id
        kb._append_event(
            conn, tid1, "worker_result",
            {
                "pid": 71023, "claim_lock": f"{host}:w1", "exit_code": RATE_LIMIT,
                "failure_reason": "billing", "failure_resets_at": float(resets_at),
                "provider": "nous", "model": "deepseek/deepseek-v4.1-flash-1214", "agent": "fixer",
            },
            run_id=r1,
        )
        conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (71023, tid1))
        conn.commit()
        kbd._record_worker_exit(71023, _exited_status(RATE_LIMIT))
        kbd.detect_crashed_workers(conn)

        assert kbd.check_respawn_guard(conn, tid1) == "rate_limit_cooldown"
        # No-op override to the exact same provider+model keeps the hold.
        kb.set_model_override(conn, tid1, "deepseek/deepseek-v4.1-flash-1214", provider="nous")
        assert kbd.check_respawn_guard(conn, tid1) == "rate_limit_cooldown"
        # Switching to Kimi lifts the hold immediately.
        kb.set_model_override(conn, tid1, "k3.2-flash", provider="custom:kimi-coding-plan")
        assert kbd.check_respawn_guard(conn, tid1) is None

        # 2. assign_task to another agent lifts the 590m hold.
        tid2 = kb.create_task(conn, title="switch agent", assignee="fixer")
        kb.claim_task(conn, tid2, claimer=f"{host}:w2")
        r2 = kb.get_task(conn, tid2).current_run_id
        kb._append_event(
            conn, tid2, "worker_result",
            {
                "pid": 71024, "claim_lock": f"{host}:w2", "exit_code": RATE_LIMIT,
                "failure_reason": "billing", "failure_resets_at": float(resets_at),
                "provider": "nous", "model": "deepseek/deepseek-v4.1-flash-1214", "agent": "fixer",
            },
            run_id=r2,
        )
        conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (71024, tid2))
        conn.commit()
        kbd._record_worker_exit(71024, _exited_status(RATE_LIMIT))
        kbd.detect_crashed_workers(conn)

        assert kbd.check_respawn_guard(conn, tid2) == "rate_limit_cooldown"
        kb.assign_task(conn, tid2, "security")
        assert kbd.check_respawn_guard(conn, tid2) is None

        # 3. set_model_override applied while still running (before death booking) still lifts.
        tid3 = kb.create_task(
            conn, title="mid-run override", assignee="fixer",
            provider_override="nous", model_override="deepseek/deepseek-v4.1-flash-1214",
        )
        kb.claim_task(conn, tid3, claimer=f"{host}:w3")
        r3 = kb.get_task(conn, tid3).current_run_id
        kb.set_model_override(conn, tid3, "k3.2-flash", provider="custom:kimi-coding-plan")
        kb._append_event(
            conn, tid3, "worker_result",
            {
                "pid": 71025, "claim_lock": f"{host}:w3", "exit_code": RATE_LIMIT,
                "failure_reason": "billing", "failure_resets_at": float(resets_at),
                "provider": "nous", "model": "deepseek/deepseek-v4.1-flash-1214", "agent": "fixer",
            },
            run_id=r3,
        )
        conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (71025, tid3))
        conn.commit()
        kbd._record_worker_exit(71025, _exited_status(RATE_LIMIT))
        kbd.detect_crashed_workers(conn)
        assert kbd.check_respawn_guard(conn, tid3) is None


@pytest.mark.parametrize("reason", ["server_error", "overloaded", "timeout"])
def test_temporary_provider_failures_stay_on_flat_cooldown(kanban_home, monkeypatch, reason):
    """Repeated 503/timeout/overload exit-75 runs never enter exponential backoff."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_MAX_COOLDOWN_SECONDS", "21600")

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title=f"outage {reason}", assignee="fixer")
        # Simulate 8 consecutive exit-75 runs during a multi-hour outage.
        for i in range(8):
            kb.claim_task(conn, tid, claimer=f"{host}:o{i}")
            run_id = kb.get_task(conn, tid).current_run_id
            kb._append_event(
                conn, tid, "worker_result",
                {
                    "pid": 71030 + i, "claim_lock": f"{host}:o{i}", "exit_code": RATE_LIMIT,
                    "failure_reason": reason,
                    "last_output": "HTTP 503 Service Unavailable — upstream overloaded",
                },
                run_id=run_id,
            )
            conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (71030 + i, tid))
            conn.commit()
            kbd._record_worker_exit(71030 + i, _exited_status(RATE_LIMIT))
            kbd.detect_crashed_workers(conn)

        latest = conn.execute(
            "SELECT ended_at, metadata FROM task_runs WHERE task_id=? ORDER BY id DESC LIMIT 1",
            (tid,),
        ).fetchone()
        ended_at = int(latest["ended_at"])
        assert "quota_resets_at" not in json.loads(latest["metadata"])

        # Held within the flat 5m cooldown, released immediately once 300s pass (NOT 6h).
        monkeypatch.setattr(kb.time, "time", lambda: ended_at + 299)
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        monkeypatch.setattr(kb.time, "time", lambda: ended_at + 301)
        assert kbd.check_respawn_guard(conn, tid) is None


def test_worker_log_offset_reads_only_the_current_attempts_slice(kanban_home, monkeypatch):
    """An appended log with an older 11h reset and a newer 2h reset holds for 2h, not 11h."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="appended log", assignee="fixer")
        log_path = kb.worker_log_path(tid)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        # Attempt 1 writes an 11-hour reset to the per-task log (starting at byte 0).
        kb.claim_task(conn, tid, claimer=f"{host}:a1")
        r1 = kb.get_task(conn, tid).current_run_id
        kbd._set_worker_pid(conn, tid, 71040, run_id=r1, claim_lock=f"{host}:a1", log_offset=0)
        log_path.write_text("Limit resets at 09:31 (in 11h).\n", encoding="utf-8")
        kbd._record_worker_exit(71040, _exited_status(RATE_LIMIT))
        kbd.detect_crashed_workers(conn)
        r1_reset = _run_metadata(conn, r1)["quota_resets_at"]
        assert r1_reset > time.time() + 10 * 3600

        # Attempt 2 launches at the end of attempt 1's output and writes a 2-hour reset.
        offset_a2 = log_path.stat().st_size
        kb.claim_task(conn, tid, claimer=f"{host}:a2")
        r2 = kb.get_task(conn, tid).current_run_id
        kbd._set_worker_pid(conn, tid, 71041, run_id=r2, claim_lock=f"{host}:a2", log_offset=offset_a2)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write("Limit resets at 09:31 (in 2h).\n")
        kbd._record_worker_exit(71041, _exited_status(RATE_LIMIT))
        kbd.detect_crashed_workers(conn)
        r2_reset = _run_metadata(conn, r2)["quota_resets_at"]
        assert abs(r2_reset - (time.time() + 2 * 3600)) <= 120
        assert r2_reset < r1_reset - 8 * 3600

        # Attempt 3 writes no reset hint -> must not inherit attempt 1's 11h or attempt 2's 2h.
        offset_a3 = log_path.stat().st_size
        kb.claim_task(conn, tid, claimer=f"{host}:a3")
        r3 = kb.get_task(conn, tid).current_run_id
        kbd._set_worker_pid(conn, tid, 71042, run_id=r3, claim_lock=f"{host}:a3", log_offset=offset_a3)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write("HTTP 429: too many requests\n")
        kbd._record_worker_exit(71042, _exited_status(RATE_LIMIT))
        kbd.detect_crashed_workers(conn)
        assert "quota_resets_at" not in _run_metadata(conn, r3)


@pytest.mark.parametrize("reason", [None, "topped up"])
def test_a_deliberate_unblock_releases_the_hold(kanban_home, monkeypatch, reason):
    """Topping up changes no route: block + unblock retries now, a timer wake keeps holding."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="topped up", assignee="fixer")
        _seed_rate_limited_run(
            conn, tid, claimer=f"{host}:w", pid=71050, last_output=_reset_message(hours_ahead=6))
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"

        # A park waking on its own timer says nothing about quota.
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET status='scheduled', scheduled_until=1 WHERE id=?", (tid,))
        kb.recompute_ready(conn)
        assert kb.get_task(conn, tid).status == "ready"
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"

        assert kb.block_task(conn, tid, reason=reason)
        assert kb.unblock_task(conn, tid)
        assert kbd.check_respawn_guard(conn, tid) is None

        # Still out of quota: the retry's own wall starts a fresh hold.
        _seed_rate_limited_run(
            conn, tid, claimer=f"{host}:w2", pid=71051, last_output=_reset_message(hours_ahead=6))
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"


@pytest.mark.parametrize("changed", [
    "model: {provider: openai-codex, default: gpt-5.5}\n",
    "model: {provider: nous, default: m1, api_key: sk-secret}\nfallback: {on_usage_window: true}\n",
])
def test_changing_the_agents_own_model_settings_lifts_the_hold(kanban_home, monkeypatch, changed):
    """A card with no model of its own follows its agent, so the agent's switch frees it."""
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    config = kanban_home / "config.yaml"
    config.write_text("model: {provider: nous, default: m1, api_key: sk-secret}\n", encoding="utf-8")

    with kbc.connect() as conn:
        host = kb._claimer_id().split(":", 1)[0]
        tid = kb.create_task(conn, title="unpinned", assignee="default")
        run_id = _seed_rate_limited_run(
            conn, tid, claimer=f"{host}:w", pid=71060, last_output=_reset_message(hours_ahead=6))
        assert "sk-secret" not in json.dumps(_run_metadata(conn, run_id))

        config.write_text("display: {compact: true}\n" + config.read_text(encoding="utf-8"), encoding="utf-8")
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"  # unrelated setting
        config.write_text(changed, encoding="utf-8")
        assert kbd.check_respawn_guard(conn, tid) is None


# ---------------------------------------------------------------------------
# A pooled worker's card waits for the first account that reopens, not the last one that failed
# ---------------------------------------------------------------------------

POOL_HERE = "https://api.example.com/v1"
POOL_THERE = "https://other.example.com/v1"


def _pool_entry(name, reset, endpoint=POOL_HERE):
    return PooledCredential(
        provider="anthropic", id=name, label=name, auth_type="api_key", priority=0,
        source="manual", access_token="fixture-" + name, base_url=endpoint,
        model_cooldowns={"model-a": reset, "model-b": time.time() + 60},
    )


def _pooled_run(monkeypatch, context, pool, last, *, reason="rate_limit", provider="anthropic"):
    agent = SimpleNamespace(provider=provider, model="model-a", base_url=POOL_HERE, _credential_pool=pool)
    result = {"failed": True, "failure_reason": reason, "failure_resets_at": last}
    monkeypatch.setattr(session_kanban, "_run_task_turns", lambda *_: result)
    frame = {"policy": {"kanban_json": json.dumps(context)}}
    assert session_kanban.run_worker_turns(agent, frame, []) is result
    assert result["failure_resets_at"] == last
    with kbc.connect() as conn:
        row = conn.execute(
            "SELECT payload FROM task_events WHERE run_id=? AND kind='worker_result'",
            (context["run_id"],),
        ).fetchone()
    return json.loads(row[0])


@pytest.mark.parametrize("delays", [(7200, 21600), (21600, 7200)])
def test_pooled_worker_holds_until_the_first_account_reopens(tmp_path, monkeypatch, delays):
    """+2h/+6h in either order: the guard holds at +7199s and releases at +7200s."""
    _, context = _bound_claim(tmp_path, monkeypatch)
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(kb, "_pid_alive", lambda _pid: False)
    monkeypatch.setattr(kb, "_claimer_id", lambda: "private-host:dispatcher")
    now = int(time.time())
    pool = CredentialPool("anthropic", [
        _pool_entry("first", now + delays[0]),
        _pool_entry("last", now + delays[1]),
        _pool_entry("other", now + 120, POOL_THERE),
    ])
    tid, pid = context["task_id"], os.getpid()
    with kbc.connect() as conn:
        with kb.write_txn(conn):
            conn.execute("UPDATE tasks SET worker_pid=? WHERE id=?", (pid, tid))
        receipt = _pooled_run(monkeypatch, context, pool, now + delays[1])
        assert receipt["exit_code"] == kb.KANBAN_RATE_LIMIT_EXIT_CODE
        kbd._record_worker_exit(pid, _exited_status(receipt["exit_code"]))
        kbd.detect_crashed_workers(conn)
        task = kb.get_task(conn, tid)
        assert task is not None and task.status == "ready"
        assert _run_metadata(conn, context["run_id"])["quota_resets_at"] == now + 7200
        monkeypatch.setattr(time, "time", lambda: now + 7199)
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        monkeypatch.setattr(time, "time", lambda: now + 7200)
        assert kbd.check_respawn_guard(conn, tid) is None


@pytest.mark.parametrize("account, model", [(7200, 14400), (14400, 7200), (-1, 14400)])
def test_pooled_worker_waits_for_both_holds_on_the_winning_credential(
    tmp_path, monkeypatch, account, model,
):
    """The later of one credential's account and model holds is its real reopening."""
    _, context = _bound_claim(tmp_path, monkeypatch)
    now = int(time.time())
    first = _pool_entry("first", now + model)
    first.last_status = "exhausted"
    first.last_error_reset_at = now + account
    empty = _pool_entry("empty", now + 60)
    empty.access_token = ""
    pool = CredentialPool("anthropic", [first, empty, _pool_entry("last", now + 18000)])
    assert _pooled_run(monkeypatch, context, pool, now + 18000)["failure_resets_at"] == now + 14400


@pytest.mark.parametrize("case", ["missing", "available", "wrong-endpoint", "wrong-provider",
                                  "past", "invalid", "infinite", "error", "timeout", "last-earlier"])
def test_pooled_worker_keeps_the_last_reset_without_a_route_recovery(tmp_path, monkeypatch, case):
    _, context = _bound_claim(tmp_path, monkeypatch)
    now = int(time.time())
    rows = [_pool_entry("one", now + 7200, POOL_THERE if case == "wrong-endpoint" else POOL_HERE)]
    if case == "available":
        rows.append(_pool_entry("free", now - 1))
    pool = None if case == "missing" else CredentialPool("anthropic", rows)
    bad = {"past": now - 1, "invalid": "unknown", "infinite": float("inf")}
    if case in bad:
        rows[0].model_cooldowns["model-a"] = bad[case]
    if case == "error":
        def unavailable(**_kwargs):
            raise ValueError("bad cooldown")
        monkeypatch.setattr(pool, "next_available_deadline", unavailable)
    last = now + (3600 if case == "last-earlier" else 21600)
    receipt = _pooled_run(monkeypatch, context, pool, last,
                          provider="openai" if case == "wrong-provider" else "anthropic",
                          reason="timeout" if case == "timeout" else "rate_limit")
    assert receipt["failure_resets_at"] == last


@pytest.mark.parametrize("last", [None, "unreadable", 1, float("inf")])
def test_pooled_worker_uses_the_pools_reset_when_the_receipt_has_none(tmp_path, monkeypatch, last):
    _, context = _bound_claim(tmp_path, monkeypatch)
    first = int(time.time()) + 7200
    pool = CredentialPool("anthropic", [_pool_entry("one", first)])
    assert _pooled_run(monkeypatch, context, pool, last)["failure_resets_at"] == first


def _local_throttle(name, now):
    entry = _pool_entry(name, now + 21600)
    entry.model_cooldowns = {}
    entry.last_status = "exhausted"
    entry.last_status_at = time.time()
    entry.last_error_code = 429
    return entry


def test_earlier_local_backoff_leaves_the_card_undated(tmp_path, monkeypatch):
    """A local TTL can reopen before another account's 6h window: stamping the 6h window would
    keep the card benched past the first attempt that could work."""
    _, context = _bound_claim(tmp_path, monkeypatch)
    now = int(time.time())
    pool = CredentialPool("anthropic", [
        _local_throttle("local", now),
        _pool_entry("window", now + 21600),
    ])
    assert _pooled_run(monkeypatch, context, pool, now + 21600).get("failure_resets_at") is None


def test_a_last_reset_before_the_local_backoff_is_kept(tmp_path, monkeypatch):
    """The worker's own future reset wins when it is earlier than the route's retry timer."""
    _, context = _bound_claim(tmp_path, monkeypatch)
    now = int(time.time())
    pool = CredentialPool("anthropic", [
        _local_throttle("local", now),
        _pool_entry("window", now + 21600),
    ])
    assert _pooled_run(monkeypatch, context, pool, now + 600)["failure_resets_at"] == now + 600


@pytest.mark.parametrize("kind", ["account", "transient", "quota", "entitlement"])
def test_pooled_worker_does_not_turn_a_local_backoff_into_a_reset(tmp_path, monkeypatch, kind):
    """A local retry timer is not a provider reset: leave the 429 undated and let backoff space it."""
    _, context = _bound_claim(tmp_path, monkeypatch)
    entry = _pool_entry("only", time.time() + 30)
    pool = CredentialPool("anthropic", [entry])
    if kind == "account":
        entry.model_cooldowns = {}
        pool._mark_exhausted(entry, 429, {}, persist=False, failure_reason="rate_limit")
    else:
        entry.model_cooldown_kinds = {"model-a": kind}
    assert pool.next_available_at(model="model-a") is not None
    assert _pooled_run(monkeypatch, context, pool, None).get("failure_resets_at") is None
