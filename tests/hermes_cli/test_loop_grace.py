"""Tests for ``/loop --grace [<duration>]`` — activity-aware grace window before a due tick."""

from __future__ import annotations

import pytest


# ──────────────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────────────


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME so loop state and the last-loop record stay out of the real one."""
    from pathlib import Path

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))

    from hermes_cli import goals

    cache = getattr(goals, "_DB_CACHE", None)
    if cache is None:
        from hermes_cli.goals import manager as goals_manager

        cache = goals_manager._DB_CACHE
    cache.clear()
    yield home
    cache.clear()


def _mgr(grace, wait=1800, self_paced=False):
    from hermes_cli.loops import LoopManager

    mgr = LoopManager(session_id=f"grace-{grace}-{wait}-{self_paced}")
    state = mgr.set("check the deploy", interval_seconds=None if self_paced else wait, grace=grace)
    state.next_due_at = TestActivityGrace.NOW
    state.ticks_fired = 1  # grace only applies after the first wakeup
    state.created_at = TestActivityGrace.NOW - 100_000
    if self_paced:
        state.current_delay = float(wait)
    return mgr


# ──────────────────────────────────────────────────────────────────────
# Argument parsing
# ──────────────────────────────────────────────────────────────────────


class TestParseGrace:
    @pytest.mark.parametrize(
        "text,interval,prompt,grace",
        [
            ("5m check the deploy --grace 15m", 300, "check the deploy", 900),
            ("30m check --grace", 1800, "check", -1),
            ("30m check", 1800, "check", None),
            ("30m check --grace --times 3", 1800, "check", -1),
            ("keep fixing tests --grace 5m", None, "keep fixing tests", 300),
        ],
    )
    def test_grace_values(self, text, interval, prompt, grace):
        from hermes_cli.loops import parse_loop_args

        parsed = parse_loop_args(text)
        assert parsed["error"] is None
        assert parsed["interval_seconds"] == interval
        assert parsed["prompt"] == prompt
        assert parsed.get("grace") == grace

    def test_bare_grace_leaves_the_times_cap(self):
        from hermes_cli.loops import parse_loop_args

        parsed = parse_loop_args("30m check --grace --times 3")
        assert parsed["times"] == 3

    @pytest.mark.parametrize("text", ["30m check --grace off", "30m check --grace 10x"])
    def test_bad_grace_value_is_an_error(self, text):
        from hermes_cli.loops import parse_loop_args

        parsed = parse_loop_args(text)
        assert parsed["error"] is not None and "--grace" in parsed["error"]


# ──────────────────────────────────────────────────────────────────────
# State
# ──────────────────────────────────────────────────────────────────────


class TestGraceState:
    def test_roundtrip(self):
        from session_rules.automation import LoopState

        state = LoopState(prompt="x", grace_seconds=900)
        assert '"grace_seconds": 900' in state.to_json()
        assert LoopState.from_json(state.to_json()).grace_seconds == 900

    def test_rows_without_the_field_default_to_off(self):
        from session_rules.automation import LoopState

        assert LoopState.from_json('{"prompt":"y","status":"active"}').grace_seconds == 0


# ──────────────────────────────────────────────────────────────────────
# The gate
# ──────────────────────────────────────────────────────────────────────


class TestActivityGrace:
    NOW = 1_000_000.0

    def test_message_inside_the_window_defers(self, hermes_home):
        mgr = _mgr(900)
        assert mgr.apply_activity_grace(self.NOW - 600, self.NOW) is True
        assert mgr.state.next_due_at == self.NOW - 600 + 1800

    def test_message_before_the_window_does_not(self, hermes_home):
        mgr = _mgr(900)
        assert mgr.apply_activity_grace(self.NOW - 1200, self.NOW) is False
        assert mgr.state.next_due_at == self.NOW

    def test_bare_grace_covers_the_whole_wait(self, hermes_home):
        mgr = _mgr(-1)
        assert mgr.apply_activity_grace(self.NOW - 1700, self.NOW) is True

    def test_grace_off_never_defers(self, hermes_home):
        mgr = _mgr(0)
        assert mgr.apply_activity_grace(self.NOW - 60, self.NOW) is False

    def test_no_human_message_never_defers(self, hermes_home):
        mgr = _mgr(900)
        assert mgr.apply_activity_grace(None, self.NOW) is False

    def test_message_after_the_due_time_defers(self, hermes_home):
        mgr = _mgr(900)
        assert mgr.apply_activity_grace(self.NOW + 100, self.NOW) is True

    def test_self_paced_window_is_clamped_to_the_delay(self, hermes_home):
        mgr = _mgr(300, wait=240, self_paced=True)
        assert mgr.apply_activity_grace(self.NOW - 100, self.NOW) is True

    @pytest.mark.parametrize("age,expected", [(400, False), (100, True)])
    def test_self_paced_longer_delay(self, hermes_home, age, expected):
        mgr = _mgr(300, wait=600, self_paced=True)
        assert mgr.apply_activity_grace(self.NOW - age, self.NOW) is expected


    def test_the_first_wakeup_is_never_deferred(self, hermes_home):
        mgr = _mgr(900)
        mgr.state.ticks_fired = 0
        assert mgr.apply_activity_grace(self.NOW - 10, self.NOW) is False
        assert mgr.state.next_due_at == self.NOW

    def test_the_arming_command_is_not_a_human_message(self, hermes_home):
        mgr = _mgr(900)
        mgr.state.ticks_fired = 3
        mgr.state.created_at = self.NOW - 100
        assert mgr.apply_activity_grace(self.NOW - 100, self.NOW) is False
        assert mgr.state.next_due_at == self.NOW

    def test_the_hold_never_exceeds_one_wait_past_the_due(self, hermes_home):
        mgr = _mgr(-1)
        assert mgr.apply_activity_grace(self.NOW + 5000, self.NOW) is True
        assert mgr.state.next_due_at == self.NOW + 1800


class TestDurableActivityStamp:
    def test_round_trip(self, hermes_home):
        from hermes_cli.loops import last_human_activity, note_human_activity

        assert last_human_activity("telegram:1") is None
        note_human_activity("telegram:1", 1700000000.5)
        assert last_human_activity("telegram:1") == 1700000000.5
        assert last_human_activity("telegram:2") is None

    def test_the_stamp_is_not_a_loop_row(self, hermes_home):
        from hermes_cli.loops import last_human_activity, list_active_loops, note_human_activity

        note_human_activity("telegram:1", 1700000000.5)
        assert list_active_loops() == []
        assert last_human_activity("telegram:1") == 1700000000.5
