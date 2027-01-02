"""Tests for ``/loop --delay [<duration>|HH:MM]`` — hold the first wakeup."""

from __future__ import annotations

import datetime

import pytest


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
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


class TestParseDelay:
    def test_duration(self):
        from hermes_cli.loops import parse_loop_args

        parsed = parse_loop_args("30m check --delay 3h")
        assert parsed["delay"] == 10800
        assert parsed["later"] is False
        assert parsed["prompt"] == "check"

    def test_bare_delay_is_later(self):
        from hermes_cli.loops import parse_loop_args

        parsed = parse_loop_args("30m check --delay")
        assert parsed["later"] is True and parsed["delay"] is None

    def test_clock_time(self):
        from hermes_cli.loops import parse_loop_args

        parsed = parse_loop_args("30m check --delay 22:00")
        seconds = parsed["delay"]
        assert isinstance(seconds, int) and 0 < seconds <= 86400
        now = datetime.datetime.now()
        target = now.replace(hour=22, minute=0, second=0, microsecond=0)
        if target <= now:
            target += datetime.timedelta(days=1)
        assert abs(seconds - (target - now).total_seconds()) < 3

    @pytest.mark.parametrize("text", ["30m check --delay 10x", "30m check --delay 25:00"])
    def test_bad_value_is_an_error(self, text):
        from hermes_cli.loops import parse_loop_args

        parsed = parse_loop_args(text)
        assert parsed["error"] is not None and "--delay" in parsed["error"]

    def test_composes_with_grace(self):
        from hermes_cli.loops import parse_loop_args

        bare = parse_loop_args("30m check --delay --grace 15m")
        assert bare["later"] is True and bare["grace"] == 900 and bare["prompt"] == "check"
        valued = parse_loop_args("30m check --delay 2h --grace")
        assert valued["delay"] == 7200 and valued["grace"] == -1 and valued["prompt"] == "check"


class TestSetAppliesDelay:
    def _state(self, **kwargs):
        from hermes_cli.loops import LoopManager

        mgr = LoopManager(session_id="delay-test")
        return mgr.set("x", interval_seconds=300, **kwargs)

    def test_delay_holds_the_first_wakeup(self, hermes_home):
        state = self._state(delay=10800)
        assert abs((state.next_due_at - state.created_at) - 10800) < 2

    def test_later_still_holds_one_interval(self, hermes_home):
        state = self._state(later=True)
        assert abs((state.next_due_at - state.created_at) - 300) < 2

    def test_delay_wins_over_later(self, hermes_home):
        state = self._state(later=True, delay=7200)
        assert abs((state.next_due_at - state.created_at) - 7200) < 2


class TestLaterIsTheSameFlag:
    def test_bare_later(self):
        from hermes_cli.loops import parse_loop_args

        parsed = parse_loop_args("30m check --later")
        assert parsed["later"] is True and parsed["delay"] is None

    def test_later_takes_a_duration(self):
        from hermes_cli.loops import parse_loop_args

        parsed = parse_loop_args("30m check --later 3h")
        assert parsed["delay"] == 10800 and parsed["prompt"] == "check"

    def test_later_takes_a_clock_time(self):
        from hermes_cli.loops import parse_loop_args

        parsed = parse_loop_args("30m check --later 22:00")
        assert isinstance(parsed["delay"], int) and 0 < parsed["delay"] <= 86400

    def test_a_bad_value_names_later(self):
        from hermes_cli.loops import parse_loop_args

        parsed = parse_loop_args("30m check --later 10x")
        assert parsed["error"] and "--later" in parsed["error"]


class TestClockTimeZones:
    def _until(self, now_tz, hour, minute):
        target = now_tz.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if target <= now_tz:
            target += datetime.timedelta(days=1)
        return (target - now_tz).total_seconds()

    def test_utc_suffix(self):
        from hermes_cli.loops import _parse_delay_token

        now_utc = datetime.datetime.now(datetime.timezone.utc)
        assert abs(_parse_delay_token("22:00Z") - self._until(now_utc, 22, 0)) < 3

    def test_offset_suffix(self):
        from hermes_cli.loops import _parse_delay_token

        now_plus2 = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=2)
        assert abs(_parse_delay_token("22:00+02:00") - self._until(now_plus2, 22, 0)) < 3

    def test_no_suffix_is_local_time(self):
        from hermes_cli.loops import _parse_delay_token

        now_local = datetime.datetime.now()
        assert abs(_parse_delay_token("22:00") - self._until(now_local, 22, 0)) < 3
