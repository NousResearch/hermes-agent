"""Behaviour contracts for quiet hours by default: learned from when the user is active, the
22:00-07:00 fallback with too little to go on, and an explicit ``awareness.quiet_hours`` always wins;
the window in force and where it came from are readable for status."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from awareness.settings import awareness_settings

DAY = datetime(2026, 12, 1, tzinfo=UTC)


def _active(hours: range, days: int = 10) -> list[tuple[datetime, str]]:
    return [(DAY + timedelta(days=d, hours=h, minutes=15), "mail") for d in range(days) for h in hours]


@pytest.mark.parametrize("hours, quiet", [
    (range(7, 23), (23, 7)),   # up at 7, last message at 22:xx
    (range(10, 24), (0, 10)),  # a late riser who works past 23:00
    (range(9, 18), (21, 9)),   # only office hours seen: at most 12 quiet hours, ending when the day starts
])
def test_quiet_hours_follow_the_users_day(hours, quiet):
    from awareness.rhythm import Activity, infer_quiet

    assert infer_quiet(Activity.count(_active(hours)).hours) == quiet


def test_a_stray_late_message_does_not_break_the_rest():
    from awareness.rhythm import Activity, infer_quiet

    moments = _active(range(7, 23)) + [(DAY.replace(hour=3), "slack")]
    assert infer_quiet(Activity.count(moments).hours) == (23, 7)


def test_too_little_activity_or_no_rest_says_nothing():
    from awareness.rhythm import Activity, infer_quiet

    assert infer_quiet(Activity.count(_active(range(7, 23), days=1)[:10]).hours) is None
    assert infer_quiet(Activity.count(_active(range(24))).hours) is None


def test_settings_use_the_learned_window_unless_the_user_set_one():
    from awareness.rhythm import add_activity
    from awareness.settings import QuietSource

    settings = awareness_settings()
    assert (settings.quiet_start.hour, settings.quiet_end.hour, settings.quiet_source) == (22, 7, QuietSource.default)
    assert settings.quiet_label.startswith("10pm-7am (the default")
    add_activity(_active(range(8, 24)))
    settings = awareness_settings()
    assert (settings.quiet_start.hour, settings.quiet_end.hour, settings.quiet_source) == (0, 8, QuietSource.activity)
    assert settings.quiet_label == "12am-8am (from when you're usually active)"
    assert settings.in_quiet_hours(DAY.replace(hour=3)) and not settings.in_quiet_hours(DAY.replace(hour=23))

    from hermes_cli.config import load_config, save_config

    config = load_config()
    config.setdefault("awareness", {})["quiet_hours"] = {"start": "21:30", "end": "06:00"}
    save_config(config)
    settings = awareness_settings()
    assert (f"{settings.quiet_start:%H:%M}", f"{settings.quiet_end:%H:%M}") == ("21:30", "06:00")
    assert settings.quiet_label == "9:30pm-6am (your setting)"


def test_activity_adds_up_between_rebuilds():
    from awareness import rhythm
    from awareness.rhythm import add_activity

    add_activity(_active(range(7, 12)))
    add_activity(_active(range(12, 23)))
    stored = rhythm.read_activity()
    assert stored.samples == 160 and dict(stored.sources) == {"mail": 160}
    assert rhythm.inferred_quiet_hours() is not None
