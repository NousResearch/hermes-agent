"""12/24-hour clock style derived from ``display.timestamp_format``."""

from datetime import datetime

import pytest

import hermes_cli.config as config_mod
from agent import insights
from hermes_cli import clock_format
from hermes_cli.cli_modern_layout import turn_footer


@pytest.mark.parametrize(
    ("fmt", "expected"),
    [
        ("%H:%M", True),
        ("%b-%d %H:%M", True),
        ("%k:%M", True),
        ("%_H:%M", True),
        ("%I:%M %p", False),
        ("%-I:%M %p", False),
        ("%l:%M %p", False),
        ("%%H %I:%M", False),  # escaped %%H is literal text; %I decides
        ("%I %H", False),  # first hour directive wins
        ("%Y-%m-%d", False),  # no hour directive keeps the 12-hour default
        ("", False),
        (None, False),
    ],
)
def test_format_uses_24h(fmt, expected):
    assert clock_format.format_uses_24h(fmt) is expected


def _set_display(monkeypatch, display):
    monkeypatch.setattr(config_mod, "load_config_readonly", lambda: {"display": display})


def test_default_timestamp_format_is_24h(monkeypatch):
    _set_display(monkeypatch, {})
    assert clock_format.use_24h_clock() is True


def test_unreadable_config_falls_back_to_12h(monkeypatch):
    def boom():
        raise OSError("unreadable")

    monkeypatch.setattr(config_mod, "load_config_readonly", boom)
    assert clock_format.use_24h_clock() is False


def test_format_clock_follows_timestamp_format(monkeypatch):
    moment = datetime(2026, 1, 2, 14, 5)
    _set_display(monkeypatch, {"timestamp_format": "%H:%M"})
    assert clock_format.format_clock(moment) == "14:05"
    _set_display(monkeypatch, {"timestamp_format": "%I:%M %p"})
    assert clock_format.format_clock(moment) in ("2:05 PM", "02:05 PM")


def test_turn_footer_uses_configured_clock(monkeypatch):
    monkeypatch.setattr(clock_format, "format_clock", lambda moment=None: "CLOCK")
    assert "1.0s · CLOCK" in turn_footer("1.0s")


def test_insights_hour_label(monkeypatch):
    _set_display(monkeypatch, {"timestamp_format": "%H:%M"})
    assert insights._hour_label(0) == "00:00"
    assert insights._hour_label(14) == "14:00"
    _set_display(monkeypatch, {"timestamp_format": "%I:%M %p"})
    assert insights._hour_label(0) == "12AM"
    assert insights._hour_label(14) == "2PM"
