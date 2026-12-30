"""display.reduced_motion resolution: explicit settings beat the
screen-reader probe, and the probe never stalls startup."""
from __future__ import annotations

import subprocess

import pytest

from hermes_cli import accessibility


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("HERMES_REDUCED_MOTION", raising=False)
    monkeypatch.delenv("HERMES_SCREEN_READER", raising=False)
    accessibility.reset_caches()
    yield
    accessibility.reset_caches()


def test_explicit_settings_beat_the_screen_reader_probe(monkeypatch):
    monkeypatch.setenv("HERMES_SCREEN_READER", "1")
    # Probe says reader → auto on.
    assert accessibility.reduced_motion_enabled({}) is True
    # display.reduced_motion: false is the user's word: animations stay.
    assert accessibility.reduced_motion_enabled({"reduced_motion": False}) is False
    # The launch-time env override beats both.
    monkeypatch.setenv("HERMES_REDUCED_MOTION", "0")
    assert accessibility.reduced_motion_enabled({"reduced_motion": True}) is False
    # No reader, nothing configured → animations on.
    monkeypatch.setenv("HERMES_SCREEN_READER", "0")
    monkeypatch.delenv("HERMES_REDUCED_MOTION")
    accessibility.reset_caches()
    assert accessibility.reduced_motion_enabled({}) is False


def test_probe_is_bounded_and_fails_closed_to_animations(monkeypatch):
    """A hung/absent probe command means 'no reader' and returns within the timeout budget."""
    monkeypatch.setattr(accessibility.sys, "platform", "linux")
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/nonexistent")
    seen: list[float] = []

    def hung(argv, **kwargs):
        seen.append(kwargs["timeout"])
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(accessibility.subprocess, "run", hung)
    assert accessibility.screen_reader_active() is False
    assert seen and all(t <= accessibility._PROBE_TIMEOUT_S for t in seen)
    # No display config, no reader → the per-process default keeps animations on.
    monkeypatch.setattr(
        "hermes_cli.config.load_config_readonly", lambda: {"display": {}}
    )
    assert accessibility.reduced_motion_enabled() is False


@pytest.mark.parametrize("reduced", [True, False])
def test_every_repainting_cli_spinner_obeys_the_switch(monkeypatch, reduced):
    """The composer's status rule (default layout) and the slash-command spinner share the switch."""
    from cli import HermesCLI
    from hermes_cli.cli_modern_layout import top_rule_fragments

    monkeypatch.setenv("HERMES_REDUCED_MOTION", "1" if reduced else "0")
    cli = HermesCLI.__new__(HermesCLI)
    cli._agent_running, cli._spinner_text = True, "running tests"
    monkeypatch.setattr(HermesCLI, "_get_tui_terminal_width", lambda self: 80)
    monkeypatch.setattr(HermesCLI, "_spinner_token_flow", lambda self: "")
    monkeypatch.setattr(HermesCLI, "_get_status_bar_session_title", lambda self: "")
    shown = {"rule": set(), "command": set()}
    for tenth in range(10):
        monkeypatch.setattr(accessibility.time, "monotonic", lambda now=tenth / 10 + 0.05: now)
        shown["rule"].add("".join(text for _, text in top_rule_fragments(cli)))
        shown["command"].add(cli._command_spinner_frame())
    assert {name: len(frames) for name, frames in shown.items()} == dict.fromkeys(shown, 1 if reduced else 10)
