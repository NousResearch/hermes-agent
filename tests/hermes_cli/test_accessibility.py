"""display.reduced_motion resolution: explicit settings beat the
screen-reader probe, and the probe never stalls startup."""
from __future__ import annotations

import subprocess

import pytest

from hermes_cli import accessibility
from hermes_constants import get_hermes_home


@pytest.fixture(autouse=True)
def _fresh():
    accessibility.reduced_motion_enabled.cache_clear()
    yield
    accessibility.reduced_motion_enabled.cache_clear()


@pytest.mark.parametrize(("saved", "reader", "reduced"), [
    ("true", False, True), ("false", True, False), (None, True, True), (None, False, False)])
def test_saved_setting_beats_the_screen_reader_probe(monkeypatch, saved, reader, reduced):
    if saved:
        (get_hermes_home() / "config.yaml").write_text(f"display:\n  reduced_motion: {saved}\n", encoding="utf-8")
    monkeypatch.setattr(accessibility, "screen_reader_active", lambda: reader)
    assert accessibility.reduced_motion_enabled() is reduced


def test_hung_probe_is_bounded_and_reads_as_no_reader(monkeypatch):
    def hung(argv, **kwargs):
        assert kwargs["timeout"] <= 0.5
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    monkeypatch.setattr(accessibility.subprocess, "run", hung)
    assert accessibility._run_probe(["probe"]) == ""


@pytest.mark.parametrize("reduced", [True, False])
def test_every_repainting_cli_spinner_obeys_the_switch(monkeypatch, reduced):
    """The composer's status rule (default layout) and the slash-command spinner share the switch."""
    from cli import HermesCLI
    from hermes_cli.cli_modern_layout import top_rule_fragments

    monkeypatch.setattr(accessibility, "screen_reader_active", lambda: reduced)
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
