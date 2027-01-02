"""The documented CLI stop --force is also recovery for a disconnected viewer's lease."""

import argparse

from hermes_cli.subcommands.computer_use_screen import build_screen_parser
import pytest


@pytest.mark.platforms("linux")
def test_screen_stop_hands_back_even_when_the_desktop_has_already_exited():
    from bots.desktop import lease

    parser = argparse.ArgumentParser()
    build_screen_parser(parser.add_subparsers(), lambda sub, help_text: sub.add_argument('--json', action='store_true'))
    lease.acquire('disconnected-viewer')
    args = parser.parse_args(['screen', 'stop', '--force'])
    assert args.screen_func(args) == 0
    assert lease.get().holder == lease.AGENT


@pytest.mark.platforms("linux")
def test_screen_stop_refuses_while_a_human_holds_unless_forced(monkeypatch):
    """Same door as display.stop: a runbook or stray `screen stop` must not yank a live takeover."""
    from bots.desktop import lease, runtime

    stopped: list = []
    monkeypatch.setattr(runtime, "stop", lambda: stopped.append(1) or True)
    parser = argparse.ArgumentParser()
    build_screen_parser(parser.add_subparsers(), lambda sub, help_text: sub.add_argument('--json', action='store_true'))
    lease.acquire('human-at-keyboard')
    args = parser.parse_args(['screen', 'stop'])
    assert args.screen_func(args) == 1
    assert lease.get().holder == lease.HUMAN and not stopped
    args = parser.parse_args(['screen', 'stop', '--force'])
    assert args.screen_func(args) == 0
    assert lease.get().holder == lease.AGENT and stopped


@pytest.mark.parametrize("shared", [True, False])
def test_screen_stop_respects_private_tab_on_the_same_screen(monkeypatch, shared):
    from bots.desktop import runtime
    from browser.screen import lease

    stopped = []
    monkeypatch.setattr(runtime, "stop", lambda: stopped.append(True) or True)
    parser = argparse.ArgumentParser()
    build_screen_parser(parser.add_subparsers(), lambda sub, help_text: sub.add_argument("--json", action="store_true"))
    lease.acquire("viewer", shared_display=shared)
    try:
        args = parser.parse_args(["screen", "stop"])
        assert args.screen_func(args) == int(shared)
        assert bool(stopped) is not shared
        if shared:
            args = parser.parse_args(["screen", "stop", "--force"])
            assert args.screen_func(args) == 0
            assert stopped == [True]
    finally:
        lease.release("viewer")
