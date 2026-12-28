"""A config save inside the restart cooldown still reaches the gateway.

The #89034 cooldown coalesces a restart request onto the restart spawned in the last
``GATEWAY_RESTART_COOLDOWN_SECONDS``. For a config save that restart was spawned BEFORE the save
was written, so the gateway it boots runs the old config and nothing restarts it again: the second
of two quick settings saves (Telegram then WhatsApp onboarding, a webhook enable, a Web Access
change) is silently not applied until the next manual restart.
"""
from __future__ import annotations

import subprocess
from unittest.mock import MagicMock

import pytest

from hermes_cli import web_server, web_server_gateway


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class _ManualTimer:
    """``threading.Timer`` stand-in that fires when the test says the delay has passed."""

    booked: list[_ManualTimer] = []
    clock: _Clock

    def __init__(self, delay, fn, args=()):
        self.delay, self.fn, self.args, self.daemon = delay, fn, args, False
        self.booked_at = _ManualTimer.clock.now
        _ManualTimer.booked.append(self)

    def start(self) -> None:
        pass

    def fire(self) -> None:
        self.fn(*self.args)


def _proc(pid: int, *, running: bool = False) -> MagicMock:
    proc = MagicMock(spec=subprocess.Popen)
    proc.pid = pid
    proc.poll.return_value = None if running else 0
    return proc


@pytest.fixture
def restarts(monkeypatch):
    """Every ``gateway restart`` child spawned, with time and timers under the test's control."""
    spawned: list[MagicMock] = []
    clock = _Clock()
    procs: dict = {}
    commands: dict = {}

    def spawn(subcommand, name):
        proc = _proc(1000 + len(spawned))
        spawned.append(proc)
        procs[name], commands[name] = proc, tuple(subcommand)
        return proc

    _ManualTimer.booked, _ManualTimer.clock = [], clock
    monkeypatch.setattr(web_server.time, "monotonic", clock)
    monkeypatch.setattr(web_server.threading, "Timer", _ManualTimer)
    monkeypatch.setattr(web_server_gateway, "_gateway_subcommand", lambda profile, verb: ["gateway", verb])
    monkeypatch.setattr(web_server_gateway, "_spawn_hermes_action", spawn)
    monkeypatch.setattr(web_server_gateway, "_ACTION_PROCS", procs)
    monkeypatch.setattr(web_server_gateway, "_ACTION_COMMANDS", commands)
    monkeypatch.setattr(web_server_gateway, "live_session_refusal", lambda profile, verb: None)
    monkeypatch.setattr(web_server, "_LAST_GATEWAY_RESTART", None)
    monkeypatch.setattr(web_server, "_PENDING_GATEWAY_RESTARTS", {}, raising=False)
    return spawned, clock


def _save(what: str) -> dict:
    return web_server_gateway._restart_gateway_after(None, what=what, label=what)


def _let_due_timers_fire(clock: _Clock) -> None:
    """Fire every booked timer whose delay has passed (a timer it books in turn waits its own delay)."""
    for timer in list(_ManualTimer.booked):
        if not getattr(timer, "fired", False) and timer.booked_at + timer.delay <= clock.now + 1e-9:
            timer.fired = True
            timer.fire()


def test_saves_inside_the_cooldown_get_exactly_one_later_restart(restarts):
    spawned, clock = restarts

    _save("Telegram onboarding")
    clock.now += 3.0
    _save("WhatsApp onboarding")
    clock.now += 2.0
    _save("enabling webhooks")
    assert len(spawned) == 1, "the cooldown still coalesces the requests themselves"

    clock.now = 100.0 + web_server.GATEWAY_RESTART_COOLDOWN_SECONDS
    _let_due_timers_fire(clock)
    assert len(spawned) == 2, "the saves written after the first spawn need a gateway booted after them"

    clock.now += 10 * web_server.GATEWAY_RESTART_COOLDOWN_SECONDS
    _let_due_timers_fire(clock)
    assert len(spawned) == 2, "saves in one window share one follow-up"


def test_follow_up_never_races_the_restart_still_in_flight(restarts):
    spawned, clock = restarts

    _save("Telegram onboarding")
    spawned[0].poll.return_value = None  # the first child is still stopping the old gateway
    clock.now += 1.0
    _save("WhatsApp onboarding")

    clock.now += web_server.GATEWAY_RESTART_COOLDOWN_SECONDS
    _let_due_timers_fire(clock)
    assert len(spawned) == 1, "a live restart child is never raced by a second one"

    spawned[0].poll.return_value = 0
    clock.now += web_server.GATEWAY_RESTART_COOLDOWN_SECONDS
    _let_due_timers_fire(clock)
    assert len(spawned) == 2, "the follow-up waits for the in-flight child instead of being dropped"


def test_a_repeat_request_without_a_config_save_books_nothing(restarts):
    """The #89034 storm (a stale frontend re-firing the restart) must stay one restart."""
    spawned, clock = restarts

    web_server._spawn_gateway_restart(interrupt=True)
    clock.now += 3.5
    web_server._spawn_gateway_restart(interrupt=True)
    clock.now += 10 * web_server.GATEWAY_RESTART_COOLDOWN_SECONDS
    _let_due_timers_fire(clock)

    assert len(spawned) == 1


@pytest.mark.parametrize("user_restart_running", [False, True], ids=["exited", "in-flight"])
def test_follow_up_reuses_a_user_restart_spawned_after_the_save(restarts, user_restart_running):
    """``POST /api/gateway/restart`` spawns ``gateway restart --interrupt``. Pressed after the saves,
    it boots the gateway on the saved config, so the booked follow-up has nothing left to do."""
    spawned, clock = restarts

    _save("Telegram onboarding")
    clock.now += 2.0
    _save("WhatsApp onboarding")
    clock.now += 2.0
    web_server._spawn_gateway_restart(interrupt=True)  # the user presses Restart
    assert len(spawned) == 2
    spawned[1].poll.return_value = None if user_restart_running else 0

    clock.now += web_server.GATEWAY_RESTART_COOLDOWN_SECONDS
    _let_due_timers_fire(clock)
    spawned[1].poll.return_value = 0
    clock.now += 10 * web_server.GATEWAY_RESTART_COOLDOWN_SECONDS
    _let_due_timers_fire(clock)

    assert len(spawned) == 2, "a user restart after the saves already applied them"
