"""#170103: ``/loop <new spec>`` sent while a turn runs is rejected. The rejection only points at
``/loop status / pause / stop`` when the session has a loop for them to act on; otherwise
``/loop stop`` answers "No active loop." and the user is left retrying."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    from pathlib import Path

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli.goals import manager as goals
    goals._DB_CACHE.clear()
    yield home
    goals._DB_CACHE.clear()


def _busy_loop(session_id: str, arg: str) -> str:
    from gateway.run_busy import GatewayBusySessionMixin
    from gateway.run_goals import GatewayGoalsMixin

    class Runner(GatewayBusySessionMixin, GatewayGoalsMixin):
        pass

    runner = object.__new__(Runner)

    async def run_in_executor(fn, *args):
        return fn(*args)

    async def get_or_create_session(source, **_kw):
        return SimpleNamespace(session_id=session_id)

    runner._run_in_executor_with_context = run_in_executor
    runner.async_session_store = SimpleNamespace(get_or_create_session=get_or_create_session)
    event = SimpleNamespace(get_command_args=lambda: arg, source=None, internal=False)
    return asyncio.run(runner._busy_loop_command(event, session_id, None))


def test_new_loop_mid_run_without_a_loop_points_at_stop(hermes_home):
    from agent.i18n import t

    assert _busy_loop("s-none", "10m check the build") == t("gateway.busy.reject_loop_no_loop")


@pytest.mark.parametrize("paused", [False, True])
def test_new_loop_mid_run_with_a_loop_points_at_its_controls(hermes_home, paused):
    from agent.i18n import t
    from hermes_cli.loops import LoopManager, dispatch_loop_command

    dispatch_loop_command(LoopManager("s-loop"), "10m check CI")
    if paused:
        dispatch_loop_command(LoopManager("s-loop"), "pause")

    assert _busy_loop("s-loop", "5m check the build") == t("gateway.busy.reject_loop")
