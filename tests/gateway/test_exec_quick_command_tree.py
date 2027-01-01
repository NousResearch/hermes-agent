"""A ``type: exec`` quick command that times out or is cancelled leaves nothing running.

Killing only the shell left ``sleep 120 & wait``'s sleep alive, and a cancelled await (gateway
shutdown on the WebSocket path) skipped cleanup entirely.
"""
import asyncio
import contextlib
import os
import signal
from pathlib import Path

import psutil
import pytest

from gateway import run_inbound_hooks
from gateway.run_inbound_hooks import GatewayInboundHooksMixin
from tests.leftover_server import leftover_server
from tests.waiting import async_wait_until, wait_until

_TREE = 'echo $$ > shell.pid; sleep 120 & echo $! > child.pid; wait'


def _alive(pid):
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _pid(path: Path):
    text = path.read_text().strip() if path.exists() else ''
    return int(text) if text else None


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
async def test_timed_out_exec_command_kills_its_background_child(tmp_path, monkeypatch):
    monkeypatch.setattr(run_inbound_hooks, '_EXEC_QUICK_COMMAND_TIMEOUT', 2)
    reply = await GatewayInboundHooksMixin()._hm_run_exec_quick_command('probe', _TREE, cwd=str(tmp_path))
    assert reply == run_inbound_hooks.t('gateway.quick_command.timed_out')
    child = _pid(tmp_path / 'child.pid')
    assert child is not None
    await async_wait_until(lambda: not _alive(child), timeout=10, what='the backgrounded sleep to stop')


@pytest.mark.platforms("posix")
@pytest.mark.live_system_guard_bypass  # cleanup-kills a process reparented to init
@pytest.mark.asyncio
async def test_finished_exec_command_answers_and_keeps_the_server_it_started(tmp_path, monkeypatch):
    """The reply used to wait for the server's pipes, say "timed out", and kill the server."""
    monkeypatch.setattr(run_inbound_hooks, '_EXEC_QUICK_COMMAND_TIMEOUT', 20)
    with leftover_server(tmp_path) as (command, still_works):
        reply = await GatewayInboundHooksMixin()._hm_run_exec_quick_command('serve', command, cwd=str(tmp_path))
        assert reply == 'last words'
        await asyncio.to_thread(still_works)


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
async def test_exec_command_with_a_very_long_log_keeps_its_last_line():
    command = r"head -c 18000000 /dev/zero | tr '\0' ' '; echo last words"
    assert await GatewayInboundHooksMixin()._hm_run_exec_quick_command('build', command) == 'last words'


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
async def test_cancelled_exec_command_kills_shell_and_child(tmp_path):
    task = asyncio.create_task(
        GatewayInboundHooksMixin()._hm_run_exec_quick_command('probe', _TREE, cwd=str(tmp_path)))
    child = await async_wait_until(lambda: _pid(tmp_path / 'child.pid'), timeout=10, what='the child pid')
    shell = _pid(tmp_path / 'shell.pid')
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await async_wait_until(lambda: not _alive(shell) and not _alive(child), timeout=10,
                           what='the shell and its child to stop')


def _group_alive(pgid):
    """Any live (non-zombie) process left in the command's process group."""
    for proc in psutil.process_iter(['status']):
        with contextlib.suppress(OSError, psutil.Error):
            if os.getpgid(proc.pid) == pgid and proc.info['status'] != psutil.STATUS_ZOMBIE:
                return True
    return False


async def _start_and_hold_the_loop(tmp_path):
    """Start the command, yield only until its shell is forked, then hold the loop until the shell
    has started its child: whatever the spawn still awaits (asyncio connects the pipes after the
    fork) cannot finish before the test cancels."""
    before = {child.pid for child in psutil.Process().children()}
    task = asyncio.create_task(
        GatewayInboundHooksMixin()._hm_run_exec_quick_command('probe', _TREE, cwd=str(tmp_path)))
    while not {child.pid for child in psutil.Process().children()} - before:
        await asyncio.sleep(0)
    wait_until(lambda: _pid(tmp_path / 'child.pid'), what='the child pid')  # blocks the loop on purpose
    return task, _pid(tmp_path / 'shell.pid')


@contextlib.contextmanager
def _reaping_the_group_on_failure(tmp_path):
    try:
        yield
    finally:  # a red run leaves nothing behind
        if (pgid := _pid(tmp_path / 'shell.pid')) is not None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pgid, signal.SIGKILL)  # windows-footgun: ok — posix-only tests


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
async def test_exec_command_cancelled_twice_as_its_shell_starts_still_stops_the_group(tmp_path):
    """A second cancel (a shutdown repeating its cancel) used to interrupt the cleanup the first
    one started, leaving the shell and its child running."""
    with _reaping_the_group_on_failure(tmp_path):
        task, pgid = await _start_and_hold_the_loop(tmp_path)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await async_wait_until(lambda: not _group_alive(pgid), timeout=10,
                               what="every process in the command's group to stop")


@pytest.mark.platforms("posix")
def test_exec_command_running_when_its_event_loop_shuts_down_stops_the_group(tmp_path):
    """``asyncio.run`` / ``asyncio.Runner`` closing (the gateway exiting) cancels every task, the
    spawn's own included; asyncio then killed the shell alone and its child kept running."""
    with _reaping_the_group_on_failure(tmp_path):
        runner = asyncio.Runner()
        held = {}

        async def start_then_stop_the_loop():
            held['task'], held['pgid'] = await _start_and_hold_the_loop(tmp_path)
            asyncio.get_running_loop().stop()  # ends the loop with the command mid-flight
            await asyncio.Event().wait()

        with pytest.raises(RuntimeError, match='Event loop stopped'):
            runner.run(start_then_stop_the_loop())
        runner.close()
        wait_until(lambda: not _group_alive(held['pgid']), timeout=10,
                   what="every process in the command's group to stop")
