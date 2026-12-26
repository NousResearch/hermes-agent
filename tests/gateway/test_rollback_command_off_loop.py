"""Gateway ``/rollback`` keeps the event loop serving other chats while it waits for the store lock.

An explicit rollback waits up to the git timeout for another session's snapshot to release the
checkpoint store lock. Every chat shares the gateway's loop, so that wait (and the restore's git work)
must run on a worker thread: here a second chat's step has to run while the store lock is still held,
and a cancelled ``/rollback`` keeps its task (so its chat) until it restored exactly once and freed the lock.
"""

import asyncio
import shutil
import threading

import pytest

import agent.checkpoints.manager as cpm
import gateway.run as gateway_run
from hermes_cli import runtime_state
from agent.checkpoints.pruning import PruneError, store_lock
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git required for /rollback")


def _runner():
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.session_store = None
    runner.config = None
    return runner


def _event(text: str) -> MessageEvent:
    source = SessionSource(platform=Platform.TELEGRAM, user_id="user-1", chat_id="chat-1",
                           user_name="tester", chat_type="dm")
    return MessageEvent(text=text, source=source)


@pytest.fixture()
def project(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("checkpoints:\n  enabled: true\n", encoding="utf-8")
    monkeypatch.setattr(gateway_run, "_hermes_home", home, raising=False)
    work = tmp_path / "project"
    work.mkdir()
    (work / "main.py").write_text("before\n", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_CWD", str(work))
    assert cpm.CheckpointManager(enabled=True, max_snapshots=50).ensure_checkpoint(str(work), "baseline") is True
    (work / "main.py").write_text("after\n", encoding="utf-8")
    return work


@pytest.fixture()
def lock_waits(monkeypatch):
    """Set when a caller starts WAITING for the store lock (the rollback's bounded wait)."""
    waiting = threading.Event()
    real = runtime_state._lock

    def spy(fd, *args, **kwargs):
        if kwargs.get("wait"):
            waiting.set()
        return real(fd, *args, **kwargs)
    monkeypatch.setattr(runtime_state, "_lock", spy)
    return waiting


class _Holder:
    """Another session mid-snapshot: holds the real store lock until the loop proves it ran (or 5 s)."""

    def __init__(self):
        self.held, self.release, self.released_by_loop = threading.Event(), threading.Event(), None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        with store_lock(cpm._resolve_checkpoint_base()):
            self.held.set()
            self.released_by_loop = self.release.wait(timeout=5)

    async def __aenter__(self):
        self.thread.start()
        assert await asyncio.to_thread(self.held.wait, 5)
        return self

    async def __aexit__(self, *exc):
        self.release.set()
        await asyncio.to_thread(self.thread.join, 10)


@pytest.mark.asyncio
async def test_second_chat_runs_while_rollback_waits_for_the_store_lock(project, lock_waits):
    async with _Holder() as holder:
        task = asyncio.create_task(_runner()._handle_rollback_command(_event("/rollback 1 --all")))
        await asyncio.sleep(0)  # the handler takes its first step
        assert await asyncio.to_thread(lock_waits.wait, 5)
        holder.release.set()  # this line running on the loop IS the second chat's step
        reply = await asyncio.wait_for(task, 30)
    assert holder.released_by_loop is True, "the loop was blocked while /rollback waited for the store lock"
    assert "after" not in (project / "main.py").read_text(encoding="utf-8")
    assert (project / "main.py").read_text(encoding="utf-8") == "before\n", reply


@pytest.mark.asyncio
async def test_cancelled_rollback_holds_its_task_until_the_one_restore_frees_the_lock(project, lock_waits, monkeypatch):
    restores = []
    real_restore = cpm.CheckpointManager._restore

    def counting(self, *args, **kwargs):
        restores.append(args[1])
        return real_restore(self, *args, **kwargs)
    monkeypatch.setattr(cpm.CheckpointManager, "_restore", counting)
    async with _Holder() as holder:
        task = asyncio.create_task(_runner()._handle_rollback_command(_event("/rollback 1 --all")))
        await asyncio.sleep(0)
        assert await asyncio.to_thread(lock_waits.wait, 5)
        task.cancel()  # /stop while the worker waits: the worker cannot be interrupted
        task.cancel()  # a repeated /stop changes nothing
        for _ in range(3):
            await asyncio.sleep(0)  # the cancellation is delivered: a plain to_thread await ends here
        assert not task.done(), "the chat's task ended while its restore worker was still pending"
        holder.release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 30)
    # The task ends only after the worker: exactly one restore, applied, and the lock is free again.
    assert len(restores) == 1
    assert (project / "main.py").read_text(encoding="utf-8") == "before\n"
    assert await asyncio.to_thread(_acquire_store_lock_once) is True


def _acquire_store_lock_once() -> bool:
    for _ in range(200):
        try:
            with store_lock(cpm._resolve_checkpoint_base()):
                return True
        except PruneError:
            threading.Event().wait(0.05)
    return False
