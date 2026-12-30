"""The platform-lock acquire must not run on the event loop.

``_acquire_platform_lock`` is file I/O, and on the explicit ``--replace`` takeover path it polls for the
old owner's exit with ``time.sleep`` for up to ~15 s. Every adapter calls it from ``async def connect()``,
so inline it stalls every other adapter and heartbeat in the process.
"""

import ast
import asyncio
import threading
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from gateway.platforms.base import BasePlatformAdapter
from tests.waiting import async_wait_until

REPO = Path(__file__).resolve().parents[2]


class _StubAdapter(BasePlatformAdapter):
    platform = MagicMock(value="telegram")

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        pass

    async def send(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def get_chat_info(self, chat_id: str) -> dict[str, Any]:
        return {}


@pytest.fixture()
def adapter():
    obj = _StubAdapter.__new__(_StubAdapter)
    obj._platform_lock_scope = None
    obj._platform_lock_identity = None
    return obj


class _GatedAcquire:
    """A sync acquire that blocks its thread until the test opens the gate."""

    def __init__(self, monkeypatch, result=True):
        self.entered, self.gate, self.threads, self.released = threading.Event(), threading.Event(), [], []

        def acquire(adapter, scope, identity, resource_desc):
            self.threads.append(threading.current_thread())
            self.entered.set()
            assert self.gate.wait(10), "the test never opened the gate"
            return result

        monkeypatch.setattr(_StubAdapter, "_acquire_platform_lock", acquire)
        monkeypatch.setattr(_StubAdapter, "_release_platform_lock", lambda adapter: self.released.append(True))

    async def start_and_cancel(self, adapter):
        """Cancel an acquire while its worker is inside the blocking call."""
        task = asyncio.create_task(adapter._acquire_platform_lock_async("s", "i", "desc"))
        await async_wait_until(self.entered.is_set, what="the worker entered the acquire")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def _drain_executor():
    """Every worker submitted so far has finished and its done-callbacks have run on the loop."""
    await asyncio.get_running_loop().shutdown_default_executor()
    for _ in range(5):
        await asyncio.sleep(0)


def test_acquire_runs_off_the_loop_and_the_loop_stays_free(adapter, monkeypatch):
    stub = _GatedAcquire(monkeypatch)

    async def scenario():
        task = asyncio.create_task(adapter._acquire_platform_lock_async("telegram-bot-token", "tok", "Telegram bot token"))
        # Only a free loop gets to see the worker blocked and then open its gate.
        await async_wait_until(stub.entered.is_set, what="the worker entered the acquire")
        assert not task.done()
        stub.gate.set()
        return await task, threading.current_thread()

    ok, loop_thread = asyncio.run(scenario())
    assert ok is True
    assert stub.threads[0] is not loop_thread
    assert stub.released == []


@pytest.mark.parametrize(("acquired", "released"), [(True, [True]), (False, [])])
def test_cancelled_acquire_releases_only_a_lock_it_took(adapter, monkeypatch, acquired, released):
    stub = _GatedAcquire(monkeypatch, result=acquired)

    async def scenario():
        await stub.start_and_cancel(adapter)
        stub.gate.set()
        await _drain_executor()

    asyncio.run(scenario())
    assert stub.released == released


def test_cancelled_acquire_leaves_a_newer_acquire_alone(adapter, monkeypatch):
    stub = _GatedAcquire(monkeypatch)

    async def scenario():
        await stub.start_and_cancel(adapter)
        # A retry connect on the same adapter acquires the same pair before the orphan lands.
        retry = asyncio.create_task(adapter._acquire_platform_lock_async("s", "i", "desc"))
        await async_wait_until(lambda: len(stub.threads) == 2, what="the retry entered the acquire")
        stub.gate.set()
        assert await retry is True
        await _drain_executor()

    asyncio.run(scenario())
    assert stub.released == [], "the cancelled acquire released the lock a retry connect now holds"


def _direct_acquire_calls_in_async_bodies(tree):
    hits = []

    def scan(node, fn):
        if isinstance(node, (ast.FunctionDef, ast.Lambda)):
            return
        if isinstance(node, ast.AsyncFunctionDef) and node is not fn:
            walk_async(node)
            return
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "_acquire_platform_lock"):
            hits.append((fn.name, node.lineno))
        for child in ast.iter_child_nodes(node):
            scan(child, fn)

    def walk_async(fn):
        for stmt in fn.body:
            scan(stmt, fn)

    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef):
            walk_async(node)
    return sorted(set(hits))


def test_no_coroutine_calls_the_blocking_acquire_directly():
    files = sorted((REPO / "gateway").rglob("*.py")) + sorted((REPO / "plugins" / "platforms").rglob("*.py"))
    offenders = []
    for path in files:
        hits = _direct_acquire_calls_in_async_bodies(ast.parse(path.read_text(encoding="utf-8")))
        offenders += [f"{path.relative_to(REPO)}:{ln} in {fn}()" for fn, ln in hits]
    assert not offenders, "blocking _acquire_platform_lock() on the loop; use _acquire_platform_lock_async: " + ", ".join(offenders)


def test_contract_fires_on_a_direct_call():
    tree = ast.parse(
        "async def connect(self):\n"
        "    if not self._acquire_platform_lock('s', 'i', 'd'):\n"
        "        return False\n"
        "    await asyncio.to_thread(lambda: self._acquire_platform_lock('s', 'i', 'd'))\n")
    assert _direct_acquire_calls_in_async_bodies(tree) == [("connect", 2)]
