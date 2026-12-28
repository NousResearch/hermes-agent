"""A fresh turn waits behind a compression that is still committing (#134239).

A compression can outlive its turn, so the next message finds the session idle while the lock is
held; started at once, the turn loads the transcript the compression is about to replace and its
own compression later commits that stale snapshot (double compression). The fresh-turn path now
holds the turn up to the hygiene turn-hold budget, then proceeds as documented.
"""

import asyncio

import pytest
from unittest.mock import AsyncMock, patch

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource, SessionStore


class _FakeAdapter:
    def __init__(self):
        self._pending_messages = {}
        self._active_sessions = {}

    async def send(self, *args, **kwargs):
        pass


def _make_runner(store) -> GatewayRunner:
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="x")})
    runner.adapters = {Platform.TELEGRAM: _FakeAdapter()}
    runner._pending_messages = {}
    runner._voice_mode = {}
    runner._background_tasks = set()
    runner._draining = False
    runner._restart_requested = False
    runner._restart_task_started = False
    runner._restart_detached = False
    runner._restart_via_service = False
    runner._restart_drain_timeout = 0.0
    runner._stop_task = None
    runner._exit_code = None
    runner._update_runtime_status = AsyncMock()
    runner._is_user_authorized = lambda _source: True
    runner.hooks = AsyncMock()
    runner.session_store = store
    runner.delivery_router = AsyncMock()
    return runner


async def _drive(tmp_path, lock, *, budget, release_after_checks=None, first_check_blocker=None):
    """Run one fresh-turn message while ``lock["held"]`` says a compression holds the lock (the
    compression commits once the lock was polled ``release_after_checks`` times); returns
    (reply, lock-held state seen when the turn started)."""
    store = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
    src = SessionSource(platform=Platform.TELEGRAM, chat_id="555020", chat_type="dm", user_id="555020")
    store.get_or_create_session(src)
    runner = _make_runner(store)
    seen = []

    async def _turn(*_a, **_k):
        seen.append(lock["held"])
        return "TURN_REPLY"

    async def _in_flight(_self, _key):
        lock["checks"] = lock.get("checks", 0) + 1
        if lock["checks"] == 1 and first_check_blocker is not None:
            await first_check_blocker.wait()  # the session-store lock is held elsewhere
        if release_after_checks is not None and lock["checks"] > release_after_checks:
            lock["held"] = False
        return lock["held"]

    with (
        patch.object(GatewayRunner, "_handle_message_with_agent", _turn),
        patch.object(GatewayRunner, "_run_post_turn_hooks", AsyncMock()),
        patch.object(GatewayRunner, "_clear_durable_active_turn", AsyncMock()),
        patch.object(GatewayRunner, "_persist_active_agents", lambda self: None),
        patch.object(GatewayRunner, "_session_has_compression_in_flight", _in_flight),
        patch.object(GatewayRunner, "_hygiene_turn_hold_budget", lambda self: budget, create=True),
    ):
        reply = await runner._handle_message(
            MessageEvent(text="follow-up after turn end", message_type=MessageType.TEXT, source=src)
        )
    return reply, seen


@pytest.mark.asyncio
async def test_fresh_turn_starts_after_the_inflight_compression_commits(tmp_path):
    lock = {"held": True, "checks": 0}

    reply, seen = await _drive(tmp_path, lock, budget=5.0, release_after_checks=3)
    assert reply == "TURN_REPLY"
    assert seen == [False], "the turn started while the compression still held the lock"
    assert lock["checks"] >= 3


@pytest.mark.asyncio
async def test_fresh_turn_proceeds_once_the_turn_hold_budget_elapses(tmp_path):
    lock = {"held": True}
    reply, seen = await _drive(tmp_path, lock, budget=0.3)
    assert reply == "TURN_REPLY"
    assert seen == [True]


@pytest.mark.asyncio
async def test_a_slow_first_compression_check_is_bounded_by_the_hold_budget(tmp_path):
    lock = {"held": False}
    store_lock = asyncio.Event()
    try:
        # Far above the 0.05s budget: only a check that never shares the deadline outlasts it.
        reply, seen = await asyncio.wait_for(
            _drive(tmp_path, lock, budget=0.05, first_check_blocker=store_lock), 5.0,
        )
    finally:
        store_lock.set()
    assert reply == "TURN_REPLY"
    assert seen == [False]
