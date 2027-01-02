"""Invariant: ``/stop`` ends the session's BACKGROUND delegate_task children too — whether the session is
mid-turn (busy fast path) or idle after the dispatching turn already ended — instead of only the in-turn
children, leaving the detached unit to run to completion and wake the chat later. See #114456.

Real ``GatewayRunner`` + real ``BasePlatformAdapter`` subclass; the background unit is a real
``agent.subagents.background`` registry record whose ``interrupt_fn`` is the observable.
"""
import asyncio
import threading
from unittest.mock import MagicMock

import pytest

import agent.subagents.background as ad
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource, build_session_key
from tests.gateway.restart_test_helpers import make_restart_runner
from tests.waiting import async_wait_until, wait_until


class _Adapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="x"), Platform.TELEGRAM)

    @property
    def name(self):
        return "telegram"

    async def connect(self, *, is_reconnect=False):
        return True

    async def disconnect(self):
        pass

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        return SendResult(success=True)

    async def get_chat_info(self, chat_id):
        return {"id": chat_id, "type": "private"}


@pytest.fixture(autouse=True)
def _reset_async_delegation():
    ad._reset_for_tests()
    yield
    ad._reset_for_tests()


def _seed_unit(session_key: str, parent_session_id: str = "") -> MagicMock:
    """A live background unit as ``_dispatch_background`` registers it (running, routed by session_key)."""
    fn = MagicMock()
    with ad._records_lock:
        ad._records["deleg_bg1"] = {"delegation_id": "deleg_bg1", "status": "running", "session_key": session_key,
                                    "origin_ui_session_id": "", "parent_session_id": parent_session_id, "interrupt_fn": fn}
    return fn


@pytest.mark.asyncio
@pytest.mark.parametrize("session_state", ["idle", "busy"])
async def test_stop_ends_background_delegations_of_the_session(monkeypatch, session_state):
    monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "u1")
    adapter = _Adapter()
    runner = GatewayRunner(config=GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="x")}))
    runner.adapters = {Platform.TELEGRAM: adapter}
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="c1", chat_type="dm", user_id="u1", user_name="tester")
    key = adapter._event_session_key(MessageEvent(text="", message_type=MessageType.TEXT, source=source))
    stop_fn = _seed_unit(key)
    other_fn = MagicMock()
    with ad._records_lock:
        ad._records["deleg_other"] = {"delegation_id": "deleg_other", "status": "running", "session_key": "agent:main:telegram:dm:c2",
                                      "origin_ui_session_id": "", "parent_session_id": "", "interrupt_fn": other_fn}

    if session_state == "busy":
        await runner._interrupt_and_clear_session(key, source, interrupt_reason="stop", invalidation_reason="stop_command")
    else:
        reply = await runner._handle_stop_command(MessageEvent(text="/stop", message_type=MessageType.TEXT, source=source))
        # The chat is told something WAS stopped, not "No active task to stop."
        assert "Stopped" in str(getattr(reply, "text", reply))

    stop_fn.assert_called_once()
    other_fn.assert_not_called()  # another chat's background work is untouched


def _dispatch(name: str, session_key: str, runner, **kw) -> dict:
    return ad.dispatch_async_delegation_batch(
        goals=[name], context=None, toolsets=None, role="leaf", model="m", session_key=session_key,
        delegation_id=name, runner=runner, max_async_children=1, **kw)


@pytest.fixture
def one_running_one_waiting():
    """One slot held by another chat's unit; ``key``'s unit waits for it. ``ran`` lists the units that started."""
    release, ran = threading.Event(), []

    def unit(name):
        def run():
            ran.append(name)
            assert name != "holder" or release.wait(60)
            return {"results": []}
        return run

    def start(key):
        _dispatch("holder", "another-chat", unit("holder"))
        _dispatch("waiting", key, unit("waiting"), may_wait=True)
        wait_until(lambda: ran == ["holder"], what="the running unit")
        assert ad.is_waiting("waiting")

        def finish():
            release.set()
            wait_until(lambda: ad.active_count() == 0, what="every unit to settle")
            return ran
        return finish
    yield start
    release.set()


@pytest.mark.asyncio
async def test_a_gateway_stop_drains_the_running_child_and_never_starts_the_waiting_one(one_running_one_waiting):
    finish = one_running_one_waiting("chat")
    runner, _ = make_restart_runner()
    stopping = asyncio.create_task(runner.stop())
    await async_wait_until(lambda: runner._draining, what="the stop to begin")
    late = _dispatch("late", "chat", lambda: pytest.fail("a call made while stopping must not wait for a slot"),
                     may_wait=True)
    ran = await asyncio.to_thread(finish)
    await stopping
    assert ran == ["holder"]
    assert late["status"] == "rejected"


@pytest.mark.asyncio
async def test_a_stop_that_ends_another_run_of_the_chat_also_drops_the_callers_waiting_child(
        monkeypatch, one_running_one_waiting):
    """The caller's own key has no run, so /stop ends the chat's other run and answers early."""
    monkeypatch.setenv("SLACK_ALLOWED_USERS", "u1")
    runner = GatewayRunner(config=GatewayConfig(platforms={Platform.SLACK: PlatformConfig(enabled=True, token="x")}))
    thread, top_level = (SessionSource(platform=Platform.SLACK, chat_type=kind, chat_id="C9", thread_id="170.100",
                                       user_id="u1", scope_id="T1") for kind in ("thread", "channel"))
    finish = one_running_one_waiting(build_session_key(thread))
    runner._running_agents[build_session_key(top_level)] = MagicMock(session_id="top-level")
    await runner._handle_stop_command(MessageEvent(text="/stop", message_type=MessageType.TEXT, source=thread))
    assert await asyncio.to_thread(finish) == ["holder"]
