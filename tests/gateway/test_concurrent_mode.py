"""Tests for concurrent busy_input_mode.

Covers:
- Concurrent task spawning (via busy handler and inbound running-session fast path)
- Concurrency limit enforcement
- Task cancellation (per-session and all) with agent.interrupt()
- Graceful shutdown draining with agent.interrupt() and executor cleanup
- Cleanup callback
- Config-driven max_concurrent_tasks (config.yaml only, no HERMES_* env override)
- Executor sized from resolved display.max_concurrent_tasks
- Status reporting
- Debounced acknowledgments
"""

import asyncio
import concurrent.futures
import os
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource, build_session_key


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

class _FakeAdapter:
    """Minimal adapter stub for testing."""

    def __init__(self):
        self.name = "telegram"
        self.sent_messages = []
        self.sent_media = []

    async def _send_with_retry(self, chat_id, content, **kwargs):
        self.sent_messages.append({"chat_id": chat_id, "content": content, **kwargs})

    async def _send_media(self, chat_id, path, **kwargs):
        self.sent_media.append({"chat_id": chat_id, "path": path, **kwargs})

    def extract_media(self, text):
        return [], text

    def extract_images(self, text):
        return [], text


def _make_runner(max_concurrent=3):
    """Create a minimal GatewayRunner with concurrent mode enabled."""
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="***")}
    )
    adapter = _FakeAdapter()
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._sessions = {}
    runner._pending_approvals = {}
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
    runner._executor_lock = threading.Lock()
    runner._executor = None
    runner._housekeeping_executor = None
    runner._executor_closing = False
    runner._update_runtime_status = MagicMock()
    runner._is_user_authorized = lambda _source: True
    runner._is_user_authorized_for_source = lambda _source: True
    runner._admit_bot_message_for_source = lambda _source: True
    runner._admit_bot_chain = lambda _event: True
    runner._mute_drops = lambda _event: False
    runner._route_plaintext_approval_while_busy = AsyncMock(return_value=False)
    runner._busy_command_turn = AsyncMock(return_value=(False, None))
    runner._delivery_adapter_for = lambda source: runner.adapters.get(source.platform)
    runner.hooks = MagicMock()
    runner.hooks.emit = AsyncMock()
    runner.session_store = MagicMock()
    runner.delivery_router = MagicMock()

    # Concurrent mode fields
    runner._concurrent_tasks = {}
    runner._concurrent_tasks_ts = {}
    runner._concurrent_agents = {}
    runner._concurrent_counter = 0
    runner._concurrent_executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrent)
    runner._busy_input_mode = "concurrent"
    runner._busy_text_mode = "interrupt"
    runner._busy_input_modes_by_profile = {}
    runner._busy_text_modes_by_profile = {}
    runner._busy_ack_ts = {}
    runner._ephemeral_system_prompt = ""
    runner._max_concurrent_tasks = max_concurrent

    return runner, adapter


def _make_event(text="hello", chat_id="12345", user_id="u1"):
    source = SessionSource(
        platform=Platform.TELEGRAM, chat_id=chat_id, chat_type="dm",
        user_id=user_id,
    )
    return MessageEvent(text=text, message_type=MessageType.TEXT, source=source)


# ------------------------------------------------------------------
# Test: Basic concurrent task spawning
# ------------------------------------------------------------------

@pytest.mark.asyncio
async def test_concurrent_task_spawns_independent_agent():
    """When busy_input_mode is 'concurrent' and a session has a running agent,
    a new message should spawn an independent agent task."""
    runner, adapter = _make_runner()
    event = _make_event()
    session_key = build_session_key(event.source)

    runner._running_agents[session_key] = MagicMock()

    async def mock_concurrent(ev, sk, tid):
        return None

    with patch.object(runner, "_run_concurrent_agent", mock_concurrent):
        result = await runner._handle_active_session_busy_message(
            event, session_key
        )

    assert result is True
    assert len(runner._concurrent_tasks.get(session_key, [])) == 1
    assert runner._concurrent_counter == 1


@pytest.mark.asyncio
async def test_hm_handle_running_session_message_concurrent_mode():
    """Inbound running-session fast path should also spawn concurrent tasks."""
    runner, adapter = _make_runner()
    event = _make_event("parallel work")
    session_key = build_session_key(event.source)
    runner._running_agents[session_key] = MagicMock()
    runner._hm_busy_slash_or_photo = AsyncMock(return_value=(False, None))
    runner._busy_skill_turn = AsyncMock(return_value=(False, None))
    runner._hm_busy_telegram_grace_queue = MagicMock(return_value=False)
    runner._clarify_takeover = MagicMock(return_value=False)

    async def mock_concurrent(ev, sk, tid):
        await asyncio.sleep(10)

    with patch.object(runner, "_run_concurrent_agent", mock_concurrent):
        result = await runner._hm_handle_running_session_message(
            event, event.source, session_key
        )

    assert result is None
    assert len(runner._concurrent_tasks.get(session_key, [])) == 1
    runner.cancel_all_concurrent_tasks()
    await asyncio.sleep(0.05)


# ------------------------------------------------------------------
# Test: Concurrency limit enforcement
# ------------------------------------------------------------------

@pytest.mark.asyncio
async def test_concurrent_limit_rejected():
    """When max_concurrent_tasks is reached, new messages should be rejected."""
    runner, adapter = _make_runner(max_concurrent=2)
    event = _make_event()
    session_key = build_session_key(event.source)
    runner._running_agents[session_key] = MagicMock()

    async def mock_concurrent(ev, sk, tid):
        await asyncio.sleep(10)

    with patch.object(runner, "_run_concurrent_agent", mock_concurrent):
        await runner._handle_active_session_busy_message(event, session_key)
        await runner._handle_active_session_busy_message(_make_event("second"), session_key)

    assert len(runner._concurrent_tasks[session_key]) == 2

    with patch.object(runner, "_run_concurrent_agent", mock_concurrent):
        result = await runner._handle_active_session_busy_message(
            _make_event("third"), session_key
        )

    assert result is True
    assert any("已满" in msg["content"] for msg in adapter.sent_messages)
    assert len(runner._concurrent_tasks[session_key]) == 2

    runner.cancel_all_concurrent_tasks()
    await asyncio.sleep(0.05)


# ------------------------------------------------------------------
# Test: Cancel concurrent tasks per session & interrupt agent
# ------------------------------------------------------------------

@pytest.mark.asyncio
async def test_cancel_concurrent_tasks_session_interrupts_agents():
    """cancel_concurrent_tasks should cancel asyncio tasks AND call agent.interrupt()."""
    runner, _ = _make_runner()
    session_key = "test-session"
    runner._running_agents[session_key] = MagicMock()

    async def long_task():
        await asyncio.sleep(100)

    tasks = []
    agents = []
    for i in range(3):
        task = asyncio.create_task(long_task())
        tid = f"concurrent-{i + 1}"
        task.set_name(tid)
        agent = MagicMock()
        runner._concurrent_agents[tid] = agent
        tasks.append(task)
        agents.append(agent)

    runner._concurrent_tasks[session_key] = tasks

    cancelled = runner.cancel_concurrent_tasks(session_key)
    assert cancelled == 3

    await asyncio.sleep(0.05)
    for task, agent in zip(tasks, agents):
        assert task.cancelled()
        agent.interrupt.assert_called_once()


# ------------------------------------------------------------------
# Test: Cancel all concurrent tasks
# ------------------------------------------------------------------

@pytest.mark.asyncio
async def test_cancel_all_concurrent_tasks():
    """cancel_all_concurrent_tasks should cancel tasks across all sessions."""
    runner, _ = _make_runner()

    async def long_task():
        await asyncio.sleep(100)

    for sk in ["session-a", "session-b", "session-c"]:
        tasks = [asyncio.create_task(long_task()) for _ in range(2)]
        runner._concurrent_tasks[sk] = tasks

    total = runner.cancel_all_concurrent_tasks()
    assert total == 6

    await asyncio.sleep(0.05)
    for tasks in runner._concurrent_tasks.values():
        for task in tasks:
            assert task.cancelled()


# ------------------------------------------------------------------
# Test: Drain concurrent tasks (complete, timeout + agent interrupt + executor cleanup)
# ------------------------------------------------------------------

@pytest.mark.asyncio
async def test_drain_concurrent_tasks_completes():
    """_drain_concurrent_tasks should wait for tasks to finish."""
    runner, _ = _make_runner()
    results = []

    async def quick_task():
        await asyncio.sleep(0.05)
        results.append("done")

    tasks = [asyncio.create_task(quick_task()) for _ in range(3)]
    runner._concurrent_tasks["session-1"] = tasks

    finished = await runner._drain_concurrent_tasks(timeout=5.0)
    assert finished is True
    assert len(results) == 3


@pytest.mark.asyncio
async def test_drain_concurrent_tasks_timeout_interrupts_agent_and_cleans_executor():
    """_drain_concurrent_tasks on timeout must interrupt running AIAgent workers
    and wait for executor cleanup rather than only cancelling the asyncio wrapper."""
    runner, _ = _make_runner(max_concurrent=2)

    worker_started = threading.Event()
    interrupt_signal = threading.Event()
    worker_exited = threading.Event()

    fake_agent = MagicMock()
    fake_agent.interrupt.side_effect = lambda: interrupt_signal.set()

    def blocking_run_conversation():
        worker_started.set()
        interrupt_signal.wait(timeout=5.0)
        worker_exited.set()
        return {"final_response": "interrupted"}

    async def executor_backed_task():
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(runner._concurrent_executor, blocking_run_conversation)

    task = asyncio.create_task(executor_backed_task())
    task.set_name("concurrent-42")
    runner._concurrent_agents["concurrent-42"] = fake_agent
    runner._concurrent_tasks["session-1"] = [task]

    # Wait until the worker thread is actually executing inside run_in_executor.
    assert await asyncio.to_thread(worker_started.wait, 2.0)

    finished = await runner._drain_concurrent_tasks(timeout=0.05)
    assert finished is False
    fake_agent.interrupt.assert_called_once()
    assert worker_exited.is_set()
    assert runner._concurrent_executor is None


@pytest.mark.asyncio
async def test_drain_concurrent_tasks_empty():
    """_drain_concurrent_tasks should return True immediately when no tasks."""
    runner, _ = _make_runner()
    finished = await runner._drain_concurrent_tasks(timeout=1.0)
    assert finished is True


# ------------------------------------------------------------------
# Test: Cleanup callback
# ------------------------------------------------------------------

@pytest.mark.asyncio
async def test_on_concurrent_done_cleanup():
    """_on_concurrent_done should remove finished tasks from tracking dict."""
    runner, _ = _make_runner()
    session_key = "test-session"

    async def quick_task():
        return "done"

    task = asyncio.create_task(quick_task())
    runner._concurrent_tasks[session_key] = [task]
    task.add_done_callback(
        lambda t: runner._on_concurrent_done(t, session_key)
    )

    await task
    await asyncio.sleep(0.05)

    assert session_key not in runner._concurrent_tasks


@pytest.mark.asyncio
async def test_on_concurrent_done_exception_logged():
    """_on_concurrent_done should log exceptions from failed tasks."""
    runner, _ = _make_runner()
    session_key = "test-session"

    async def failing_task():
        raise ValueError("test error")

    task = asyncio.create_task(failing_task())
    runner._concurrent_tasks[session_key] = [task]
    task.add_done_callback(
        lambda t: runner._on_concurrent_done(t, session_key)
    )

    await asyncio.sleep(0.1)
    assert session_key not in runner._concurrent_tasks


# ------------------------------------------------------------------
# Test: Status reporting
# ------------------------------------------------------------------

@pytest.mark.asyncio
async def test_get_concurrent_task_info():
    """get_concurrent_task_info should report active tasks with timestamps."""
    runner, _ = _make_runner()

    async def long_task():
        await asyncio.sleep(100)

    tasks_a = [asyncio.create_task(long_task()) for _ in range(2)]
    tasks_a[0].set_name("concurrent-1")
    tasks_a[1].set_name("concurrent-2")
    tasks_b = [asyncio.create_task(long_task()) for _ in range(1)]
    tasks_b[0].set_name("concurrent-3")
    runner._concurrent_tasks["session-a"] = tasks_a
    runner._concurrent_tasks["session-b"] = tasks_b
    runner._concurrent_tasks_ts["session-a"] = {
        "concurrent-1": time.time(),
        "concurrent-2": time.time(),
    }
    runner._concurrent_tasks_ts["session-b"] = {"concurrent-3": time.time()}

    info = runner.get_concurrent_task_info()
    assert info["session-a"]["count"] == 2
    assert len(info["session-a"]["tasks"]) == 2
    assert all("task_id" in t and "elapsed_seconds" in t for t in info["session-a"]["tasks"])
    assert info["session-b"]["count"] == 1

    runner.cancel_all_concurrent_tasks()
    await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_get_concurrent_task_info_empty():
    """get_concurrent_task_info should return empty dict when no tasks."""
    runner, _ = _make_runner()
    assert runner.get_concurrent_task_info() == {}


# ------------------------------------------------------------------
# Test: Config loading (config.yaml only, no HERMES_* env var override)
# ------------------------------------------------------------------

def test_load_max_concurrent_tasks_from_config():
    """Should load display.max_concurrent_tasks from config.yaml."""
    with patch("gateway.run._load_gateway_config", return_value={"display": {"max_concurrent_tasks": 5}}):
        assert GatewayRunner._load_max_concurrent_tasks() == 5


def test_load_max_concurrent_tasks_ignores_env_var():
    """HERMES_MAX_CONCURRENT_TASKS env var must not override config.yaml/default."""
    with patch.dict(os.environ, {"HERMES_MAX_CONCURRENT_TASKS": "9"}):
        with patch("gateway.run._load_gateway_config", return_value={}):
            assert GatewayRunner._load_max_concurrent_tasks() == 3
        with patch("gateway.run._load_gateway_config", return_value={"display": {"max_concurrent_tasks": 5}}):
            assert GatewayRunner._load_max_concurrent_tasks() == 5


def test_load_max_concurrent_tasks_default():
    """Should default to 3 when display.max_concurrent_tasks is not configured."""
    with patch("gateway.run._load_gateway_config", return_value={}):
        assert GatewayRunner._load_max_concurrent_tasks() == 3


@pytest.mark.parametrize("bad_value", ["not-a-number", 0, -2, None, ""])
def test_load_max_concurrent_tasks_invalid_config(bad_value):
    """Should fall back to default 3 on invalid/non-positive config values."""
    with patch("gateway.run._load_gateway_config", return_value={"display": {"max_concurrent_tasks": bad_value}}):
        assert GatewayRunner._load_max_concurrent_tasks() == 3


def test_load_busy_input_mode_accepts_concurrent():
    """_load_busy_input_mode should accept 'concurrent' from config."""
    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("HERMES_GATEWAY_BUSY_INPUT_MODE", None)
        with patch("gateway.run._load_gateway_config", return_value={"display": {"busy_input_mode": "concurrent"}}):
            assert GatewayRunner._load_busy_input_mode() == "concurrent"


def test_executor_sized_from_config_max_concurrent_tasks():
    """_concurrent_executor must be sized with self._max_concurrent_tasks from config.yaml."""
    runner = object.__new__(GatewayRunner)
    cfg = {"display": {"busy_input_mode": "concurrent", "max_concurrent_tasks": 5}}
    with (
        patch.dict(os.environ, {"HERMES_MAX_CONCURRENT_TASKS": "2"}),
        patch("gateway.run._load_gateway_config", return_value=cfg),
        patch.object(runner, "_load_prefill_messages", return_value=[]),
        patch.object(runner, "_load_reasoning_config", return_value=None),
        patch.object(runner, "_load_service_tier", return_value=None),
        patch.object(runner, "_load_show_reasoning", return_value=False),
        patch.object(runner, "_load_restart_drain_timeout", return_value=30.0),
        patch.object(runner, "_load_launchd_exit_timeout", return_value=None),
        patch.object(runner, "_load_restart_after_turn_timeout", return_value=30.0),
        patch.object(runner, "_load_cron_drain_timeout", return_value=30.0),
        patch.object(runner, "_load_signal_interrupt_grace_timeout", return_value=5.0),
        patch.object(runner, "_load_provider_routing", return_value={}),
        patch.object(runner, "_load_fallback_model", return_value=None),
    ):
        runner._init_runtime_settings()
        runner._init_lifecycle_state()

    try:
        assert runner._max_concurrent_tasks == 5
        assert runner._concurrent_executor is not None
        assert runner._concurrent_executor._max_workers == 5
    finally:
        runner._shutdown_concurrent_executor(drain_timeout=1.0)


# ------------------------------------------------------------------
# Test: Ack message includes task count & debounce cooldown
# ------------------------------------------------------------------

@pytest.mark.asyncio
async def test_ack_message_includes_count():
    """The acknowledgment message should include concurrent task count."""
    runner, adapter = _make_runner(max_concurrent=5)
    event = _make_event()
    session_key = build_session_key(event.source)
    runner._running_agents[session_key] = MagicMock()

    async def mock_concurrent(ev, sk, tid):
        await asyncio.sleep(10)

    with patch.object(runner, "_run_concurrent_agent", mock_concurrent):
        await runner._handle_active_session_busy_message(event, session_key)

    ack_msgs = [m for m in adapter.sent_messages if "并发" in m["content"]]
    assert len(ack_msgs) == 1
    assert "1/5" in ack_msgs[0]["content"]

    runner.cancel_all_concurrent_tasks()
    await asyncio.sleep(0.05)


@pytest.mark.asyncio
async def test_ack_debounce():
    """Second message within cooldown should not send another ack."""
    runner, adapter = _make_runner()
    event = _make_event()
    session_key = build_session_key(event.source)
    runner._running_agents[session_key] = MagicMock()

    async def mock_concurrent(ev, sk, tid):
        await asyncio.sleep(10)

    with patch.object(runner, "_run_concurrent_agent", mock_concurrent):
        await runner._handle_active_session_busy_message(event, session_key)
        await runner._handle_active_session_busy_message(_make_event("second"), session_key)

    ack_msgs = [m for m in adapter.sent_messages if "并发" in m["content"]]
    assert len(ack_msgs) == 1

    runner.cancel_all_concurrent_tasks()
    await asyncio.sleep(0.05)
