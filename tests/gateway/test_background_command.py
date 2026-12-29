"""Tests for /bg gateway slash command.

Tests the _handle_background_command handler (run a prompt in a separate
background session) across gateway messenger platforms.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource

def _make_event(text="/bg", platform=Platform.TELEGRAM,
                user_id="12345", chat_id="67890"):
    """Build a MessageEvent for testing."""
    source = SessionSource(
        platform=platform,
        user_id=user_id,
        chat_id=chat_id,
        user_name="testuser",
    )
    return MessageEvent(text=text, source=source)

def _make_runner():
    """Create a bare GatewayRunner with minimal mocks."""
    from gateway.run import GatewayRunner
    runner = object.__new__(GatewayRunner)
    runner.adapters = {}
    runner._voice_mode = {}
    runner._session_db = None
    runner._reasoning_config = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._running_agents = {}
    runner._background_tasks = set()

    mock_store = MagicMock()
    # A real SessionStore returns None when no persisted /model override exists.
    # MagicMock's default truthy return would otherwise rehydrate a fake model
    # and make the session-scoped reasoning resolver receive a MagicMock.
    mock_store.get_model_override.return_value = None
    runner.session_store = mock_store

    from gateway.hooks import HookRegistry
    runner.hooks = HookRegistry()

    return runner

# ---------------------------------------------------------------------------
# _handle_background_command
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# _run_background_task
# ---------------------------------------------------------------------------

class TestRunBackgroundTask:
    """Tests for GatewayRunner._run_background_task (the actual execution)."""

    @pytest.mark.asyncio
    async def test_delegated_result_is_delivered_before_background_task_ends(self, monkeypatch):
        """A /bg session has no consumer for a detached completion (#140569)."""
        import agent.subagents.spawn as dt
        from gateway.session_context import async_delivery_supported, clear_session_vars, set_session_vars

        runner = _make_runner()
        adapter = AsyncMock()
        adapter.toolsets_for_source = MagicMock(return_value=None)
        adapter.extract_media = lambda text: ([], text)
        adapter.extract_images = lambda text: ([], text)
        runner.adapters[Platform.TELEGRAM] = adapter
        parent = SimpleNamespace(_delegate_depth=0, _subagent_id=None)
        monkeypatch.setattr(dt, "_build_child_agent", lambda **kw: SimpleNamespace(_subagent_id="child"))
        monkeypatch.setattr("agent.subagents.routes._resolve_delegation_credentials", lambda *a, **kw: {
            "model": "test", "provider": None, "base_url": None, "api_key": None,
            "api_mode": None, "command": None, "args": None,
        })
        monkeypatch.setattr(dt, "_run_single_child", lambda **kw: {
            "task_index": 0, "status": "completed", "summary": "child work product",
            "api_calls": 1, "duration_seconds": 0, "model": "test", "exit_reason": "completed",
        })
        detached = MagicMock(return_value={"delegation_id": "detached"})
        monkeypatch.setattr("agent.subagents.background.dispatch_async_delegation_batch", detached)
        agent = MagicMock()
        agent.run_conversation.side_effect = lambda **kw: {
            "final_response": dt.delegate_task(goal="inspect workspace", background=True, parent_agent=parent),
            "messages": [],
        }
        tokens = set_session_vars(platform="telegram", chat_id="67890", async_delivery=True)
        try:
            with patch("gateway.run._resolve_runtime_agent_kwargs", return_value={"api_key": "test-key"}), \
                 patch("gateway.run._load_gateway_config", return_value={}), \
                 patch("run_agent.AIAgent", return_value=agent):
                await runner._run_background_task("inspect workspace", _make_event().source, "bg_test")
            assert async_delivery_supported() is True
        finally:
            clear_session_vars(tokens)

        detached.assert_not_called()
        assert "child work product" in json.dumps(adapter.send.call_args.kwargs)
        agent.close.assert_called_once()

    @pytest.mark.asyncio
    async def test_successful_task_sends_result(self):
        """When the agent completes successfully, the result is sent. No fixtures:
        test_grid_sweep_gateway_diagnostics calls this method directly."""
        runner = _make_runner()
        mock_adapter = AsyncMock()
        mock_adapter.send = AsyncMock()
        mock_adapter.extract_media = MagicMock(return_value=([], "Hello from background!"))
        mock_adapter.extract_images = MagicMock(return_value=([], "Hello from background!"))
        runner.adapters[Platform.TELEGRAM] = mock_adapter

        source = SessionSource(
            platform=Platform.TELEGRAM,
            user_id="12345",
            chat_id="67890",
            user_name="testuser",
        )

        mock_result = {"final_response": "Hello from background!", "messages": []}

        import os
        from concurrent.futures import ThreadPoolExecutor
        from agent.agent_init import _init_prompt_cache_config
        from gateway import session_context as sc
        import hermes_cli.config

        cache_ttls = []

        def build_agent(**kwargs):
            from types import SimpleNamespace
            cache_agent = SimpleNamespace(_anthropic_prompt_cache_policy=lambda: (True, True), **kwargs)
            sc.set_current_session_id(kwargs["session_id"])
            _init_prompt_cache_config(cache_agent)
            cache_ttls.append(cache_agent._cache_ttl)
            return mock_agent_instance

        checkpoint_config = {
            "checkpoints": {
                "enabled": True,
                "max_snapshots": 8,
                "max_total_size_mb": 222,
                "max_file_size_mb": 3,
            }
        }
        with pytest.MonkeyPatch.context() as mp, \
             patch("gateway.run._resolve_runtime_agent_kwargs", return_value={"api_key": "test-key"}), \
             patch("gateway.run._load_gateway_config", return_value=checkpoint_config), \
             patch("run_agent.AIAgent") as MockAgent:
            mp.setattr(hermes_cli.config, "load_config_readonly", dict)
            mp.delenv("HERMES_SESSION_SOURCE", raising=False)
            mp.delenv("HERMES_SINGLE_QUERY_SESSION", raising=False)
            mock_agent_instance = MagicMock()
            mock_agent_instance.shutdown_memory_provider = MagicMock()
            mock_agent_instance.close = MagicMock()
            mock_agent_instance.run_conversation.return_value = mock_result
            MockAgent.side_effect = build_agent

            mp.setattr(sc, "_session_context_engaged", False)
            mp.setenv("HERMES_SESSION_ID", "")
            await runner._run_background_task("say hello", source, "bg_test")

            assert os.environ["HERMES_SESSION_ID"] == "bg_test"

            def unbound_reader():
                read = sc.bound_session_env if sc.session_context_engaged() else sc.get_session_env
                return read("HERMES_SESSION_ID")

            with ThreadPoolExecutor(max_workers=1) as pool:
                assert pool.submit(unbound_reader).result() == ""

        assert cache_ttls == ["5m"]
        # Should have sent the result
        mock_adapter.send.assert_called_once()
        call_args = mock_adapter.send.call_args
        content = call_args[1].get("content", call_args[0][1] if len(call_args[0]) > 1 else "")
        assert "Hello from background!" in content
        agent_kwargs = MockAgent.call_args.kwargs
        assert agent_kwargs["checkpoints_enabled"] is True
        assert agent_kwargs["checkpoint_max_snapshots"] == 8
        assert agent_kwargs["checkpoint_max_total_size_mb"] == 222
        assert agent_kwargs["checkpoint_max_file_size_mb"] == 3
        mock_agent_instance.shutdown_memory_provider.assert_called_once()
        mock_agent_instance.close.assert_called_once()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("surface, switch", [(True, True), (True, False), (False, False)])
    async def test_task_takes_its_chats_daybreak_verdicts(self, surface, switch):
        """A /bg agent is built outside the turn wiring; it carries its own chat's owner verdict and switch."""
        runner = _make_runner()
        adapter = AsyncMock()
        adapter.extract_media = lambda text: ([], text)
        adapter.extract_images = lambda text: ([], text)
        runner.adapters[Platform.TELEGRAM] = adapter
        runner._daybreak_surface = lambda source: surface
        runner._load_daybreak = lambda source: switch
        agent = MagicMock()
        agent.run_conversation.return_value = {"final_response": "done", "messages": []}
        with patch("gateway.run._resolve_runtime_agent_kwargs", return_value={"api_key": "test-key"}), \
             patch("gateway.run._load_gateway_config", return_value={}), \
             patch("run_agent.AIAgent", return_value=agent):
            await runner._run_background_task("say hello", _make_event().source, "bg_test")
        assert (agent.daybreak_surface, agent.daybreak) == (surface, switch)

# ---------------------------------------------------------------------------
# /bg in help and known_commands
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# CLI /bg command definition
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# _handle_btw_command
# ---------------------------------------------------------------------------

class TestHandleBtwCommand:
    """Tests for GatewayRunner._handle_btw_command (context-aware side question)."""

    @pytest.mark.asyncio
    async def test_dispatches_side_question_and_sends_answer(self):
        runner = _make_runner()
        store = AsyncMock()
        store.get_or_create_session.return_value = MagicMock(session_id="s1")
        store.load_transcript.return_value = [
            {"role": "user", "content": "fix foo.py"},
            {"role": "assistant", "content": "done"},
        ]
        store._store = runner.session_store
        runner._async_session_store = store
        runner._resolve_session_agent_runtime = MagicMock(
            return_value=("test-model", {"api_key": "k", "provider": "p",
                                         "base_url": "u", "api_mode": "chat_completions"})
        )
        runner._reply_anchor_for_event = MagicMock(return_value=None)
        runner._thread_metadata_for_source = MagicMock(return_value=None)
        mock_adapter = AsyncMock()
        runner._delivery_adapter_for = MagicMock(return_value=mock_adapter)

        event = _make_event(text="/btw which file was that?")

        with patch("agent.side_question.answer_side_question",
                   return_value="it was foo.py") as mock_answer:
            result = await runner._handle_btw_command(event)
            # Ack returned immediately, worker task registered.
            assert "which file was that?" in result
            # Drain the fire-and-forget task.
            for task in list(runner._background_tasks):
                await task

        # Snapshot + question reached the engine; live history untouched.
        args, kwargs = mock_answer.call_args
        assert args[0] == "which file was that?"
        assert args[1][0]["content"] == "fix foo.py"
        assert kwargs["main_runtime"]["model"] == "test-model"

        # The answer was delivered to the chat.
        mock_adapter.send.assert_called_once()
        sent_text = mock_adapter.send.call_args[0][1]
        assert "it was foo.py" in sent_text


# ---------------------------------------------------------------------------
# _run_background_task inactivity watchdog + cancellation (PR #8298)
# ---------------------------------------------------------------------------


def _sent_contents(mock_adapter):
    """Collect the text content of every adapter.send() call (positional or kw)."""
    out = []
    for call in mock_adapter.send.call_args_list:
        content = call.kwargs.get("content")
        if content is None and len(call.args) > 1:
            content = call.args[1]
        out.append(content or "")
    return out


def _prime_worker_runner(runner, monkeypatch):
    """Wire the resolve helpers so _run_background_task reaches run_sync (which
    builds the real agent via the patched AIAgent and populates agent_holder)."""
    from gateway import run as gateway_run

    runner._resolve_session_agent_runtime = MagicMock(
        return_value=("test-model", {"api_key": "test-key"})
    )
    runner._resolve_session_reasoning_config = MagicMock(return_value=None)
    runner._load_service_tier = MagicMock(return_value=None)
    runner._resolve_turn_agent_config = MagicMock(
        return_value={
            "model": "test-model",
            "runtime": {"api_key": "test-key"},
            "request_overrides": None,
        }
    )
    runner._refresh_fallback_model = MagicMock(return_value=None)
    runner._cleanup_agent_resources = MagicMock()
    monkeypatch.setattr(gateway_run, "_load_gateway_config", dict)


class TestBackgroundWatchdog:
    """The /background inactivity watchdog + cancellation handling."""

    @pytest.mark.asyncio
    async def test_inactivity_warning_fires_once(self, monkeypatch):
        """A single idle-warning message is sent while the agent stays idle,
        even though the poller ticks several times before the run completes."""
        import time as _time

        monkeypatch.setenv("HERMES_AGENT_TIMEOUT", "9999")   # never time out
        monkeypatch.setenv("HERMES_AGENT_TIMEOUT_WARNING", "0.01")
        monkeypatch.setenv("HERMES_BG_POLL_INTERVAL", "0.02")

        runner = _make_runner()
        _prime_worker_runner(runner, monkeypatch)

        mock_adapter = AsyncMock()
        mock_adapter.send = AsyncMock()
        mock_adapter.extract_media = MagicMock(return_value=([], "done late"))
        mock_adapter.extract_images = MagicMock(return_value=([], "done late"))
        runner.adapters[Platform.TELEGRAM] = mock_adapter

        source = SessionSource(
            platform=Platform.TELEGRAM, user_id="12345", chat_id="67890",
            user_name="testuser",
        )

        mock_agent = MagicMock()
        mock_agent.get_activity_summary.return_value = {
            "seconds_since_activity": 999.0, "current_tool": "shell",
        }
        mock_agent.run_conversation.side_effect = lambda **kw: (
            _time.sleep(0.12) or {"final_response": "done late", "messages": []}
        )
        mock_agent.shutdown_memory_provider = MagicMock()
        mock_agent.close = MagicMock()

        with patch("run_agent.AIAgent", return_value=mock_agent):
            await runner._run_background_task("do slow thing", source, "bg_test")

        contents = _sent_contents(mock_adapter)
        warnings = [c for c in contents if "no activity for" in c and "time out soon" in c]
        completions = [c for c in contents if "Background task complete" in c]
        assert len(warnings) == 1, f"expected exactly one idle warning, got {contents}"
        assert len(completions) == 1, f"expected the result to still be delivered, got {contents}"

    @pytest.mark.asyncio
    async def test_inactivity_timeout_interrupts_and_notifies(self, monkeypatch):
        """When idle exceeds the timeout, the agent is interrupted and a
        timeout diagnostic is delivered (instead of hanging forever)."""
        import threading

        monkeypatch.setenv("HERMES_AGENT_TIMEOUT", "0.05")
        monkeypatch.setenv("HERMES_AGENT_TIMEOUT_WARNING", "0.01")
        monkeypatch.setenv("HERMES_BG_POLL_INTERVAL", "0.02")

        runner = _make_runner()
        _prime_worker_runner(runner, monkeypatch)

        mock_adapter = AsyncMock()
        mock_adapter.send = AsyncMock()
        runner.adapters[Platform.TELEGRAM] = mock_adapter

        source = SessionSource(
            platform=Platform.TELEGRAM, user_id="12345", chat_id="67890",
            user_name="testuser",
        )

        released = threading.Event()
        mock_agent = MagicMock()
        mock_agent.get_activity_summary.return_value = {
            "seconds_since_activity": 999.0, "current_tool": "shell",
        }
        # Block until interrupt() releases us (or a safety timeout), mimicking a
        # wedged worker thread that only unwinds once interrupted.
        mock_agent.run_conversation.side_effect = lambda **kw: (
            released.wait(timeout=5.0) and None
            or {"final_response": "late", "messages": []}
        )
        mock_agent.interrupt.side_effect = lambda *a, **k: released.set()
        mock_agent.shutdown_memory_provider = MagicMock()
        mock_agent.close = MagicMock()

        with patch("run_agent.AIAgent", return_value=mock_agent):
            await runner._run_background_task("wedge please", source, "bg_test")

        mock_agent.interrupt.assert_called()
        contents = _sent_contents(mock_adapter)
        assert any("timed out" in c for c in contents), contents
        assert any("`shell`" in c for c in contents), contents
        # Let the released worker thread unwind so its future is consumed cleanly.
        await asyncio.sleep(0.05)

    @pytest.mark.asyncio
    async def test_cancellation_interrupts_and_notifies(self, monkeypatch):
        """Cancelling the background task (gateway shutdown) interrupts the
        in-flight agent and notifies the user rather than dying silently."""
        import threading

        monkeypatch.setenv("HERMES_AGENT_TIMEOUT", "9999")   # not a timeout test
        monkeypatch.setenv("HERMES_BG_POLL_INTERVAL", "0.02")

        runner = _make_runner()
        _prime_worker_runner(runner, monkeypatch)

        mock_adapter = AsyncMock()
        mock_adapter.send = AsyncMock()
        runner.adapters[Platform.TELEGRAM] = mock_adapter

        source = SessionSource(
            platform=Platform.TELEGRAM, user_id="12345", chat_id="67890",
            user_name="testuser",
        )

        started = threading.Event()
        released = threading.Event()
        mock_agent = MagicMock()
        mock_agent.get_activity_summary.return_value = {"seconds_since_activity": 0.0}
        mock_agent.run_conversation.side_effect = lambda **kw: (
            started.set() or released.wait(timeout=5.0)
            or {"final_response": "late", "messages": []}
        )
        mock_agent.interrupt.side_effect = lambda *a, **k: released.set()
        mock_agent.shutdown_memory_provider = MagicMock()
        mock_agent.close = MagicMock()

        with patch("run_agent.AIAgent", return_value=mock_agent):
            task = asyncio.ensure_future(
                runner._run_background_task("long job", source, "bg_test")
            )
            # Wait until the worker is actually running (agent_holder populated).
            for _ in range(200):
                if started.is_set():
                    break
                await asyncio.sleep(0.01)
            assert started.is_set(), "worker never started"
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert task.cancelled()

        mock_agent.interrupt.assert_called()
        contents = _sent_contents(mock_adapter)
        assert any("was cancelled" in c for c in contents), contents
