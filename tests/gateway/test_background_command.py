"""Tests for /bg gateway slash command.

Tests the _handle_background_command handler (run a prompt in a separate
background session) across gateway messenger platforms.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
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

    @pytest.mark.asyncio
    async def test_matrix_task_routes_approval_to_its_room(self, monkeypatch):
        """A dangerous command in /bg reaches its chat as a card for that exact request, waits in the chat
        session's queue under the task's own notify lease, and typed /approve there answers it."""
        from gateway import run as gateway_run
        from approval import gate as approval

        runner = _make_runner()
        runner._resolve_session_agent_runtime = MagicMock(return_value=("test-model", {"api_key": "test-key"}))
        runner._resolve_session_reasoning_config = MagicMock(return_value=None)
        runner._load_service_tier = MagicMock(return_value=None)
        runner._resolve_turn_agent_config = MagicMock(return_value={
            "model": "test-model", "runtime": {"api_key": "test-key"}, "request_overrides": None})
        monkeypatch.setattr(gateway_run, "_load_gateway_config", dict)
        source = SessionSource(platform=Platform.MATRIX, user_id="@user:example.org", chat_id="!room:example.org",
                               user_name="user-example", chat_type="group", thread_id="$thread")
        chat_session = runner._session_key_for_source(source)
        cards, typed = [], []

        class MatrixAdapter(BasePlatformAdapter):
            async def _send_exec_approval_prompt(self, prompt):
                cards.append(prompt)
                typed.append(approval.resolve_gateway_approval(chat_session, "once"))
                return SendResult(success=True, message_id="$card")

            async def connect(self):
                return True

            async def disconnect(self):
                return None

            async def send(self, *_args, **_kwargs):
                return SendResult(success=True)

            async def get_chat_info(self, _chat_id):
                return {}

        runner.adapters[Platform.MATRIX] = MatrixAdapter(PlatformConfig(enabled=True), Platform.MATRIX)
        monkeypatch.setattr(approval, "is_approved", lambda *_args: False)
        monkeypatch.setattr(approval, "_is_gateway_approval_context", lambda: True)
        observed = {}

        def run_conversation(**_kwargs):
            observed["session_key"] = approval.get_current_session_key(default="")
            observed["decision"] = approval.check_dangerous_command(
                "rm -rf -- /tmp/probe", env_type="local", has_host_access=True)
            return {"final_response": "approved", "messages": []}

        agent = MagicMock()
        agent.run_conversation.side_effect = run_conversation
        try:
            with patch("run_agent.AIAgent", return_value=agent):
                await runner._run_background_task("delete the probe", source, "bg_approval", event_message_id="$req")
        finally:
            approval.clear_session(chat_session)

        from approval import notify_lease as approval_notify_lease
        assert observed["session_key"] == chat_session
        assert observed["decision"]["approved"] is True
        assert typed == [1]
        assert len(cards) == 1
        assert (cards[0].chat_id, cards[0].session_key) == (source.chat_id, chat_session)
        assert cards[0].request_id
        # Identity rides in the request (core authority), never in platform metadata.
        assert "request_id" not in (cards[0].metadata or {})
        assert "requester_user_id" not in (cards[0].metadata or {})
        assert cards[0].metadata["thread_id"] == source.thread_id
        with approval._lock:
            assert chat_session not in approval._gateway_notify_cbs
            assert not [lease for lease in approval_notify_lease._leases if lease.session_key == chat_session]

    @pytest.mark.asyncio
    async def test_secondary_profile_approval_stays_on_its_own_bot(self, monkeypatch, tmp_path):
        """Multiplexed gateway: a secondary profile's /bg approval card never leaves through the default bot."""
        from gateway import run as gateway_run
        from approval import gate as approval

        runner = _make_runner()
        runner.config = GatewayConfig(multiplex_profiles=True)
        runner._resolve_profile_home_for_source = MagicMock(return_value=tmp_path)
        runner._resolve_session_agent_runtime = MagicMock(return_value=("test-model", {"api_key": "test-key"}))
        runner._resolve_session_reasoning_config = MagicMock(return_value=None)
        runner._load_service_tier = MagicMock(return_value=None)
        runner._resolve_turn_agent_config = MagicMock(return_value={
            "model": "test-model", "runtime": {"api_key": "test-key"}, "request_overrides": None})
        monkeypatch.setattr(gateway_run, "_load_gateway_config", dict)
        source = SessionSource(platform=Platform.MATRIX, user_id="@user:example.org", chat_id="!room:example.org",
                               chat_type="group", profile="work")
        chat_session = runner._session_key_for_source(source)
        sent_by = []

        class Bot(BasePlatformAdapter):
            def __init__(self, name):
                super().__init__(PlatformConfig(enabled=True), Platform.MATRIX)
                self.bot_name = name

            async def _send_exec_approval_prompt(self, prompt):
                sent_by.append(self.bot_name)
                approval.resolve_gateway_approval(chat_session, "once")
                return SendResult(success=True, message_id="$card")

            async def connect(self):
                return True

            async def disconnect(self):
                return None

            async def send(self, *_args, **_kwargs):
                return SendResult(success=True)

            async def get_chat_info(self, _chat_id):
                return {}

        runner.adapters[Platform.MATRIX] = Bot("default")
        runner._profile_adapters = {"work": {Platform.MATRIX: Bot("work")}}
        monkeypatch.setattr(approval, "is_approved", lambda *_args: False)
        monkeypatch.setattr(approval, "_is_gateway_approval_context", lambda: True)
        agent = MagicMock()

        def run_conversation(**_kwargs):
            approval.check_dangerous_command("rm -rf -- /tmp/probe", env_type="local", has_host_access=True)
            return {"final_response": "done", "messages": []}

        agent.run_conversation.side_effect = run_conversation
        try:
            with patch("run_agent.AIAgent", return_value=agent):
                await runner._run_background_task("delete the probe", source, "bg_profile")
        finally:
            approval.clear_session(chat_session)

        assert sent_by == ["work"]

    @pytest.mark.asyncio
    async def test_timed_out_background_card_is_edited_to_the_timeout_notice(self, monkeypatch):
        """Nobody answers a /bg approval: the card is rewritten to say the command did not run."""
        from gateway.approval_bridge import background_approval_scope
        from tests.waiting import async_wait_until
        from approval import context as approval_context, gate as approval
        from approval.gateway_wait import _await_gateway_decision

        edits = []

        class CardAdapter(BasePlatformAdapter):
            async def _send_exec_approval_prompt(self, prompt):
                return SendResult(success=True, message_id="$card")

            async def edit_message(self, chat_id, message_id, content, **_kwargs):
                edits.append((chat_id, message_id, content))
                return SendResult(success=True, message_id=message_id)

            async def connect(self):
                return True

            async def disconnect(self):
                return None

            async def send(self, *_args, **_kwargs):
                return SendResult(success=True)

            async def get_chat_info(self, _chat_id):
                return {}

        monkeypatch.setattr(approval_context, "_get_approval_timeout", lambda: 0)
        source = SessionSource(platform=Platform.MATRIX, user_id="@user:example.org", chat_id="!room:example.org",
                               chat_type="group")
        adapter = CardAdapter(PlatformConfig(enabled=True), Platform.MATRIX)
        with background_approval_scope(adapter=adapter, source=source, chat_session_key="chat-timeout",
                                       metadata=None, loop=asyncio.get_running_loop()) as with_approvals:
            def wait():
                return _await_gateway_decision("chat-timeout", approval._gateway_notify_cb("chat-timeout"), {
                    "command": "rm -rf /tmp/probe", "description": "recursive delete", "pattern_key": "rm"})
            result = await asyncio.to_thread(with_approvals(wait))
        await async_wait_until(lambda: edits, what="timeout notice edit")

        assert result["resolved"] is False
        assert edits[0][:2] == ("!room:example.org", "$card")
        assert "rm -rf /tmp/probe" in edits[0][2]

    @pytest.mark.asyncio
    async def test_background_approval_uses_reconnected_adapter_via_resolver(self, monkeypatch):
        """If the platform adapter reconnects while /bg is running, the live resolver delivers the prompt."""
        from gateway.approval_bridge import background_approval_scope
        from approval import gate as approval
        from approval.gateway_wait import _await_gateway_decision

        stale_cards, live_cards = [], []

        class _StubAdapter(BasePlatformAdapter):
            def __init__(self, bucket):
                super().__init__(PlatformConfig(enabled=True), Platform.MATRIX)
                self._bucket = bucket

            async def _send_exec_approval_prompt(self, prompt):
                self._bucket.append(prompt)
                approval.resolve_gateway_approval("chat-reconnect", "once")
                return SendResult(success=True, message_id="$card-live")

            async def connect(self):
                return True

            async def disconnect(self):
                return None

            async def send(self, *_args, **_kwargs):
                return SendResult(success=True)

            async def get_chat_info(self, _chat_id):
                return {}

        stale = _StubAdapter(stale_cards)
        live = _StubAdapter(live_cards)
        current = {"adapter": stale}
        source = SessionSource(platform=Platform.MATRIX, user_id="@user:example.org", chat_id="!room:example.org",
                               chat_type="group")
        with background_approval_scope(
            adapter=stale, source=source, chat_session_key="chat-reconnect",
            metadata=None, loop=asyncio.get_running_loop(),
            adapter_resolver=lambda: current["adapter"],
        ) as with_approvals:
            current["adapter"] = live

            def wait():
                return _await_gateway_decision("chat-reconnect", approval._gateway_notify_cb("chat-reconnect"), {
                    "command": "rm -rf /tmp/probe", "description": "recursive delete", "pattern_key": "rm"})

            result = await asyncio.to_thread(with_approvals(wait))

        assert result["resolved"] is True
        assert result["choice"] == "once"
        assert stale_cards == []
        assert len(live_cards) == 1

    @pytest.mark.asyncio
    async def test_background_approval_honors_narrowed_approvers(self, monkeypatch):
        """A /bg approval prompt enforces narrowed approvals.approvers (refuses non-approvers, accepts approvers)."""
        from gateway import approval_actor
        from gateway.approval_bridge import background_approval_scope
        from approval import context as approval_context, gate as approval
        from approval.gateway_wait import _await_gateway_decision

        monkeypatch.setattr(
            approval_context, "_get_approval_config",
            lambda: {"approvers": ["@admin:example.org"], "approvers_only": True},
        )
        refusals = []

        class _StubAdapter(BasePlatformAdapter):
            async def _send_exec_approval_prompt(self, prompt):
                refusals.append(
                    approval_actor.approval_refusal(
                        "chat-approvers", "@stranger:example.org", request_id=prompt.request_id, choice="once",
                    )
                )
                assert approval_actor.approval_refusal(
                    "chat-approvers", "@admin:example.org", request_id=prompt.request_id, choice="once",
                ) is None
                approval.resolve_gateway_approval_card(
                    "chat-approvers", "once", prompt.request_id, actor_id="@admin:example.org",
                )
                return SendResult(success=True, message_id="$card-auth")

            async def connect(self):
                return True

            async def disconnect(self):
                return None

            async def send(self, *_args, **_kwargs):
                return SendResult(success=True)

            async def get_chat_info(self, _chat_id):
                return {}

        adapter = _StubAdapter(PlatformConfig(enabled=True), Platform.MATRIX)
        source = SessionSource(platform=Platform.MATRIX, user_id="@requester:example.org", chat_id="!room:example.org",
                               chat_type="group")
        with background_approval_scope(
            adapter=adapter, source=source, chat_session_key="chat-approvers",
            metadata=None, loop=asyncio.get_running_loop(),
            adapter_resolver=lambda: adapter,
        ) as with_approvals:
            def wait():
                return _await_gateway_decision("chat-approvers", approval._gateway_notify_cb("chat-approvers"), {
                    "command": "rm -rf /tmp/probe", "description": "recursive delete", "pattern_key": "rm"})

            result = await asyncio.to_thread(with_approvals(wait))

        assert result["resolved"] is True
        assert result["choice"] == "once"
        assert refusals and refusals[0] is not None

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
