"""Unit tests for the core delegated-loop runtime registry and call-site seam."""

from __future__ import annotations

import importlib
import json
import logging
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.delegated_runtime import (
    DelegatedRuntimeSpec,
    close_delegated_runtime_sessions,
    get_delegated_runtime,
    is_builtin_delegated_runtime,
    is_delegated_runtime,
    register_delegated_runtime,
    registered_delegated_api_modes,
    unregister_delegated_runtime,
)
from agent.interrupt_control import (
    InterruptControlMixin,
    clear_delegated_interrupt_hooks,
    register_delegated_interrupt_hooks,
)
from agent.error_classifier import FailoverReason


@pytest.fixture()
def cleanup_modes():
    """Track test-registered api_modes and always unregister them on teardown."""
    registered: list[tuple[str, DelegatedRuntimeSpec]] = []

    def _register(spec: DelegatedRuntimeSpec, *, replace: bool = False) -> DelegatedRuntimeSpec:
        register_delegated_runtime(spec, replace=replace)
        registered.append((spec.api_mode, spec))
        return spec

    yield _register

    for mode, spec in reversed(registered):
        unregister_delegated_runtime(mode, expected=spec)


def _dummy_turn(agent, **kwargs):
    return {
        "final_response": "ok",
        "messages": kwargs.get("messages", []),
        "completed": True,
        "interrupted": False,
        "api_calls": 1,
        "error": None,
        "exit_reason": None,
    }


def _bare_interrupt_agent(**extra):
    class _Agent(InterruptControlMixin):
        pass

    agent = _Agent()
    agent._interrupt_requested = False
    agent._interrupt_message = None
    agent._tool_interrupt_reason = None
    agent._hard_interrupt_requested = threading.Event()
    agent._pending_redirect = None
    agent._pending_redirect_lock = threading.Lock()
    agent._pending_steer = None
    agent._pending_steer_lock = threading.Lock()
    agent._execution_thread_id = None
    agent._interrupt_thread_signal_pending = False
    agent._active_children_lock = threading.Lock()
    agent._active_children = set()
    agent._turn_user_intervened = False
    agent._executing_tools = False
    agent._model_request_active = threading.Event()
    agent.quiet_mode = True
    agent.api_mode = "chat_completions"
    for k, v in extra.items():
        setattr(agent, k, v)
    return agent


# ---------------------------------------------------------------------------
# 1. Registry & DelegatedRuntimeSpec contract
# ---------------------------------------------------------------------------


class TestRegistry:
    def test_builtin_codex_app_server_spec_registered(self):
        spec = get_delegated_runtime("codex_app_server")
        assert spec is not None
        assert spec.api_mode == "codex_app_server"
        assert callable(spec.run_turn)
        assert callable(spec.activate_fallback)
        assert callable(spec.close_session)
        assert spec.owns_authoritative_thread is True
        assert spec.supports_hermes_compaction is False
        assert spec.refuses_checkpoint_required is True
        assert spec.background_review_fallback_mode == "codex_responses"
        assert is_delegated_runtime("codex_app_server") is True
        assert is_builtin_delegated_runtime("codex_app_server") is True
        assert "codex_app_server" in registered_delegated_api_modes()

    def test_spec_is_frozen_and_normalizes_fields(self):
        spec = DelegatedRuntimeSpec(
            api_mode="  Custom_Mode  ",
            run_turn=_dummy_turn,
            background_review_fallback_mode="  Chat_Completions ",
        )
        assert spec.api_mode == "custom_mode"
        assert spec.background_review_fallback_mode == "chat_completions"
        assert spec.owns_authoritative_thread is True
        assert spec.supports_hermes_compaction is False
        assert spec.refuses_checkpoint_required is True
        assert spec.activate_fallback is None
        assert spec.close_session is None
        with pytest.raises(AttributeError):
            spec.api_mode = "other"  # type: ignore[misc]

    def test_spec_validation_errors(self):
        with pytest.raises(ValueError, match="api_mode"):
            DelegatedRuntimeSpec(api_mode="   ", run_turn=_dummy_turn)
        with pytest.raises(TypeError, match="run_turn"):
            DelegatedRuntimeSpec(api_mode="m1", run_turn="not-callable")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="activate_fallback"):
            DelegatedRuntimeSpec(api_mode="m1", run_turn=_dummy_turn, activate_fallback=123)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="close_session"):
            DelegatedRuntimeSpec(api_mode="m1", run_turn=_dummy_turn, close_session="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="background_review_fallback_mode"):
            DelegatedRuntimeSpec(api_mode="m1", run_turn=_dummy_turn, background_review_fallback_mode="  ")
        with pytest.raises(TypeError, match="DelegatedRuntimeSpec"):
            register_delegated_runtime("not-a-spec")  # type: ignore[arg-type]

    def test_register_lookup_duplicate_and_identity_safe_unregister(self, cleanup_modes):
        spec1 = DelegatedRuntimeSpec(api_mode="sample_delegated", run_turn=_dummy_turn)
        cleanup_modes(spec1)
        assert get_delegated_runtime("sample_delegated") is spec1
        assert get_delegated_runtime(" SAMPLE_DELEGATED ") is spec1
        assert is_delegated_runtime("sample_delegated") is True
        assert "sample_delegated" in registered_delegated_api_modes()
        assert is_delegated_runtime(None) is False
        assert is_delegated_runtime("") is False
        assert get_delegated_runtime("unknown_mode") is None

        spec2 = DelegatedRuntimeSpec(api_mode="sample_delegated", run_turn=_dummy_turn)
        with pytest.raises(ValueError, match="already registered"):
            register_delegated_runtime(spec2)
        cleanup_modes(spec2, replace=True)
        assert get_delegated_runtime("sample_delegated") is spec2

        # Identity-safe unregister: stale spec1 must not remove spec2.
        assert unregister_delegated_runtime("sample_delegated", expected=spec1) is False
        assert get_delegated_runtime("sample_delegated") is spec2
        assert unregister_delegated_runtime("sample_delegated", expected=spec2) is True
        assert get_delegated_runtime("sample_delegated") is None
        assert unregister_delegated_runtime("sample_delegated") is False

    def test_builtin_cannot_be_replaced_or_unregistered(self):
        builtin = get_delegated_runtime("codex_app_server")
        assert builtin is not None
        spec = DelegatedRuntimeSpec(api_mode="codex_app_server", run_turn=_dummy_turn)
        with pytest.raises(ValueError, match="Built-in delegated runtime"):
            register_delegated_runtime(spec)
        with pytest.raises(ValueError, match="Built-in delegated runtime"):
            register_delegated_runtime(spec, replace=True)
        with pytest.raises(ValueError, match="Built-in delegated runtime"):
            unregister_delegated_runtime("codex_app_server")
        with pytest.raises(ValueError, match="Built-in delegated runtime"):
            unregister_delegated_runtime("CODEX_APP_SERVER", expected=builtin)
        assert get_delegated_runtime("codex_app_server") is builtin

    @pytest.mark.parametrize(
        "core_mode",
        ["chat_completions", "codex_responses", "anthropic_messages", "bedrock_converse"],
    )
    def test_cannot_register_core_non_delegated_api_modes(self, core_mode):
        spec = DelegatedRuntimeSpec(api_mode=core_mode, run_turn=_dummy_turn)
        with pytest.raises(ValueError, match="Core API mode"):
            register_delegated_runtime(spec)
        with pytest.raises(ValueError, match="Core API mode"):
            register_delegated_runtime(spec, replace=True)
        assert get_delegated_runtime(core_mode) is None

    def test_mutual_exclusion_with_registered_transports(self, cleanup_modes):
        from agent import transports as transports_mod
        from agent.transports import register_transport

        class _DummyTransport:
            pass

        # 1. Delegated runtime cannot claim an api_mode already registered as a transport.
        custom_transport_mode = "plugin_custom_wire_transport"
        register_transport(custom_transport_mode, _DummyTransport)
        try:
            with pytest.raises(ValueError, match="already registered as a transport"):
                register_delegated_runtime(
                    DelegatedRuntimeSpec(api_mode=custom_transport_mode, run_turn=_dummy_turn)
                )
            assert get_delegated_runtime(custom_transport_mode) is None
        finally:
            transports_mod._REGISTRY.pop(custom_transport_mode, None)

        # 2. Transport cannot claim an api_mode already registered as a delegated runtime.
        with pytest.raises(ValueError, match="already registered as a delegated runtime"):
            register_transport("codex_app_server", _DummyTransport)

        cleanup_modes(DelegatedRuntimeSpec(api_mode="custom_delegated_exclusive", run_turn=_dummy_turn))
        with pytest.raises(ValueError, match="already registered as a delegated runtime"):
            register_transport("custom_delegated_exclusive", _DummyTransport)
        assert "custom_delegated_exclusive" not in transports_mod._REGISTRY

    def test_thread_safety(self):
        errors: list[Exception] = []
        stop = threading.Event()

        def _worker(idx: int) -> None:
            mode = f"concurrent_delegated_{idx}"
            spec = DelegatedRuntimeSpec(
                api_mode=mode,
                run_turn=_dummy_turn,
                close_session=lambda agent: setattr(agent, f"_closed_{idx}", True),
            )
            try:
                for _ in range(25):
                    register_delegated_runtime(spec)
                    assert is_delegated_runtime(mode)
                    assert get_delegated_runtime(mode) is spec
                    assert mode in registered_delegated_api_modes()
                    assert unregister_delegated_runtime(mode, expected=spec) is True
            except Exception as exc:  # pragma: no cover
                errors.append(exc)
            finally:
                unregister_delegated_runtime(mode, expected=spec)

        def _closer() -> None:
            try:
                while not stop.is_set():
                    close_delegated_runtime_sessions(SimpleNamespace())
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        closer = threading.Thread(target=_closer)
        closer.start()
        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        stop.set()
        closer.join()
        assert errors == []

    def test_competing_concurrent_runtime_and_transport_registration(self):
        from agent import transports as transports_mod
        from agent.transports import register_transport

        class _DummyTransport:
            pass

        for i in range(40):
            mode = f"competing_mode_{i}"
            spec = DelegatedRuntimeSpec(api_mode=mode, run_turn=_dummy_turn)
            barrier = threading.Barrier(2)
            outcomes: list[tuple[str, bool]] = []
            outcomes_lock = threading.Lock()
            errors: list[Exception] = []

            def _reg_delegated(s=spec):
                try:
                    barrier.wait(timeout=5)
                    register_delegated_runtime(s)
                    with outcomes_lock:
                        outcomes.append(("delegated", True))
                except ValueError:
                    with outcomes_lock:
                        outcomes.append(("delegated", False))
                except Exception as exc:  # pragma: no cover
                    errors.append(exc)

            def _reg_transport(m=f"  {mode.upper()}  "):
                try:
                    barrier.wait(timeout=5)
                    register_transport(m, _DummyTransport)
                    with outcomes_lock:
                        outcomes.append(("transport", True))
                except ValueError:
                    with outcomes_lock:
                        outcomes.append(("transport", False))
                except Exception as exc:  # pragma: no cover
                    errors.append(exc)

            t1 = threading.Thread(target=_reg_delegated)
            t2 = threading.Thread(target=_reg_transport)
            t1.start()
            t2.start()
            t1.join(timeout=5)
            t2.join(timeout=5)

            try:
                assert errors == []
                winners = [kind for kind, ok in outcomes if ok]
                assert len(winners) == 1, f"expected single winner, got {outcomes}"
                in_delegated = is_delegated_runtime(mode)
                in_transport = mode in transports_mod.registered_api_modes()
                assert in_delegated != in_transport
            finally:
                unregister_delegated_runtime(mode, expected=spec)
                transports_mod._REGISTRY.pop(mode, None)


# ---------------------------------------------------------------------------
# 2. API-mode resolution & checkpoint refusal
# ---------------------------------------------------------------------------


class TestAgentInitIntegration:
    def test_resolve_api_mode_accepts_registered_delegated_runtime(self, cleanup_modes):
        from agent.agent_init import _resolve_api_mode
        from hermes_cli.runtime_provider import _parse_api_mode

        spec = DelegatedRuntimeSpec(api_mode="custom_delegated_v1", run_turn=_dummy_turn)
        cleanup_modes(spec)

        agent = SimpleNamespace(
            provider="custom_ext",
            model="ext-model",
            _base_url_hostname="example.invalid",
            _base_url_lower="https://example.invalid/v1",
            api_mode=None,
        )
        _resolve_api_mode(agent, "custom_delegated_v1", "custom_ext", "https://example.invalid/v1")
        assert agent.api_mode == "custom_delegated_v1"
        assert _parse_api_mode("custom_delegated_v1") == "custom_delegated_v1"

    def test_refuse_checkpoint_required_honors_spec_trait(self, cleanup_modes):
        from agent.compaction.persistence.store import (
            _refuse_checkpoint_required_on_codex_app_server,
            _refuse_checkpoint_required_on_delegated_runtime,
        )

        refusing = DelegatedRuntimeSpec(
            api_mode="delegated_refuses_ckpt",
            run_turn=_dummy_turn,
            refuses_checkpoint_required=True,
        )
        allowing = DelegatedRuntimeSpec(
            api_mode="delegated_allows_ckpt",
            run_turn=_dummy_turn,
            refuses_checkpoint_required=False,
        )
        cleanup_modes(refusing)
        cleanup_modes(allowing)

        with pytest.raises(RuntimeError, match="BLOCKED_MISSING_PREREQUISITE.*delegated_refuses_ckpt"):
            _refuse_checkpoint_required_on_delegated_runtime(True, "delegated_refuses_ckpt")

        # Allowed when trait is False or checkpoint_required is False.
        _refuse_checkpoint_required_on_delegated_runtime(True, "delegated_allows_ckpt")
        _refuse_checkpoint_required_on_delegated_runtime(False, "delegated_refuses_ckpt")
        _refuse_checkpoint_required_on_delegated_runtime(True, "chat_completions")

        # Compatibility alias still refuses codex_app_server.
        with pytest.raises(RuntimeError, match="BLOCKED_MISSING_PREREQUISITE.*codex_app_server"):
            _refuse_checkpoint_required_on_codex_app_server(True, "codex_app_server")


# ---------------------------------------------------------------------------
# 3. Conversation loop dispatch & fallback handoff
# ---------------------------------------------------------------------------


class _LoopAgent(SimpleNamespace):
    """Lease issue weak-references the agent. ``types.SimpleNamespace`` cannot."""


class TestConversationLoopDispatch:
    def _loop_state(self):
        return SimpleNamespace(
            user_message="hello",
            original_user_message="hello",
            messages=[{"role": "user", "content": "hello"}],
            effective_task_id="task-1",
            _should_review_memory=True,
            turn_id="turn-42",
            api_call_count=0,
            active_system_prompt="sys-initial",
            final_response=None,
            _turn_exit_reason=None,
        )

    def test_turn_without_loop_dispatches_plugin_delegated_runtime(self, cleanup_modes):
        from agent.conversation_loop import _turn_without_loop

        seen: dict = {}

        def _run_turn(agent, **kwargs):
            seen["agent"] = agent
            seen["kwargs"] = kwargs
            return {
                "final_response": "delegated reply",
                "messages": kwargs["messages"],
                "completed": True,
                "interrupted": False,
                "api_calls": 2,
                "error": None,
                "exit_reason": None,
            }

        cleanup_modes(DelegatedRuntimeSpec(api_mode="custom_loop_rt", run_turn=_run_turn))
        agent = _LoopAgent(api_mode="custom_loop_rt")
        state = self._loop_state()

        res = _turn_without_loop(agent, state, "")
        assert res is not None
        assert res["final_response"] == "delegated reply"
        assert seen["agent"] is agent
        assert seen["kwargs"]["user_message"] == "hello"
        assert seen["kwargs"]["effective_task_id"] == "task-1"
        assert seen["kwargs"]["should_review_memory"] is True
        assert seen["kwargs"]["turn_id"] == "turn-42"

    def test_turn_without_loop_returns_none_when_fallback_activates(self, cleanup_modes):
        from agent import conversation_loop as cl

        def _run_turn(agent, **kwargs):
            return {
                "final_response": "",
                "messages": kwargs["messages"],
                "completed": False,
                "interrupted": False,
                "api_calls": 1,
                "error": "429 Too Many Requests",
                "exit_reason": None,
            }

        fallback_calls = []

        def _fallback(agent, result):
            fallback_calls.append(result["error"])
            agent.api_mode = "chat_completions"
            return True

        cleanup_modes(
            DelegatedRuntimeSpec(
                api_mode="custom_fallback_rt",
                run_turn=_run_turn,
                activate_fallback=_fallback,
            )
        )
        agent = _LoopAgent(api_mode="custom_fallback_rt")
        state = self._loop_state()

        res = cl._turn_without_loop(agent, state, "")
        assert res is None
        assert fallback_calls == ["429 Too Many Requests"]
        assert state.api_call_count == 1
        # The generic restart re-binds the system prompt in prepare_iteration; the
        # delegated fallback path no longer rewrites it here.
        assert state.active_system_prompt == "sys-initial"

    def test_turn_without_loop_codex_app_server_parity(self):
        from agent.conversation_loop import _turn_without_loop

        captured = []

        def _codex_turn(**kwargs):
            captured.append(kwargs)
            return {
                "final_response": "codex reply",
                "messages": kwargs["messages"],
                "completed": True,
                "interrupted": False,
                "api_calls": 1,
                "error": None,
                "exit_reason": None,
            }

        agent = _LoopAgent(
            api_mode="codex_app_server",
            _run_codex_app_server_turn=_codex_turn,
            _has_pending_fallback=lambda: False,
        )
        state = self._loop_state()
        res = _turn_without_loop(agent, state, "")
        assert res is not None and res["final_response"] == "codex reply"
        assert len(captured) == 1

    def test_turn_without_loop_ignores_non_delegated_api_mode(self):
        from agent.conversation_loop import _turn_without_loop

        agent = SimpleNamespace(api_mode="chat_completions")
        assert _turn_without_loop(agent, self._loop_state(), "") is None

    def test_activate_delegated_runtime_fallback_and_alias(self, caplog):
        from agent.turn_recovery import (
            activate_codex_app_server_fallback,
            activate_delegated_runtime_fallback,
        )

        def _make_agent(api_mode: str):
            agent = MagicMock()
            agent.api_mode = api_mode
            agent.provider = "custom"
            agent.model = "m1"
            agent.log_prefix = ""
            agent._has_pending_fallback.return_value = True

            def _switch(*, reason=None):
                # Real fallback mutates agent.api_mode before returning True.
                agent.api_mode = "chat_completions"
                return True

            agent._try_activate_fallback.side_effect = _switch
            return agent

        agent = _make_agent("custom_delegated")
        with caplog.at_level(logging.WARNING, logger="agent.conversation_loop"):
            assert activate_delegated_runtime_fallback(agent, {"error": "429 Too Many Requests"}) is True
        agent._try_activate_fallback.assert_called_once_with(reason=FailoverReason.rate_limit)
        assert any(
            "Delegated runtime (custom_delegated) turn failed (rate_limit:" in rec.getMessage()
            for rec in caplog.records
        )

        # Alias preserves exact codex wording.
        caplog.clear()
        codex_agent = _make_agent("codex_app_server")
        with caplog.at_level(logging.WARNING, logger="agent.conversation_loop"):
            assert activate_codex_app_server_fallback(codex_agent, {"error": "429 Too Many Requests"}) is True
        assert any(
            rec.getMessage().startswith("Codex app-server turn failed (rate_limit:")
            for rec in caplog.records
        )

        # Interrupted turns never trigger fallback.
        assert activate_delegated_runtime_fallback(
            _make_agent("custom_delegated"), {"error": "429 Too Many Requests", "interrupted": True}
        ) is False


# ---------------------------------------------------------------------------
# 4. Compaction, background review, and session teardown traits
# ---------------------------------------------------------------------------


class TestTraitsAndLifecycle:
    def test_compress_context_honors_delegated_traits(self, cleanup_modes):
        from agent.compaction.conversation_compression import compress_context
        from agent.compaction.persistence.store import CompressionCheckpointUnavailable

        cleanup_modes(
            DelegatedRuntimeSpec(
                api_mode="delegated_no_compact",
                run_turn=_dummy_turn,
                owns_authoritative_thread=True,
                supports_hermes_compaction=False,
                refuses_checkpoint_required=True,
            )
        )
        compressor = SimpleNamespace(
            compression_count=0,
            last_compression_rough_tokens=0,
            last_prompt_tokens=100,
            last_completion_tokens=20,
            awaiting_real_usage_after_compression=False,
        )
        agent = SimpleNamespace(
            api_mode="delegated_no_compact",
            session_id="s-1",
            platform="cli",
            _cached_system_prompt="sys-cached",
            context_compressor=compressor,
            compression_checkpoint_required=False,
        )
        msgs = [{"role": "user", "content": "hi"}]
        out_msgs, out_prompt = compress_context(agent, msgs, "sys-msg", force=True)
        assert out_msgs is msgs
        assert out_prompt == "sys-cached"

        # With checkpoint_required armed, fails closed with CompressionCheckpointUnavailable.
        agent.compression_checkpoint_required = True
        with pytest.raises(CompressionCheckpointUnavailable, match="delegated_no_compact"):
            compress_context(agent, msgs, "sys-msg", force=True)

    def test_turn_context_compaction_gate_honors_traits(self, cleanup_modes):
        from agent.compaction.turn.preflight_flow import (
            _codex_native_auto_compaction,
            _delegated_runtime_skips_auto_compaction,
        )

        cleanup_modes(
            DelegatedRuntimeSpec(
                api_mode="delegated_owns_thread",
                run_turn=_dummy_turn,
                owns_authoritative_thread=True,
                supports_hermes_compaction=False,
            )
        )
        cleanup_modes(
            DelegatedRuntimeSpec(
                api_mode="delegated_hermes_compact",
                run_turn=_dummy_turn,
                owns_authoritative_thread=True,
                supports_hermes_compaction=True,
            )
        )
        assert _delegated_runtime_skips_auto_compaction(SimpleNamespace(api_mode="delegated_owns_thread")) is True
        assert _delegated_runtime_skips_auto_compaction(SimpleNamespace(api_mode="delegated_hermes_compact")) is False

        # Prepared compaction uses the exact same supports_hermes_compaction trait.
        from agent.compaction.modes.prepared import PreparedCompaction

        mgr = PreparedCompaction()
        from agent.compaction.policy import CompactionPolicy

        comp = SimpleNamespace(
            _micro_compact_enabled=False,
            awaiting_real_usage_after_compression=False,
            _fallback_compression_streak=0,
            last_prompt_tokens=900,
            threshold_tokens=1000,
            _summary_failure_cooldown_until=0.0,
            policy=CompactionPolicy(
                enabled=True, context_length=4000, threshold=1000, tail_budget=1000,
                protect_first_n=3, protect_last_n=20, max_attempts=3, abort_on_failure=False,
                input_window=4000,
            ),
        )
        blocked_agent = SimpleNamespace(
            api_mode="delegated_owns_thread",
            compression_enabled=True,
            _persist_disabled=False,
            codex_responses_native_compaction=False,
        )
        allowed_agent = SimpleNamespace(
            api_mode="delegated_hermes_compact",
            compression_enabled=True,
            _persist_disabled=False,
            codex_responses_native_compaction=False,
        )
        assert mgr._blocked(blocked_agent, comp, "cli") is True
        assert mgr._blocked(allowed_agent, comp, "cli") is False
        assert _codex_native_auto_compaction(
            SimpleNamespace(api_mode="codex_app_server", codex_app_server_auto_compaction="native")
        ) is True
        assert _codex_native_auto_compaction(
            SimpleNamespace(api_mode="codex_app_server", codex_app_server_auto_compaction="hermes")
        ) is False

    def test_background_review_traits(self, cleanup_modes):
        from agent.background_review import _parent_can_emit_tool_calls, _resolve_review_runtime

        cleanup_modes(
            DelegatedRuntimeSpec(
                api_mode="delegated_with_review_fallback",
                run_turn=_dummy_turn,
                background_review_fallback_mode="chat_completions",
            )
        )
        cleanup_modes(
            DelegatedRuntimeSpec(
                api_mode="delegated_no_review_fallback",
                run_turn=_dummy_turn,
                background_review_fallback_mode=None,
            )
        )

        def _make_parent(api_mode: str):
            return SimpleNamespace(
                provider="ext",
                model="ext-model",
                api_mode=api_mode,
                client=None,
                _current_main_runtime=lambda: {"api_mode": api_mode, "api_key": "k", "base_url": "http://x"},
            )

        p_codex = _make_parent("codex_app_server")
        assert _resolve_review_runtime(p_codex, task_cfg={})["api_mode"] == "codex_responses"
        assert _parent_can_emit_tool_calls(p_codex) is True

        p_fb = _make_parent("delegated_with_review_fallback")
        assert _resolve_review_runtime(p_fb, task_cfg={})["api_mode"] == "chat_completions"
        assert _parent_can_emit_tool_calls(p_fb) is True

        p_none = _make_parent("delegated_no_review_fallback")
        assert _resolve_review_runtime(p_none, task_cfg={})["api_mode"] == "delegated_no_review_fallback"
        assert _parent_can_emit_tool_calls(p_none) is False

    def test_close_session_wired_in_agent_close_and_release_clients(self, cleanup_modes, monkeypatch):
        from run_agent import AIAgent

        closed: list[str] = []

        def _close_raising(_agent):
            closed.append("raising")
            raise RuntimeError("boom")

        def _close_custom(agent):
            if getattr(agent, "_custom_session", None) is not None:
                agent._custom_session = None
                closed.append("custom")

        cleanup_modes(DelegatedRuntimeSpec(api_mode="rt_raises", run_turn=_dummy_turn, close_session=_close_raising))
        cleanup_modes(DelegatedRuntimeSpec(api_mode="rt_custom", run_turn=_dummy_turn, close_session=_close_custom))

        agent = AIAgent.__new__(AIAgent)
        agent.session_id = "s-close"
        agent.client = None
        agent._active_children_lock = threading.Lock()
        agent._active_children = set()
        agent._end_session_on_close = False
        agent._session_messages = []
        agent._custom_session = object()

        monkeypatch.setattr("agent.client_lifecycle.cleanup_vm", lambda _task_id: None)
        monkeypatch.setattr("agent.client_lifecycle.cleanup_browser", lambda _task_id: None)

        agent.release_clients()
        assert "raising" in closed and "custom" in closed
        assert agent._custom_session is None

        # Re-attach and test close().
        closed.clear()
        agent._custom_session = object()
        agent.close()
        assert "raising" in closed and "custom" in closed
        assert agent._custom_session is None

        # Direct helper works on bare objects too.
        closed.clear()
        bare = SimpleNamespace(_custom_session=object())
        close_delegated_runtime_sessions(bare)
        assert "custom" in closed and bare._custom_session is None

    def test_codex_teardown_is_unified_and_idempotent(self, monkeypatch):
        from agent import codex_runtime
        from run_agent import AIAgent

        calls: list[str] = []
        orig_close = codex_runtime._close_codex_session

        def _spy_close(target):
            calls.append("codex_runtime")
            orig_close(target)

        monkeypatch.setattr(codex_runtime, "_close_codex_session", _spy_close)
        monkeypatch.setattr("agent.client_lifecycle.cleanup_vm", lambda _task_id: None)
        monkeypatch.setattr("agent.client_lifecycle.cleanup_browser", lambda _task_id: None)

        class _Session:
            def __init__(self, *, fail: bool = False):
                self.closed = 0
                self._fail = fail

            def close(self):
                self.closed += 1
                if self._fail:
                    raise RuntimeError("boom")

        agent = AIAgent.__new__(AIAgent)
        agent.api_mode = "codex_app_server"
        agent.session_id = "test-codex-teardown"
        agent._active_task_id = "test-codex-teardown"
        agent._process_owner_task_ids = set()
        agent.client = None
        agent._active_children_lock = threading.Lock()
        agent._active_children = set()
        agent._end_session_on_close = False
        agent._session_messages = []

        s1 = _Session()
        agent._codex_session = s1
        agent.release_clients()
        assert s1.closed == 1
        assert agent._codex_session is None
        assert calls == ["codex_runtime"]

        # Calling close() again is idempotent.
        agent.close()
        assert s1.closed == 1
        assert calls == ["codex_runtime", "codex_runtime"]

        # Raising close() still clears _codex_session via close_delegated_runtime_sessions on bare objects.
        s2 = _Session(fail=True)
        bare = SimpleNamespace(_codex_session=s2)
        close_delegated_runtime_sessions(bare)
        assert s2.closed == 1
        assert bare._codex_session is None
        assert calls == ["codex_runtime", "codex_runtime", "codex_runtime"]


# ---------------------------------------------------------------------------
# 5. Generic interrupt / steer hooks
# ---------------------------------------------------------------------------


class TestDelegatedInterruptHooks:
    def test_interrupt_and_redirect_forward_to_registered_hooks(self):
        events: list[tuple] = []
        agent = _bare_interrupt_agent(api_mode="custom_delegated")

        dispose = register_delegated_interrupt_hooks(
            agent,
            request_interrupt=lambda: events.append(("interrupt",)),
            request_steer=lambda text: (events.append(("steer", text)) or True),
        )
        assert agent.redirect("adjust approach") is True
        assert events == [("steer", "adjust approach")]
        assert agent._turn_user_intervened is True

        assert agent.interrupt("stop") is True
        assert events == [("steer", "adjust approach"), ("interrupt",)]

        # Redirect after interrupt is declined without calling hook.
        assert agent.redirect("too late") is False
        assert len(events) == 2

        dispose()
        agent._interrupt_requested = False
        assert agent.redirect("after dispose") is False

    def test_disposer_is_identity_safe(self):
        seen: list[str] = []
        agent = _bare_interrupt_agent(api_mode="custom_delegated")

        dispose_first = register_delegated_interrupt_hooks(
            agent, request_interrupt=lambda: seen.append("first")
        )
        dispose_second = register_delegated_interrupt_hooks(
            agent, request_interrupt=lambda: seen.append("second")
        )

        # Disposing the superseded registration must leave the second intact.
        dispose_first()
        agent.interrupt()
        assert seen == ["second"]

        dispose_second()
        seen.clear()
        agent._interrupt_requested = False
        agent.interrupt()
        assert seen == []

    def test_codex_session_fallback_parity(self):
        seen: list[tuple] = []
        agent = _bare_interrupt_agent(api_mode="codex_app_server")
        agent._codex_session = SimpleNamespace(
            request_interrupt=lambda: seen.append(("interrupt",)),
            request_steer=lambda text: (seen.append(("steer", text)) or True),
        )

        assert agent.redirect("steer codex") is True
        assert agent.interrupt() is True
        assert seen == [("steer", "steer codex"), ("interrupt",)]

        clear_delegated_interrupt_hooks(agent)

    def test_hook_type_validation(self):
        agent = _bare_interrupt_agent()
        with pytest.raises(TypeError, match="request_interrupt"):
            register_delegated_interrupt_hooks(agent, request_interrupt="bad")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="request_steer"):
            register_delegated_interrupt_hooks(agent, request_steer=42)  # type: ignore[arg-type]

    def test_abandoned_transport_drain_triggers_delegated_interrupt_hook(self):
        from agent.client_lifecycle import ClientLifecycleMixin

        class _DrainAgent(ClientLifecycleMixin):
            def _openai_client_lock(self):
                return threading.RLock()

            def _client_log_context(self):
                return "ctx=test"

        agent = _DrainAgent()
        agent.api_mode = "custom_delegated"
        agent.client = None
        agent._pending_redirect_lock = threading.Lock()
        fired: list[str] = []
        dispose = register_delegated_interrupt_hooks(agent, request_interrupt=lambda: fired.append("drained"))
        try:
            agent._drain_transports_after_abandonment(reason="timeout")
        finally:
            dispose()
        assert fired == ["drained"]


# ---------------------------------------------------------------------------
# 6. PluginContext.register_delegated_runtime & plugin_api.json
# ---------------------------------------------------------------------------


class TestPluginContextRegistration:
    def _make_ctx(
        self,
        tmp_path,
        *,
        name: str,
        source: str,
        granted: list[str] | None = None,
        home_dir: Path | None = None,
        scope_key: str | None = None,
    ):
        from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
        from hermes_constants import hermes_home_key

        home = home_dir if home_dir is not None else (tmp_path / "hermes_home")
        home.mkdir(parents=True, exist_ok=True)
        cfg: dict = {}
        if granted is not None:
            cfg = {"plugins": {"entries": {name: {"granted_capabilities": granted}}}}
        import hermes_yaml as yaml
        (home / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")

        resolved_scope = hermes_home_key(scope_key) if scope_key is not None else hermes_home_key(home)
        manager = PluginManager(scope_key=resolved_scope)
        manifest = PluginManifest(
            name=name,
            version="1.0.0",
            description="test",
            source=source,
            path=str(tmp_path / name),
            key=name,
            capabilities=["delegated_runtime"],
        )
        return manager, PluginContext(manifest, manager)

    def test_bundled_plugin_registers_and_unloads_cleanly(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes_home"))
        manager, ctx = self._make_ctx(tmp_path, name="bundled-rt", source="bundled")
        assert ctx.has_capability("delegated_runtime") is True

        spec = DelegatedRuntimeSpec(api_mode="plugin_bundled_rt", run_turn=_dummy_turn)
        handle = ctx.register_delegated_runtime(spec)
        try:
            assert handle is not None
            assert handle.active is True
            assert get_delegated_runtime("plugin_bundled_rt") is spec
            assert is_delegated_runtime("plugin_bundled_rt") is True

            manager.unload("bundled-rt")
            assert handle.active is False
            assert get_delegated_runtime("plugin_bundled_rt") is None
        finally:
            unregister_delegated_runtime("plugin_bundled_rt", expected=spec)

    def test_user_plugin_requires_delegated_runtime_capability(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes_home"))
        spec = DelegatedRuntimeSpec(api_mode="plugin_user_rt", run_turn=_dummy_turn)

        # Denied when not granted.
        _, ctx_denied = self._make_ctx(tmp_path, name="user-rt-denied", source="user", granted=[])
        assert ctx_denied.has_capability("delegated_runtime") is False
        with pytest.raises(PermissionError, match="delegated_runtime"):
            ctx_denied.register_delegated_runtime(spec)
        assert get_delegated_runtime("plugin_user_rt") is None

        # Allowed when granted, cleaned up on unload.
        manager, ctx_allowed = self._make_ctx(
            tmp_path, name="user-rt-allowed", source="user", granted=["delegated_runtime"]
        )
        assert ctx_allowed.has_capability("delegated_runtime") is True
        handle = ctx_allowed.register_delegated_runtime(spec)
        try:
            assert handle is not None
            assert get_delegated_runtime("plugin_user_rt") is spec
            manager.unload("user-rt-allowed")
            assert handle.active is False
            assert get_delegated_runtime("plugin_user_rt") is None
        finally:
            unregister_delegated_runtime("plugin_user_rt", expected=spec)

    def test_plugin_cannot_override_builtin_or_pass_wrong_type(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes_home"))
        _, ctx = self._make_ctx(tmp_path, name="bundled-bad", source="bundled")

        with pytest.raises(TypeError, match="DelegatedRuntimeSpec"):
            ctx.register_delegated_runtime("not-a-spec")

        codex_override = DelegatedRuntimeSpec(api_mode="codex_app_server", run_turn=_dummy_turn)
        with pytest.raises(ValueError, match="built-in delegated runtime"):
            ctx.register_delegated_runtime(codex_override)

        core_override = DelegatedRuntimeSpec(api_mode="chat_completions", run_turn=_dummy_turn)
        with pytest.raises(ValueError, match="Core API mode"):
            ctx.register_delegated_runtime(core_override)

    @pytest.mark.parametrize(
        ("plugin_name", "source", "granted"),
        [
            ("profile-bundled-rt", "bundled", None),
            ("profile-user-granted-rt", "user", ["delegated_runtime"]),
            ("profile-user-ungranted-rt", "user", []),
        ],
    )
    def test_non_launch_profile_manager_cannot_register_or_disturb_delegated_runtime(
        self, tmp_path, monkeypatch, caplog, plugin_name, source, granted
    ):
        launch_home = tmp_path / "hermes_home"
        profile_home = launch_home / "profiles" / "bot"
        monkeypatch.setenv("HERMES_HOME", str(launch_home))

        launch_manager, launch_ctx = self._make_ctx(
            tmp_path, name="launch-rt", source="bundled", home_dir=launch_home
        )
        launch_spec = DelegatedRuntimeSpec(api_mode="launch_owned_rt", run_turn=_dummy_turn)
        launch_handle = launch_ctx.register_delegated_runtime(launch_spec)
        assert launch_handle is not None

        profile_manager, profile_ctx = self._make_ctx(
            tmp_path, name=plugin_name, source=source, granted=granted, home_dir=profile_home
        )
        new_mode = f"profile_only_{plugin_name.replace('-', '_')}"
        new_spec = DelegatedRuntimeSpec(api_mode=new_mode, run_turn=_dummy_turn)
        colliding_spec = DelegatedRuntimeSpec(api_mode="launch_owned_rt", run_turn=_dummy_turn)

        try:
            # Type validation still runs before launch-scope deferral.
            with pytest.raises(TypeError, match="DelegatedRuntimeSpec"):
                profile_ctx.register_delegated_runtime("not-a-spec")

            with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
                reg_new = profile_ctx.register_delegated_runtime(new_spec)
                reg_colliding = profile_ctx.register_delegated_runtime(colliding_spec)

            assert reg_new is None
            assert reg_colliding is None
            assert get_delegated_runtime(new_mode) is None
            assert get_delegated_runtime("launch_owned_rt") is launch_spec
            assert plugin_name not in profile_manager._ownership_ledger
            assert profile_manager._ownership_ledger == {}
            assert any(
                plugin_name in rec.getMessage()
                and new_mode in rec.getMessage()
                and "owned by launch scope" in rec.getMessage()
                for rec in caplog.records
            )
            assert any(
                plugin_name in rec.getMessage()
                and "launch_owned_rt" in rec.getMessage()
                and "owned by launch scope" in rec.getMessage()
                for rec in caplog.records
            )

            # Unloading the profile manager must leave the launch-scope runtime intact.
            profile_manager.unload()
            assert get_delegated_runtime("launch_owned_rt") is launch_spec
            assert launch_handle.active is True
        finally:
            launch_manager.unload("launch-rt")
            unregister_delegated_runtime("launch_owned_rt", expected=launch_spec)
            unregister_delegated_runtime(new_mode, expected=new_spec)

    def test_profile_directory_as_process_launch_home_can_register_delegated_runtime(
        self, tmp_path, monkeypatch
    ):
        from hermes_constants import get_routing_process_hermes_home, hermes_home_key

        launch_home = tmp_path / "profiles" / "bot"
        monkeypatch.setenv("HERMES_HOME", str(launch_home))

        manager, ctx = self._make_ctx(
            tmp_path,
            name="profile-launch-rt",
            source="user",
            granted=["delegated_runtime"],
            home_dir=launch_home,
        )
        spec = DelegatedRuntimeSpec(api_mode="profile_launch_owned_rt", run_turn=_dummy_turn)
        handle = ctx.register_delegated_runtime(spec)
        try:
            assert manager.scope_key == hermes_home_key(get_routing_process_hermes_home())
            assert handle is not None
            assert handle.active is True
            assert get_delegated_runtime("profile_launch_owned_rt") is spec

            manager.unload("profile-launch-rt")
            assert handle.active is False
            assert get_delegated_runtime("profile_launch_owned_rt") is None
        finally:
            unregister_delegated_runtime("profile_launch_owned_rt", expected=spec)

    def test_pinned_launch_identity_guards_profile_when_env_mirrored(
        self, tmp_path, monkeypatch, caplog
    ):
        from hermes_constants import pin_process_hermes_home

        launch_home = tmp_path / "hermes_home"
        profile_home = launch_home / "profiles" / "bot"
        monkeypatch.setenv("HERMES_HOME", str(launch_home))

        launch_manager, launch_ctx = self._make_ctx(
            tmp_path, name="launch-pinned-rt", source="bundled", home_dir=launch_home
        )
        existing_spec = DelegatedRuntimeSpec(api_mode="pinned_launch_existing_rt", run_turn=_dummy_turn)
        second_spec = DelegatedRuntimeSpec(api_mode="pinned_launch_second_rt", run_turn=_dummy_turn)
        profile_new_spec = DelegatedRuntimeSpec(api_mode="pinned_profile_blocked_rt", run_turn=_dummy_turn)
        profile_collide_spec = DelegatedRuntimeSpec(api_mode="pinned_launch_existing_rt", run_turn=_dummy_turn)

        existing_handle = launch_ctx.register_delegated_runtime(existing_spec)
        assert existing_handle is not None

        profile_manager, profile_ctx = self._make_ctx(
            tmp_path,
            name="profile-mirrored-rt",
            source="user",
            granted=["delegated_runtime"],
            home_dir=profile_home,
        )

        pin_process_hermes_home(launch_home)
        try:
            # Mirror HERMES_HOME to the served profile (as an embedding host does).
            monkeypatch.setenv("HERMES_HOME", str(profile_home))

            with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
                reg_new = profile_ctx.register_delegated_runtime(profile_new_spec)
                reg_collide = profile_ctx.register_delegated_runtime(profile_collide_spec)

            assert reg_new is None
            assert reg_collide is None
            assert get_delegated_runtime("pinned_profile_blocked_rt") is None
            assert get_delegated_runtime("pinned_launch_existing_rt") is existing_spec
            assert profile_manager._ownership_ledger == {}
            assert any(
                "profile-mirrored-rt" in rec.getMessage()
                and "pinned_profile_blocked_rt" in rec.getMessage()
                and "owned by launch scope" in rec.getMessage()
                for rec in caplog.records
            )

            # Launch manager still succeeds even while HERMES_HOME is mirrored to profile_home.
            second_handle = launch_ctx.register_delegated_runtime(second_spec)
            assert second_handle is not None
            assert second_handle.active is True
            assert get_delegated_runtime("pinned_launch_second_rt") is second_spec

            launch_manager.unload("launch-pinned-rt")
            assert existing_handle.active is False
            assert second_handle.active is False
            assert get_delegated_runtime("pinned_launch_existing_rt") is None
            assert get_delegated_runtime("pinned_launch_second_rt") is None
        finally:
            pin_process_hermes_home(None)
            launch_manager.unload("launch-pinned-rt")
            unregister_delegated_runtime("pinned_launch_existing_rt", expected=existing_spec)
            unregister_delegated_runtime("pinned_launch_second_rt", expected=second_spec)
            unregister_delegated_runtime("pinned_profile_blocked_rt", expected=profile_new_spec)

    def test_hermes_home_override_respects_launch_scope_and_own_home_consent(
        self, tmp_path, monkeypatch, caplog
    ):
        import hermes_yaml as yaml
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        launch_home = tmp_path / "hermes_home"
        profile_home = launch_home / "profiles" / "bot"
        monkeypatch.setenv("HERMES_HOME", str(launch_home))

        profile_manager, profile_ctx = self._make_ctx(
            tmp_path,
            name="override-profile-rt",
            source="user",
            granted=["delegated_runtime"],
            home_dir=profile_home,
        )
        launch_manager, launch_allowed_ctx = self._make_ctx(
            tmp_path,
            name="launch-user-allowed",
            source="user",
            granted=["delegated_runtime"],
            home_dir=launch_home,
        )
        _, launch_denied_ctx = self._make_ctx(
            tmp_path,
            name="launch-user-denied",
            source="user",
            granted=[],
            home_dir=launch_home,
        )
        # Re-write both config files so each home's grants are opposite for the two launch plugins.
        (launch_home / "config.yaml").write_text(
            yaml.safe_dump(
                {
                    "plugins": {
                        "entries": {
                            "launch-user-allowed": {"granted_capabilities": ["delegated_runtime"]},
                            "launch-user-denied": {"granted_capabilities": []},
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        (profile_home / "config.yaml").write_text(
            yaml.safe_dump(
                {
                    "plugins": {
                        "entries": {
                            "override-profile-rt": {"granted_capabilities": ["delegated_runtime"]},
                            "launch-user-allowed": {"granted_capabilities": []},
                            "launch-user-denied": {"granted_capabilities": ["delegated_runtime"]},
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        profile_spec = DelegatedRuntimeSpec(api_mode="override_profile_rt", run_turn=_dummy_turn)
        launch_allowed_spec = DelegatedRuntimeSpec(api_mode="override_launch_allowed_rt", run_turn=_dummy_turn)
        launch_denied_spec = DelegatedRuntimeSpec(api_mode="override_launch_denied_rt", run_turn=_dummy_turn)

        token = set_hermes_home_override(profile_home)
        try:
            # Non-launch profile manager returns None even when it matches the ambient override.
            with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
                assert profile_ctx.register_delegated_runtime(profile_spec) is None
            assert get_delegated_runtime("override_profile_rt") is None
            assert profile_manager._ownership_ledger == {}

            # Launch manager verifies consent against launch_home (not the ambient profile_home).
            handle = launch_allowed_ctx.register_delegated_runtime(launch_allowed_spec)
            assert handle is not None
            assert handle.active is True
            assert get_delegated_runtime("override_launch_allowed_rt") is launch_allowed_spec

            with pytest.raises(PermissionError, match="delegated_runtime"):
                launch_denied_ctx.register_delegated_runtime(launch_denied_spec)
            assert get_delegated_runtime("override_launch_denied_rt") is None

            launch_manager.unload("launch-user-allowed")
            assert handle.active is False
            assert get_delegated_runtime("override_launch_allowed_rt") is None
        finally:
            reset_hermes_home_override(token)
            launch_manager.unload("launch-user-allowed")
            unregister_delegated_runtime("override_profile_rt", expected=profile_spec)
            unregister_delegated_runtime("override_launch_allowed_rt", expected=launch_allowed_spec)
            unregister_delegated_runtime("override_launch_denied_rt", expected=launch_denied_spec)

    def test_wrong_type_from_ungranted_launch_user_plugin_raises_type_error(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes_home"))
        _, ctx_denied = self._make_ctx(tmp_path, name="user-rt-ungranted", source="user", granted=[])

        with pytest.raises(TypeError, match="DelegatedRuntimeSpec"):
            ctx_denied.register_delegated_runtime("not-a-spec")

    def test_non_launch_profile_builtin_and_core_api_modes_return_none(
        self, tmp_path, monkeypatch, caplog
    ):
        launch_home = tmp_path / "hermes_home"
        profile_home = launch_home / "profiles" / "bot"
        monkeypatch.setenv("HERMES_HOME", str(launch_home))

        profile_manager, profile_ctx = self._make_ctx(
            tmp_path, name="profile-reserved-mode-rt", source="bundled", home_dir=profile_home
        )
        original_codex = get_delegated_runtime("codex_app_server")
        assert original_codex is not None

        builtin_spec = DelegatedRuntimeSpec(api_mode="codex_app_server", run_turn=_dummy_turn)
        core_spec = DelegatedRuntimeSpec(api_mode="chat_completions", run_turn=_dummy_turn)

        with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
            assert profile_ctx.register_delegated_runtime(builtin_spec) is None
            assert profile_ctx.register_delegated_runtime(core_spec) is None

        assert get_delegated_runtime("codex_app_server") is original_codex
        assert get_delegated_runtime("chat_completions") is None
        assert profile_manager._ownership_ledger == {}

    def test_symlinked_launch_home_path_equivalence(self, tmp_path, monkeypatch):
        from hermes_constants import hermes_home_key

        real_home = tmp_path / "real_hermes_home"
        real_home.mkdir()
        symlink_home = tmp_path / "symlink_hermes_home"
        symlink_home.symlink_to(real_home, target_is_directory=True)
        monkeypatch.setenv("HERMES_HOME", str(symlink_home))

        manager, ctx = self._make_ctx(
            tmp_path,
            name="symlink-launch-rt",
            source="user",
            granted=["delegated_runtime"],
            home_dir=real_home,
        )
        spec = DelegatedRuntimeSpec(api_mode="symlink_launch_owned_rt", run_turn=_dummy_turn)
        handle = ctx.register_delegated_runtime(spec)
        try:
            assert manager.scope_key == hermes_home_key(symlink_home)
            assert handle is not None
            assert handle.active is True
            assert get_delegated_runtime("symlink_launch_owned_rt") is spec

            manager.unload("symlink-launch-rt")
            assert handle.active is False
            assert get_delegated_runtime("symlink_launch_owned_rt") is None
        finally:
            unregister_delegated_runtime("symlink_launch_owned_rt", expected=spec)

    def test_published_plugin_api_entries_resolve(self):
        root = Path(__file__).resolve().parents[2]
        data = json.loads((root / "hermes_cli" / "data" / "plugin_api.json").read_text(encoding="utf-8-sig"))
        entries = {entry for group in data["groups"] for entry in group["entries"]}
        expected = {
            "agent.delegated_runtime:DelegatedRuntimeSpec",
            "agent.delegated_runtime:get_delegated_runtime",
            "agent.delegated_runtime:is_delegated_runtime",
            "agent.delegated_runtime:registered_delegated_api_modes",
            "agent.interrupt_control:register_delegated_interrupt_hooks",
            "agent.interrupt_control:clear_delegated_interrupt_hooks",
            "agent.turn_recovery:activate_delegated_runtime_fallback",
        }
        assert expected.issubset(entries)
        # Direct mutators stay private so plugins must go through capability-gated ctx.register_delegated_runtime.
        assert "agent.delegated_runtime:register_delegated_runtime" not in entries
        assert "agent.delegated_runtime:unregister_delegated_runtime" not in entries
        for entry in expected:
            mod_name, _, attr = entry.partition(":")
            mod = importlib.import_module(mod_name)
            assert hasattr(mod, attr), entry


class _CustodyAgent:
    """Weakref-able bare agent for custody tests (the lease path holds a weakref)."""

    def __init__(self, **attrs):
        self.__dict__.update(attrs)


class TestRuntimeCustody:
    """An acquired runtime generation owns its session across unregister/reload."""

    def _loop_state(self):
        return SimpleNamespace(
            user_message="hello", original_user_message="hello",
            messages=[{"role": "user", "content": "hello"}],
            effective_task_id="task-custody", _should_review_memory=False,
            turn_id="turn-custody", api_call_count=0, active_system_prompt="sys",
            final_response=None, _turn_exit_reason=None,
        )

    def test_acquired_generation_survives_unregister_and_closes_once(self, cleanup_modes):
        from agent.conversation_loop import _turn_without_loop
        from agent.delegated_runtime import get_delegated_runtime_binding

        closed: list[str] = []

        def _close(agent):
            if getattr(agent, "_live_session", None) == "A":
                closed.append("A")
                agent._live_session = None

        cleanup_modes(DelegatedRuntimeSpec(api_mode="custody_survive", run_turn=_dummy_turn, close_session=_close))
        agent = _CustodyAgent(api_mode="custody_survive", _live_session="A")

        assert _turn_without_loop(agent, self._loop_state(), "")["final_response"] == "ok"
        binding = get_delegated_runtime_binding(agent)
        assert binding is not None and binding.spec.api_mode == "custody_survive"
        assert get_delegated_runtime("custody_survive") is binding.spec

        # Unpublish for new admissions; the bound agent keeps its acquired generation.
        assert unregister_delegated_runtime("custody_survive", expected=binding.spec) is True
        res = _turn_without_loop(agent, self._loop_state(), "")
        assert res is not None and res["final_response"] == "ok"

        # Release consumes the once-only receipt: closer runs exactly once across both calls.
        close_delegated_runtime_sessions(agent)
        close_delegated_runtime_sessions(agent)
        assert closed == ["A"]
        assert agent._live_session is None
        assert get_delegated_runtime_binding(agent) is None

    def test_successor_serves_new_agents_and_never_inherits_old_agent_session(self, cleanup_modes):
        from agent.conversation_loop import _turn_without_loop
        from agent.delegated_runtime import get_delegated_runtime_binding

        events: list[str] = []

        def _turn_a(agent, **kwargs):
            return {"final_response": "from-a", "messages": kwargs["messages"], "completed": True,
                    "interrupted": False, "api_calls": 1, "error": None, "exit_reason": None}

        def _turn_b(agent, **kwargs):
            return {"final_response": "from-b", "messages": kwargs["messages"], "completed": True,
                    "interrupted": False, "api_calls": 1, "error": None, "exit_reason": None}

        def _close_a(agent):
            if getattr(agent, "_owner", None) == "A":
                events.append("close-a")
                agent._owner = None

        def _close_b(agent):
            if getattr(agent, "_owner", None) == "B":
                events.append("close-b")
                agent._owner = None

        spec_a = DelegatedRuntimeSpec("custody_stack", _turn_a, close_session=_close_a)
        cleanup_modes(spec_a)
        old_agent = _CustodyAgent(api_mode="custody_stack", _owner="A")
        assert _turn_without_loop(old_agent, self._loop_state(), "")["final_response"] == "from-a"
        assert get_delegated_runtime_binding(old_agent).spec is spec_a
        assert unregister_delegated_runtime("custody_stack", expected=spec_a) is True

        spec_b = DelegatedRuntimeSpec("custody_stack", _turn_b, close_session=_close_b)
        cleanup_modes(spec_b)
        fresh_agent = _CustodyAgent(api_mode="custody_stack", _owner="B")
        assert _turn_without_loop(fresh_agent, self._loop_state(), "")["final_response"] == "from-b"
        assert get_delegated_runtime_binding(fresh_agent).spec is spec_b
        # The already-bound agent stays on its generation; the successor never touched it.
        assert _turn_without_loop(old_agent, self._loop_state(), "")["final_response"] == "from-a"
        assert events == []

        close_delegated_runtime_sessions(old_agent)
        assert events == ["close-a"]
        close_delegated_runtime_sessions(fresh_agent)
        assert events == ["close-a", "close-b"]

    def test_unregistered_known_mode_is_refused_instead_of_generic_fallback(self, cleanup_modes):
        from agent.conversation_loop import _turn_without_loop

        spec = cleanup_modes(DelegatedRuntimeSpec(api_mode="custody_gone", run_turn=_dummy_turn))
        assert unregister_delegated_runtime("custody_gone", expected=spec) is True

        agent = _CustodyAgent(api_mode="custody_gone")
        res = _turn_without_loop(agent, self._loop_state(), "")
        assert res is not None
        assert res["failed"] is True and res["completed"] is False
        assert "no longer registered" in res["final_response"]
        assert res["exit_reason"] == "delegated_runtime_unavailable"

    def test_prepared_compaction_route_plan_keeps_acquired_generation(self, cleanup_modes):
        from agent.compaction.modes.prepared import PreparedCompaction
        from agent.compaction.policy import CompactionPolicy
        from agent.compaction.route_plan import route_plan_for_agent
        from agent.delegated_runtime import acquire_delegated_runtime

        mode = "custody_prepared_compaction"
        policy = CompactionPolicy(
            enabled=True, context_length=4000, threshold=1000, tail_budget=1000,
            protect_first_n=3, protect_last_n=20, max_attempts=3, abort_on_failure=False,
            input_window=4000,
        )

        def _make_comp():
            return SimpleNamespace(
                _micro_compact_enabled=False,
                awaiting_real_usage_after_compression=False,
                _fallback_compression_streak=0,
                last_prompt_tokens=900,
                threshold_tokens=1000,
                summary_model=None,
                threshold_percent=0.25,
                _summary_failure_cooldown_until=0.0,
                policy=policy,
            )

        def _make_agent():
            return SimpleNamespace(
                api_mode=mode,
                compression_enabled=True,
                _persist_disabled=False,
                codex_responses_native_compaction=False,
                compression_checkpoint_required=False,
            )

        spec_a = DelegatedRuntimeSpec(
            api_mode=mode,
            run_turn=_dummy_turn,
            supports_hermes_compaction=False,
        )
        cleanup_modes(spec_a)
        old_agent = _make_agent()
        comp = _make_comp()
        mgr = PreparedCompaction()
        assert acquire_delegated_runtime(old_agent).spec is spec_a
        assert route_plan_for_agent(old_agent, compressor=comp).prepared_enabled is False
        assert mgr._blocked(old_agent, comp, "cli") is True

        # Unregistering A leaves the already-bound agent on A.
        assert unregister_delegated_runtime(mode, expected=spec_a) is True
        assert route_plan_for_agent(old_agent, compressor=comp).prepared_enabled is False
        assert mgr._blocked(old_agent, comp, "cli") is True

        # Registering same-name B with supports_hermes_compaction=True unblocks only fresh agents.
        spec_b = DelegatedRuntimeSpec(
            api_mode=mode,
            run_turn=_dummy_turn,
            supports_hermes_compaction=True,
        )
        cleanup_modes(spec_b)
        fresh_agent = _make_agent()
        assert acquire_delegated_runtime(fresh_agent).spec is spec_b
        assert route_plan_for_agent(old_agent, compressor=comp).prepared_enabled is False
        assert mgr._blocked(old_agent, comp, "cli") is True
        assert route_plan_for_agent(fresh_agent, compressor=comp).prepared_enabled is True
        assert mgr._blocked(fresh_agent, comp, "cli") is False
