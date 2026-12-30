"""A pending compaction verdict belongs to the compacted thread and session.

After a compaction the host waits for a real reading (``awaiting_real_usage_after_compression``) and arms the
ineffective-compaction strike (``_verify_compaction_cleared_threshold``). When that thread or session is replaced
(retired Codex thread, prompt/provider change, session reset), both must go with it: otherwise the
next idle/hygiene compaction is skipped, and the new thread's first high reading is booked as a strike against a
compaction it never had.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.compaction.context_compressor import ContextCompressor
from agent.context_engine.contract import ContextEngine


def _armed_compressor() -> ContextCompressor:
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=100_000):
        compressor = ContextCompressor(model="test-model", quiet_mode=True)
    compressor.awaiting_real_usage_after_compression = True
    compressor._verify_compaction_cleared_threshold = True
    return compressor


class _PluginEngine(ContextEngine):
    """A compliant plugin engine: tracks tokens, overrides the reset hook, knows nothing of the host latch."""

    def __init__(self) -> None:
        self.resets = 0

    @property
    def name(self) -> str:
        return "plugin"

    def update_from_response(self, usage: dict) -> None:
        self.last_prompt_tokens = usage["prompt_tokens"]

    def on_session_reset(self) -> None:
        self.resets += 1

    def update_model(self, *args, **kwargs) -> None:
        pass

    def should_compress(self, prompt_tokens=None) -> bool:
        return False

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        return messages


class _Closable:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


def test_retiring_the_codex_thread_drops_its_pending_verdict():
    from agent.codex_runtime import _close_codex_session

    compressor = _armed_compressor()
    agent = SimpleNamespace(_codex_session=_Closable(), context_compressor=compressor)
    session = agent._codex_session

    _close_codex_session(agent)

    assert session.closed and agent._codex_session is None
    assert compressor.awaiting_real_usage_after_compression is False
    assert compressor._verify_compaction_cleared_threshold is False
    # The new thread's first high reading is a plain reading, not an ineffective-compaction strike.
    compressor.update_from_response({"prompt_tokens": compressor.threshold_tokens + 1, "completion_tokens": 1})
    assert compressor._ineffective_compression_count == 0


def test_a_prompt_change_that_replaces_the_thread_drops_the_verdict():
    from agent import codex_runtime

    compressor = _armed_compressor()
    old = _Closable()
    agent = SimpleNamespace(_codex_session=old, context_compressor=compressor, _codex_session_prompt="old prompt",
                            _codex_session_model_provider=None)
    with (patch.object(codex_runtime, "_codex_developer_instructions", return_value="new prompt"),
          patch.object(codex_runtime, "_codex_model_provider", return_value=None),
          patch("agent.transports.codex_app_server_session.CodexAppServerSession") as session_cls,
          patch("hermes_cli.codex_runtime_switch.get_configured_codex_binary", return_value="codex"),
          patch("hermes_cli.config.load_config", return_value={})):
        codex_runtime._ensure_codex_session(agent, [])

    assert old.closed and agent._codex_session is session_cls.return_value
    assert compressor.awaiting_real_usage_after_compression is False
    assert compressor._verify_compaction_cleared_threshold is False


def test_an_unchanged_thread_keeps_the_verdict():
    from agent import codex_runtime

    compressor = _armed_compressor()
    live = _Closable()
    agent = SimpleNamespace(_codex_session=live, context_compressor=compressor, _codex_session_prompt="p",
                            _codex_session_model_provider=None)
    with (patch.object(codex_runtime, "_codex_developer_instructions", return_value="p"),
          patch.object(codex_runtime, "_codex_model_provider", return_value=None)):
        codex_runtime._ensure_codex_session(agent, [])

    assert agent._codex_session is live and not live.closed
    assert compressor.awaiting_real_usage_after_compression is True
    assert compressor._verify_compaction_cleared_threshold is True


def test_a_retired_turn_that_compacted_does_not_rearm_the_verdict_for_the_discarded_thread():
    """run_codex_app_server_turn retires a wedged thread; the turn's own compaction bookkeeping must not leave a
    verdict armed for it (the bookkeeping used to run after the thread was already closed)."""
    from agent import codex_runtime
    from agent.transports.codex_app_server_session import TurnResult

    compressor = _armed_compressor()
    compressor.awaiting_real_usage_after_compression = compressor._verify_compaction_cleared_threshold = False
    turn = TurnResult(thread_id="th", turn_id="tu", compacted=True, interrupted=True, should_retire=True,
                      error="turn timed out after 600s")
    class _WedgedSession(_Closable):
        def run_turn(self, **_kw):
            return turn

    session = _WedgedSession()
    agent = SimpleNamespace(_codex_session=session, context_compressor=compressor, compression_checkpoint_required=False)
    with (patch.object(codex_runtime, "_ensure_codex_session"), patch.object(codex_runtime, "_start_codex_thread"),
          patch.object(codex_runtime, "_codex_wire_model", return_value="m"),
          patch.object(codex_runtime, "_codex_turn_effort", return_value=None),
          patch.object(codex_runtime, "_codex_turn_service_tier", return_value=None),
          patch.object(codex_runtime, "_consume_user_interrupt", return_value=(False, None)),
          patch.object(codex_runtime, "_persist_projected_messages", return_value=False),
          patch.object(codex_runtime, "_finish_codex_turn",
                       side_effect=lambda a, t, *_a, **_k: codex_runtime._record_codex_app_server_compaction(a, t) and {})):
        codex_runtime.run_codex_app_server_turn(agent, user_message="hi", original_user_message="hi", messages=[],
                                                effective_task_id="t")

    assert session.closed and agent._codex_session is None
    assert compressor.compression_count == 1  # the compaction itself is still recorded
    assert compressor.awaiting_real_usage_after_compression is False
    assert compressor._verify_compaction_cleared_threshold is False


@pytest.mark.parametrize("make_engine", [_armed_compressor, _PluginEngine])
def test_a_session_reset_drops_the_verdict_on_every_engine(make_engine):
    from run_agent import AIAgent

    engine = make_engine()
    engine.awaiting_real_usage_after_compression = True
    agent = SimpleNamespace(context_compressor=engine, session_id="s")

    AIAgent._transition_context_engine_session(agent)  # ty: ignore[invalid-argument-type]

    assert engine.awaiting_real_usage_after_compression is False
