"""Test: the context engine is notified of a compression boundary.

Compaction runs in place (same session id), and the active context engine
receives on_session_start(sid, boundary_reason="compression",
old_session_id=sid). This lets plugin engines (e.g. hermes-lcm) keep DAG
lineage/checkpoint state across the compaction instead of treating it as a
fresh /new (hermes-lcm#68).
"""

import os
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from agent.context_engine import ContextEngine
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

class TestCompressionBoundaryHook:
    def _make_agent(self, session_db):
        seed_session(session_db, "original-session", "cli")
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
            from run_agent import AIAgent
            agent = AIAgent(
                api_key="test-key",
                base_url="https://openrouter.ai/api/v1",
                model="test/model",
                quiet_mode=True,
                persistence=session_db,
                session_id="original-session",
                skip_context_files=True,
                skip_memory=True,
            )
            return agent

    def test_on_session_start_called_with_compression_boundary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = storage_handle(Path(tmpdir))
            agent = self._make_agent(db)

            # Stub the context compressor: we only need to observe the hook. The boundary hook is only offered
            # to ContextEngine instances (every engine Hermes binds is one).
            compressor = MagicMock(spec=ContextEngine)
            compressor.compress.return_value = [
                {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
                {"role": "user", "content": "tail question"},
            ]
            compressor.compression_count = 1
            compressor.last_prompt_tokens = 0
            compressor.last_completion_tokens = 0
            # Avoid the summary-error warning path
            compressor._last_summary_error = None
            # MagicMock auto-creates truthy attrs; explicitly clear the abort
            # flag so the post-compress abort branch in
            # conversation_compression.py does not short-circuit before the
            # compaction commit we are asserting on.
            compressor._last_compress_aborted = False
            agent.context_compressor = compressor

            original_sid = agent.session_id
            messages = [
                {"role": "user", "content": f"m{i}"} for i in range(10)
            ]

            agent._compress_context(messages, "sys", approx_tokens=10_000)

            # Compaction runs in place: the session id is kept.
            assert agent.session_id == original_sid
            assert agent._last_compaction_in_place is True

            # Hook fired with boundary_reason="compression" and old_session_id
            calls = [
                c for c in compressor.on_session_start.call_args_list
            ]
            assert calls, "on_session_start was never called on the context engine"
            # Find the compression boundary call (there may be others from init)
            comp_calls = [
                c for c in calls
                if c.kwargs.get("boundary_reason") == "compression"
            ]
            assert comp_calls, (
                f"Expected an on_session_start call with "
                f"boundary_reason='compression', got {calls!r}"
            )
            call = comp_calls[-1]
            # Positional session_id (unchanged by in-place compaction)
            assert call.args and call.args[0] == original_sid, \
                f"Expected session_id as first positional arg, got {call!r}"
            assert call.kwargs.get("old_session_id") == original_sid, \
                f"Expected old_session_id={original_sid!r}, got {call.kwargs!r}"
            assert len(comp_calls) == 1

    def test_automatic_notification_follows_core_persistence(self):
        events = []
        with tempfile.TemporaryDirectory() as tmpdir:
            db = storage_handle(Path(tmpdir))
            agent = self._make_agent(db)
            compressor = MagicMock(spec=ContextEngine)
            compressor.compress.return_value = [
                {"role": "user", "content": "summary"}
            ]
            compressor.compression_count = 1
            compressor.last_prompt_tokens = 0
            compressor.last_completion_tokens = 0
            compressor._last_summary_error = None
            compressor._last_compress_aborted = False
            compressor.on_session_start.side_effect = (
                lambda *_args, **kwargs: events.append(
                    kwargs.get("boundary_reason")
                )
            )
            agent.context_compressor = compressor
            import agent.compaction.persistence.store as archive
            original_commit = archive.commit_compaction

            def _record_commit(*args, **kwargs):
                result = original_commit(*args, **kwargs)
                events.append("persist")
                return result

            with patch.object(
                archive, "commit_compaction", side_effect=_record_commit
            ):
                agent._compress_context(
                    [{"role": "user", "content": "request " * 100}],
                    "sys",
                    approx_tokens=100,
                )

            assert events == ["persist", "compression"]

    def test_failure_before_persistence_does_not_notify(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = storage_handle(Path(tmpdir))
            agent = self._make_agent(db)
            compressor = MagicMock()
            compressor.compress.side_effect = RuntimeError("synthetic compression failure")
            agent.context_compressor = compressor

            with pytest.raises(RuntimeError, match="synthetic compression failure"):
                agent._compress_context(
                    [{"role": "user", "content": "request"}],
                    "sys",
                    approx_tokens=100,
                )

            compressor.on_session_start.assert_not_called()

    def test_no_progress_does_not_notify(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db = storage_handle(Path(tmpdir))
            agent = self._make_agent(db)
            compressor = MagicMock()
            compressor.compress.side_effect = lambda messages, **_kwargs: messages
            compressor._last_compress_aborted = False
            agent.context_compressor = compressor
            messages = [{"role": "user", "content": "request"}]

            returned, _ = agent._compress_context(
                messages,
                "sys",
                approx_tokens=100,
            )

            assert returned is messages
            compressor.on_session_start.assert_not_called()

    def test_no_hook_when_no_session_db(self):
        """Without session_db nothing is committed and the hook is not fired."""
        from run_agent import AIAgent
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
            agent = AIAgent(
                api_key="test-key",
                base_url="https://openrouter.ai/api/v1",
                model="test/model",
                quiet_mode=True,
                session_db=None,
                session_id="original-session",
                skip_context_files=True,
                skip_memory=True,
            )

        compressor = MagicMock()
        compressor.compress.return_value = [{"role": "user", "content": "x"}]
        compressor.compression_count = 1
        compressor.last_prompt_tokens = 0
        compressor.last_completion_tokens = 0
        compressor._last_summary_error = None
        agent.context_compressor = compressor

        original_sid = agent.session_id
        agent._compress_context([{"role": "user", "content": "m"}], "sys", approx_tokens=100)

        # No DB => no commit => no compression-boundary hook
        assert agent.session_id == original_sid
        comp_calls = [
            c for c in compressor.on_session_start.call_args_list
            if c.kwargs.get("boundary_reason") == "compression"
        ]
        assert not comp_calls, (
            f"No compression hook should fire without a session_db commit, "
            f"got {comp_calls!r}"
        )

    def test_hook_failure_does_not_break_compression(self):
        """If the context engine raises from on_session_start, compression still completes."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db = storage_handle(Path(tmpdir))
            agent = self._make_agent(db)

            compressor = MagicMock()
            compressor.compress.return_value = [{"role": "user", "content": "summary"}]
            compressor.compression_count = 1
            compressor.last_prompt_tokens = 0
            compressor.last_completion_tokens = 0
            compressor._last_summary_error = None
            compressor._last_compress_aborted = False

            # Raise only on the compression-boundary call, not on earlier calls.
            def _raise_on_compression(*args, **kwargs):
                if kwargs.get("boundary_reason") == "compression":
                    raise RuntimeError("plugin exploded")
            compressor.on_session_start.side_effect = _raise_on_compression
            agent.context_compressor = compressor

            original_sid = agent.session_id

            # Must not raise. Input must be large enough that the fake
            # compressor's one-message summary is a genuine shrink — the
            # no-growth commit guard refuses to commit on transcript growth.
            compressed, _prompt = agent._compress_context(
                [{"role": "user", "content": "m" * 400}], "sys", approx_tokens=100
            )
            assert compressed
            assert agent.session_id == original_sid
            assert agent._last_compaction_in_place is True

class TestSessionCompressEvent:
    """The session:compress event_callback fires after an in-place compaction."""

    def _make_agent(self, session_db, event_callback=None):
        seed_session(session_db, "original-session", "cli")
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
            from run_agent import AIAgent
            agent = AIAgent(
                api_key="test-key",
                base_url="https://openrouter.ai/api/v1",
                model="test/model",
                quiet_mode=True,
                persistence=session_db,
                session_id="original-session",
                skip_context_files=True,
                skip_memory=True,
                event_callback=event_callback,
            )
            return agent

    def _stub_compressor(self):
        compressor = MagicMock()
        compressor.compress.return_value = [
            {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
            {"role": "user", "content": "tail"},
        ]
        compressor.compression_count = 1
        compressor.last_prompt_tokens = 0
        compressor.last_completion_tokens = 0
        compressor._last_summary_error = None
        compressor._last_compress_aborted = False
        return compressor

    def test_event_emitted_on_compression(self):
        events = []
        with tempfile.TemporaryDirectory() as tmpdir:
            db = storage_handle(Path(tmpdir))
            agent = self._make_agent(
                db, event_callback=lambda et, ctx: events.append((et, ctx))
            )
            original_sid = agent.session_id
            agent.context_compressor = self._stub_compressor()

            agent._compress_context(
                [{"role": "user", "content": f"m{i}"} for i in range(10)],
                "sys",
                approx_tokens=10_000,
            )

            compress_events = [e for e in events if e[0] == "session:compress"]
            assert compress_events, f"session:compress not emitted, got {events!r}"
            _, ctx = compress_events[-1]
            assert ctx["session_id"] == agent.session_id == original_sid
            assert ctx["old_session_id"] == ""
            assert ctx["in_place"] is True
            assert ctx["compression_count"] == 1
