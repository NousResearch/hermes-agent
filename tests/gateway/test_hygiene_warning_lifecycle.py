"""Real hygiene turn admission, durable cooldown and notice sink in three modes."""
import json
import time
from agent.compaction.context_compressor import ContextCompressor
from unittest.mock import MagicMock

import pytest
from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_session
from tests.gateway.test_session_hygiene import (  # the autouse fixture closes the runner's handles
    _close_storage_handles,
    _make_cooldown_runner,
)


def _aborted_compressor(error: str) -> ContextCompressor:
    """The built-in compressor after a summary failure aborted its attempt (nothing dropped)."""
    compressor = ContextCompressor(model="gpt-4o", config_context_length=128_000, quiet_mode=True)
    compressor._last_compress_aborted, compressor._last_summary_error = True, error
    return compressor


@pytest.mark.asyncio
@pytest.mark.parametrize("setting", [None, False, True])
async def test_aborted_hygiene_retains_cooldown_across_restart_and_final_result(tmp_path, monkeypatch, caplog, setting):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(tmp_path / "managed"))
    sid = "hygiene-policy"
    calls = []
    recovering = False
    class CompressorAgent:
        def __init__(self, **kwargs):
            self.session_id = kwargs["session_id"]
            self._session_db = kwargs.get("persistence")
            self._last_compaction_in_place = False
            self.context_compressor = _aborted_compressor("fixture auxiliary failure")
            self.shutdown_memory_provider = MagicMock()
            self.close = MagicMock()
        def _compress_context(self, messages, *args, **kwargs):
            calls.append(list(messages))
            if recovering:
                compacted = [{"role": "user", "content": "retained summary"}]
                self._session_db.messages.compact(self.session_id, [NewMessage.from_live(m) for m in compacted])
                self._session_db.messages.clear_compression_cooldown(self.session_id)
                self._last_compaction_in_place = True
                self.context_compressor._last_compress_aborted = False
                self.context_compressor._last_aux_model_failure_model = "fixture-aux"
                self.context_compressor._last_aux_model_failure_error = "fixture auxiliary failure"
                return compacted, None
            return messages, None
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, sid, "telegram")
        for iteration in range(2):
            runner, adapter, event = _make_cooldown_runner(monkeypatch, tmp_path, CompressorAgent, db, sid)
            cfg = {"compression": {"enabled": True, "hygiene_failure_cooldown_seconds": 300}}
            if setting is not None:
                cfg["display"] = {"suppress_warning_notifications": setting}
            (tmp_path / "config.yaml").write_text(json.dumps(cfg))
            assert await runner._handle_message(event) == "ok"
            assert runner._run_agent.await_count == 1
            warnings = [sent for sent in adapter.sent if "Shortening the conversation history failed" in sent["content"]]
            assert len(warnings) == (1 if iteration == 0 and setting is not True else 0)
            assert len(calls) == 1  # fresh runner still obeys persisted cooldown
            now = time.time()
            cooldown = db.messages.read_compression_cooldown(sid, now)
            assert cooldown and cooldown.until - now > 0
            runner.session_store.rewrite_transcript.assert_not_called()
        # Let the durable cooldown expire, then exercise actual gateway adoption
        # of a committed fallback summary (provider compression is the fake edge).
        recovering = True
        db.messages.clear_compression_cooldown(sid)
        runner, adapter, event = _make_cooldown_runner(monkeypatch, tmp_path, CompressorAgent, db, sid)
        (tmp_path / "config.yaml").write_text(json.dumps(cfg))
        assert await runner._handle_message(event) == "ok"
        assert len(calls) == 2
        assert db.messages.read_compression_cooldown(sid, time.time()) is None
        assert all(state.persistent.hygiene_failure_streak == 0 for state in runner._sessions.values())
        warnings = [sent for sent in adapter.sent if "Configured compression model" in sent["content"]]
        assert len(warnings) == (0 if setting is True else 1)
        assert transcript_rows(db, sid)[-1]["content"] == "retained summary"
        runner.session_store.rewrite_transcript.assert_not_called()
    finally:
        db.close()
