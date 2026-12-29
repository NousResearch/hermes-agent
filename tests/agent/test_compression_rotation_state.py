"""Compaction-boundary state hardening (compaction runs in place, same session id).

  * A failed atomic commit leaves the live session and the caller's list
    untouched, even when a plugin compressor mutated the list in place.
  * #27633 — the compaction-boundary ``on_session_start`` notification forwards
    the ``platform`` kwarg, so context-engine plugins don't see ``source=unknown``
    for every message after the boundary.
  * Flushes after a compaction don't duplicate rows; fallback streaks, cooldowns
    and todo snapshots survive the boundary.

These tests drive the real ``compress_context`` path against a real store.
"""

from __future__ import annotations

import copy
import os
import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from agent.compaction.context_compressor import ContextCompressor, _DB_PERSISTED_MARKER
from agent.compaction.conversation_compression import CompressionCommitFence
from agent.context_engine import ContextEngine
from agent.message_metadata import DB_ROW_SNAPSHOT
from persistence.conversation.messages import ConversationRequest, TranscriptView
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_read import conversation, session_row, transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
import itertools


def _build_agent_with_db(db, session_id: str, platform: str = "telegram"):
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            platform=platform,
            quiet_mode=True,
            persistence=db,
            session_id=session_id,
            skip_context_files=True,
            skip_memory=True,
        )

    # A context engine: the boundary hook is only offered to ContextEngine instances.
    compressor = MagicMock(spec=ContextEngine)
    compressor.compress.return_value = [
        {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
        {"role": "user", "content": "tail"},
    ]
    compressor.compression_count = 1
    compressor.last_prompt_tokens = 0
    compressor.last_completion_tokens = 0
    compressor._last_summary_error = None
    compressor._last_compress_aborted = False
    compressor._last_summary_auth_failure = False
    compressor._last_aux_model_failure_model = None
    compressor._last_aux_model_failure_error = None
    agent.context_compressor = compressor
    return agent


def _msgs(n=20):
    return [{"role": "user", "content": f"m{i}"} for i in range(n)]


def _count_rows(rows, *, content: Any = None, role: str | None = None):
    return sum(
        1
        for row in rows
        if (content is None or row.get("content") == content)
        and (role is None or row.get("role") == role)
    )


def _bound_context_compressor(db, session_id: str) -> ContextCompressor:
    with patch(
        "agent.compaction.context_compressor.get_model_context_length",
        return_value=100_000,
    ):
        compressor = ContextCompressor(
            model="test/model",
            threshold_percent=0.85,
            protect_first_n=2,
            protect_last_n=2,
            quiet_mode=True,
        )
    compressor.bind_session_state(db, session_id, persistence=db)
    return compressor


@pytest.fixture
def refresh_state_db(tmp_path: Path):
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        yield db
    finally:
        db.close()


class TestCommitFailureRollsBack:
    def test_failed_in_place_commit_restores_the_callers_list(self, tmp_path: Path):
        db = storage_handle(tmp_path)
        parent = "PARENT_COMMIT_FAILURE"
        seed_session(db, parent, "cli")
        agent = _build_agent_with_db(db, parent)

        # An atomic commit failure must leave the live session and caller's
        # original list untouched even when a plugin compressor mutates in place.
        original = _msgs()

        def _mutating_compress(live_messages, **_kwargs):
            live_messages[:] = [
                {"role": "user", "content": "mutated compacted snapshot"}
            ]
            return live_messages

        agent.context_compressor.compress.side_effect = _mutating_compress

        def _boom(*a, **k):
            raise RuntimeError("simulated atomic compaction failure")

        with patch.object(db.messages, "compact", side_effect=_boom) as compact:
            returned, _system_prompt = agent._compress_context(
                original, "sys", approx_tokens=120_000
            )

        assert agent.session_id == parent
        assert [(m["role"], m["content"]) for m in returned] == [
            (m["role"], m["content"]) for m in _msgs()
        ]
        assert returned is original
        compact.assert_called_once()
        parent_row = session_row(db, parent)
        assert parent_row is not None
        assert parent_row["ended_at"] is None


class TestFlushDedupAfterCompaction:
    def test_mid_tool_loop_rows_do_not_duplicate_after_failed_parent_flush(
        self, tmp_path: Path
    ):
        db = storage_handle(tmp_path)
        parent = "PARENT_ROT_TOOL_LOOP"
        seed_session(db, parent, "cli")
        seed_messages(db, parent, {"role": "user", "content": "persisted question"},
                      {"role": "assistant", "content": "persisted answer"})

        loaded = conversation(db, parent)
        assistant_turn = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                }
            ],
        }
        tool_turn = {
            "role": "tool",
            "tool_call_id": "call-1",
            "content": "tool result",
        }
        messages = [
            *loaded,
            {"role": "user", "content": "live tool question"},
            assistant_turn,
            tool_turn,
        ]

        agent = _build_agent_with_db(db, parent)
        agent._persist_user_message_idx = len(loaded)
        agent.context_compressor.compress.return_value = [
            copy.deepcopy(assistant_turn),
            copy.deepcopy(tool_turn),
        ]

        with patch.object(
            agent,
            "_flush_messages_to_session_db",
            side_effect=RuntimeError("simulated parent flush failure"),
        ):
            _returned, _ = agent._compress_context(
                messages, "sys", approx_tokens=120_000
            )

        agent._flush_messages_to_session_db(messages, conversation_history=loaded)

        rows_after = conversation(
            db, agent.session_id, ConversationRequest(view=TranscriptView.ALL)
        )
        assert _count_rows(
            rows_after, content="live tool question", role="user"
        ) == 1
        assert _count_rows(rows_after, content="tool result", role="tool") == 1


    def test_timestampless_duplicate_content_rows_are_all_stamped(
        self, tmp_path: Path
    ):
        db = storage_handle(tmp_path)
        parent = "PARENT_ROT_DUPLICATE_CONTENT"
        seed_session(db, parent, "cli")
        seed_messages(db, parent, {"role": "user", "content": "persisted question"},
                      {"role": "assistant", "content": "persisted answer"})

        loaded = conversation(db, parent)
        assistant_turn = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                }
            ],
        }
        tool_turn = {
            "role": "tool",
            "tool_call_id": "call-1",
            "content": "tool result",
        }
        messages = [
            *loaded,
            {"role": "user", "content": "live tool question"},
            assistant_turn,
            copy.deepcopy(assistant_turn),
            tool_turn,
            copy.deepcopy(tool_turn),
        ]

        agent = _build_agent_with_db(db, parent)
        agent._persist_user_message_idx = len(loaded)
        agent.context_compressor.compress.return_value = [
            copy.deepcopy(assistant_turn),
            copy.deepcopy(tool_turn),
        ]

        real_flush = agent._flush_messages_to_session_db
        with patch.object(
            agent,
            "_flush_messages_to_session_db",
            side_effect=RuntimeError("simulated parent flush failure"),
        ):
            _returned, _ = agent._compress_context(
                messages,
                "sys",
                approx_tokens=120_000,
                commit_fence=CompressionCommitFence(),
            )

        real_flush(messages, conversation_history=loaded)

        rows_after = conversation(
            db, agent.session_id, ConversationRequest(view=TranscriptView.ALL)
        )
        assert _count_rows(
            rows_after, content="live tool question", role="user"
        ) == 1
        assert _count_rows(rows_after, content="", role="assistant") == 1
        assert _count_rows(rows_after, content="tool result", role="tool") == 1

    def test_compaction_stamps_diverged_session_messages_entry_only_when_it_matches(
        self, tmp_path: Path
    ):
        db = storage_handle(tmp_path)
        parent = "PARENT_ROT_SESSION_MESSAGES_DIVERGE"
        seed_session(db, parent, "cli")
        seed_messages(db, parent, {"role": "user", "content": "persisted question"},
                      {"role": "assistant", "content": "persisted answer"})

        loaded = conversation(db, parent)
        messages = [*loaded, {"role": "user", "content": "live question"}]

        agent = _build_agent_with_db(db, parent)
        agent._persist_user_message_idx = len(messages) - 1
        agent._session_messages = [
            *loaded,
            {"role": "user", "content": "different live question"},
        ]
        agent.context_compressor.compress.return_value = [
            {"role": "assistant", "content": "[CONTEXT COMPACTION] summary"},
        ]

        _returned, _ = agent._compress_context(messages, "sys", approx_tokens=120_000)
        agent._flush_messages_to_session_db(messages, conversation_history=loaded)

        rows_after = conversation(
            db, agent.session_id, ConversationRequest(view=TranscriptView.ALL)
        )
        assert _count_rows(rows_after, content="live question", role="user") == 1
        assert _DB_PERSISTED_MARKER in messages[-1]
        assert _DB_PERSISTED_MARKER not in agent._session_messages[-1]


class TestPlatformForwardedAtBoundary:
    def test_on_session_start_receives_platform(self, tmp_path: Path):
        db = storage_handle(tmp_path)
        parent = "PARENT_PLATFORM_ROT"
        seed_session(db, parent, "telegram")
        agent = _build_agent_with_db(db, parent, platform="telegram")

        agent._compress_context(_msgs(), "sys", approx_tokens=120_000)

        # The boundary notify must forward the platform so context-engine
        # plugins don't fall back to source=unknown (#27633).
        calls = [c for c in agent.context_compressor.on_session_start.call_args_list]
        assert calls, "on_session_start was not called at the boundary"
        kwargs = calls[-1].kwargs
        assert kwargs.get("platform") == "telegram"
        assert kwargs.get("boundary_reason") == "compression"


class TestFallbackStreakFollowsCompactionBoundary:
    def test_fallback_boundary_persists_on_child_session(self, tmp_path: Path):
        db = storage_handle(tmp_path)
        parent = "PARENT_FALLBACK_ROT"
        seed_session(db, parent, "telegram")
        with patch(
            "agent.compaction.context_compressor.get_model_context_length",
            return_value=100_000,
        ):
            compressor = ContextCompressor(
                model="test/model",
                threshold_percent=0.85,
                protect_first_n=2,
                protect_last_n=2,
                quiet_mode=True,
            )
        compressor.bind_session_state(db, parent, persistence=db)

        # A fallback streak must survive the session-id rotation itself. The
        # boundary then records the just-completed fallback on the child row.
        compressor.record_completed_compaction(used_fallback=True)
        assert db.lineage.compression_fallback_streak(parent) == 1
        seed_session(
            db,
            "CHILD_FALLBACK_ROT",
            "telegram",
            parent_session_id=parent,
        )
        compressor.on_session_start(
            "CHILD_FALLBACK_ROT",
            session_db=db,
            persistence=db,
            boundary_reason="compression",
            old_session_id=parent,
        )
        assert compressor._fallback_compression_streak == 1

        compressor.record_completed_compaction(used_fallback=True)
        assert compressor._fallback_compression_streak == 2
        assert db.lineage.compression_fallback_streak("CHILD_FALLBACK_ROT") == 2

        resumed = ContextCompressor(
            model="test/model",
            threshold_percent=0.85,
            protect_first_n=2,
            protect_last_n=2,
            quiet_mode=True,
        )
        resumed.bind_session_state(db, "CHILD_FALLBACK_ROT", persistence=db)
        assert resumed._fallback_compression_streak == 2

    def test_real_compaction_records_fallback_after_lifecycle_rebind(self, tmp_path: Path):
        db = storage_handle(tmp_path)
        parent = "PARENT_REAL_FALLBACK_ROT"
        seed_session(db, parent, "telegram")
        agent = _build_agent_with_db(db, parent, platform="telegram")

        with patch(
            "agent.compaction.context_compressor.get_model_context_length",
            return_value=100_000,
        ):
            compressor = ContextCompressor(
                model="test/model",
                threshold_percent=0.85,
                protect_first_n=2,
                protect_last_n=2,
                quiet_mode=True,
            )
        compressor.bind_session_state(db, parent, persistence=db)
        compressed = [
            {"role": "user", "content": "[CONTEXT COMPACTION] fallback"},
            {"role": "assistant", "content": "tail"},
        ]

        def _fallback_compress(*_args, **_kwargs):
            compressor._last_summary_error = "empty summary"
            compressor._last_summary_fallback_used = True
            compressor._last_compression_made_progress = True
            return compressed

        with patch.object(
            compressor,
            "compress",
            side_effect=_fallback_compress,
        ):
            compressor.compression_count = 1
            agent.context_compressor = compressor
            agent._compress_context(_msgs(), "sys", approx_tokens=120_000)

        # In place: the boundary rebinds the compressor to the same session id.
        assert agent.session_id == parent
        assert compressor._fallback_compression_streak == 1
        assert db.lineage.compression_fallback_streak(parent) == 1


class TestAutomaticCompressionStateRefreshAfterLock:
    def test_prebound_agent_drops_stale_cooldown_before_initial_gate(
        self,
        refresh_state_db,
    ):
        db = refresh_state_db
        session_id = "CLEARED_COMPRESSION_COOLDOWN"
        seed_session(db, session_id, "telegram")
        db.messages.record_compression_cooldown(
            session_id,
            time.time() + 60,
            "rate limited",
        )
        agent = _build_agent_with_db(db, session_id, platform="telegram")
        compressor = _bound_context_compressor(db, session_id)
        assert compressor.get_active_compression_failure_cooldown() is not None

        # A successful forced retry on another agent clears the durable row.
        # This prebound compressor must not keep honoring its stale local timer.
        db.messages.clear_compression_cooldown(session_id)
        agent.context_compressor = compressor
        agent._compression_feasibility_checked = True
        messages = _msgs()

        with patch.object(compressor, "compress", return_value=messages) as compress:
            returned, _ = agent._compress_context(
                messages,
                "sys",
                approx_tokens=120_000,
            )

        assert returned is messages
        assert compressor.get_active_compression_failure_cooldown() is None
        compress.assert_called_once()
        assert db.coordination.get_compression_lock_holder(session_id=session_id) is None



class TestGateLevelGuardRefresh:
    """The pre-gate uses the measured ineffective count, not summary type."""

    def test_durable_fallback_streak_does_not_block_should_compress(
        self,
        refresh_state_db,
    ):
        db = refresh_state_db
        session_id = "GATE_LEVEL_STREAK_CLEAR"
        seed_session(db, session_id, "telegram")
        db.lineage.set_compression_fallback_streak(session_id, 2)
        compressor = _bound_context_compressor(db, session_id)
        assert compressor._fallback_compression_streak == 2

        # A previous run's fallback streak is diagnostic, so it never blocks.
        assert compressor.should_compress(10**9) is True



class TestCooldownPersistFailureIsNotAClearedRow:
    def test_refresh_keeps_local_cooldown_when_persist_failed(
        self,
        refresh_state_db,
    ):
        """An empty durable row is not evidence of a clear when OUR write failed.

        _record_compression_failure_cooldown sets the local timer first and
        persists best-effort. If that persist failed, a later refresh=True
        finding no DB row must keep the local cooldown (otherwise the #11529
        thrash guard silently re-opens), until it expires or a successful
        DB round-trip supersedes it.
        """
        db = refresh_state_db
        session_id = "PERSIST_FAILED_COOLDOWN"
        seed_session(db, session_id, "telegram")
        compressor = _bound_context_compressor(db, session_id)

        with patch.object(
            db.messages,
            "record_compression_cooldown",
            side_effect=Exception("disk full"),
        ):
            compressor._record_compression_failure_cooldown(60, "rate limited")
        assert compressor._cooldown_persist_failed is True

        state = compressor.get_active_compression_failure_cooldown(refresh=True)
        assert state is not None
        assert compressor._summary_failure_cooldown_until > 0
        assert compressor._automatic_compression_blocked() is True

        # Once a durable round-trip succeeds, the DB is authoritative again.
        compressor._record_compression_failure_cooldown(30, "retry later")
        assert compressor._cooldown_persist_failed is False
        db.messages.clear_compression_cooldown(session_id)
        assert compressor.get_active_compression_failure_cooldown(refresh=True) is None
        assert compressor._summary_failure_cooldown_until == 0.0

    def test_ineffective_count_block_honors_durable_clear_by_another_agent(
        self,
        refresh_state_db,
    ):
        """The ineffective-strike counter is durable (#54923): a block owed to
        it must re-read the DB so another agent's clear (a real usage reading
        that dipped below the threshold) unblocks this compressor too."""
        db = refresh_state_db
        session_id = "INEFFECTIVE_DURABLE_BLOCK"
        seed_session(db, session_id, "telegram")
        db.lineage.set_compression_ineffective_count(session_id, 2)
        compressor = _bound_context_compressor(db, session_id)
        assert compressor._ineffective_compression_count == 2

        assert compressor._automatic_compression_blocked() is True

        # Another agent's real prompt reading dipped below the threshold and
        # zeroed the durable counter.
        db.lineage.set_compression_ineffective_count(session_id, 0)

        assert compressor._automatic_compression_blocked() is False
        assert compressor._ineffective_compression_count == 0


class TestTodoSnapshotMergedNotDuplicated:
    """Todo snapshots preserve tail content without duplicate user turns."""

    def test_snapshot_merges_into_trailing_user(self, tmp_path: Path):
        db = storage_handle(tmp_path)
        parent = "PARENT_TODO_MERGE"
        seed_session(db, parent, "cli")
        agent = _build_agent_with_db(db, parent, platform="cli")

        agent.context_compressor.compress.return_value = [
            {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
            {"role": "assistant", "content": "acknowledged"},
            {"role": "user", "content": "tail"},
        ]
        agent._todo_store._todos = [
            {"id": "t1", "content": "task A", "status": "pending"}
        ]
        agent._todo_store.format_for_injection = (
            lambda: "## Current Tasks\n- [ ] task A"
        )

        compressed, _ = agent._compress_context(
            _msgs(), "sys", approx_tokens=120_000
        )

        assert len(compressed) == 3
        tail = compressed[-1]
        assert tail["role"] == "user"
        assert "tail" in tail["content"]
        assert "task A" in tail["content"]
        assert not any(
            previous.get("role") == current.get("role") == "user"
            for previous, current in itertools.pairwise(compressed)
        )




    def test_multimodal_snapshot_merge_is_persisted_in_place(self, tmp_path: Path):
        db = storage_handle(tmp_path)
        parent = "PARENT_TODO_MULTIMODAL_INPLACE"
        seed_session(db, parent, "cli")
        agent = _build_agent_with_db(db, parent, platform="cli")

        original_parts = [
            {"type": "text", "text": "last user msg"},
            {
                "type": "image_url",
                "image_url": {"url": "https://example.com/context.png"},
            },
        ]
        agent.context_compressor.compress.return_value = None

        def _keep_last_reply(messages, **_kwargs):
            # Conforming-engine shape (#118900): the retained tail assistant
            # row is the transcript's own last reply, kept verbatim — the
            # commit guard reinserts a dropped last reply, so a stub that
            # invents a new tail row would (correctly) come back with the
            # original alongside it.
            return [
                {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
                {"role": "assistant", "content": messages[-1]["content"]},
                {"role": "user", "content": list(original_parts)},
            ]

        agent.context_compressor.compress.side_effect = _keep_last_reply
        agent._todo_store._todos = [
            {"id": "t1", "content": "inspect image", "status": "in_progress"}
        ]
        agent._todo_store.format_for_injection = (
            lambda: "## Current Tasks\n- [ ] inspect image"
        )

        # Input transcript must be large enough that the fake compressor's
        # output is a genuine shrink — the no-growth commit guard refuses
        # to persist a compression that grows the transcript.
        input_msgs = [
            {
                "role": "user" if i % 2 == 0 else "assistant",
                "content": f"m{i} " + "x" * 400,
            }
            for i in range(20)
        ]
        compressed, _ = agent._compress_context(
            input_msgs, "sys", approx_tokens=120_000
        )

        assert len(compressed) == 3
        tail = compressed[-1]
        assert tail["role"] == "user"
        assert isinstance(tail["content"], list)
        assert tail["content"][: len(original_parts)] == original_parts
        assert any(
            isinstance(part, dict) and "inspect image" in (part.get("text") or "")
            for part in tail["content"]
        )
        assert not any(
            previous.get("role") == current.get("role") == "user"
            for previous, current in itertools.pairwise(compressed)
        )

        db_msgs = transcript_rows(db, agent.session_id)
        persisted_tail = db_msgs[-1]
        assert persisted_tail["role"] == "user"
        assert persisted_tail["content"][: len(original_parts)] == original_parts
        assert any(
            isinstance(part, dict) and "inspect image" in (part.get("text") or "")
            for part in persisted_tail["content"]
        )
        assert not any(
            previous.get("role") == current.get("role") == "user"
            for previous, current in itertools.pairwise(db_msgs)
        )


class TestTodoSnapshotScaffoldingTails:
    """Scaffolding tails must never absorb the todo snapshot (#69292)."""

    @staticmethod
    def _agent_with_todo(db, session_id: str, tail: dict):
        seed_session(db, session_id, "cli")
        agent = _build_agent_with_db(db, session_id, platform="cli")
        agent.context_compressor.compress.return_value = [
            {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
            {"role": "assistant", "content": "acknowledged"},
            tail,
        ]
        agent._todo_store.write(
            [{"id": "t1", "content": "task A", "status": "pending"}]
        )
        return agent




    def test_previously_merged_snapshot_is_stripped_before_reinjection(
        self, tmp_path: Path
    ):
        from tools.todo_tool import TODO_INJECTION_HEADER

        previously_merged = (
            "please fix the login bug\n\n"
            f"{TODO_INJECTION_HEADER}\n- [ ] t0. old finished task (pending)"
        )
        db = storage_handle(tmp_path)
        agent = self._agent_with_todo(
            db,
            "PARENT_TODO_RESTRIP",
            {
                "role": "user",
                "content": previously_merged,
                "api_content": "stale wire copy containing the old task",
            },
        )

        compressed, _ = agent._compress_context(
            _msgs(), "sys", approx_tokens=120_000
        )

        tail = compressed[-1]
        assert tail["role"] == "user"
        assert "please fix the login bug" in tail["content"]
        assert "task A" in tail["content"]
        assert "old finished task" not in tail["content"]
        assert tail["content"].count(TODO_INJECTION_HEADER) == 1
        assert "api_content" not in tail
        assert not any(
            previous.get("role") == current.get("role") == "user"
            for previous, current in itertools.pairwise(compressed)
        )

    def test_empty_todo_store_injects_nothing(self, tmp_path: Path):
        from tools.todo_tool import TODO_INJECTION_HEADER

        db = storage_handle(tmp_path)
        session_id = "PARENT_TODO_EMPTY"
        seed_session(db, session_id, "cli")
        agent = _build_agent_with_db(db, session_id, platform="cli")
        expected = [
            {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
            {"role": "assistant", "content": "acknowledged"},
            {"role": "user", "content": "tail"},
        ]
        agent.context_compressor.compress.return_value = [
            dict(message) for message in expected
        ]
        agent._todo_store.write(
            [{"id": "t1", "content": "done thing", "status": "completed"}]
        )

        compressed, _ = agent._compress_context(
            _msgs(), "sys", approx_tokens=120_000
        )

        assert [
            {
                k: v
                for k, v in m.items()
                if k not in {"_row_id", "timestamp", "message_uid", _DB_PERSISTED_MARKER, DB_ROW_SNAPSHOT}
            }
            for m in compressed
        ] == expected
        # The compaction commit stamps each stored row's digest, so a re-flush takes the versioned path.
        assert all(isinstance(m.get(DB_ROW_SNAPSHOT), str) for m in compressed)
        assert not any(
            TODO_INJECTION_HEADER in str(message.get("content") or "")
            for message in compressed
        )

    def test_empty_todo_store_removes_previous_compaction_snapshot(
        self, tmp_path: Path
    ):
        """Completed items make the store authoritative and clear old work."""
        from tools.todo_tool import TODO_INJECTION_HEADER

        db = storage_handle(tmp_path)
        session_id = "PARENT_TODO_CLEARED"
        seed_session(db, session_id, "cli")
        agent = _build_agent_with_db(db, session_id, platform="cli")
        stale_task = "- [ ] stale-task. This task was already cleared"
        agent.context_compressor.compress.return_value = [
            {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
            {"role": "assistant", "content": "acknowledged"},
            {
                "role": "user",
                "content": (
                    "Keep this user context.\n\n"
                    f"{TODO_INJECTION_HEADER}\n{stale_task}"
                ),
                "api_content": "stale wire copy containing the old snapshot",
            },
        ]
        agent._todo_store.write(
            [{"id": "done", "content": "done thing", "status": "completed"}]
        )

        compressed, _ = agent._compress_context(
            _msgs(), "sys", approx_tokens=120_000
        )

        combined = "\n".join(str(m.get("content") or "") for m in compressed)
        assert "Keep this user context." in combined
        assert TODO_INJECTION_HEADER not in combined
        assert stale_task not in combined
        retained = next(
            message
            for message in compressed
            if "Keep this user context." in str(message.get("content") or "")
        )
        assert "api_content" not in retained

    def test_cancelled_only_store_is_authoritative(self, tmp_path: Path):
        """Cancelled work retires the old snapshot just like completed work."""
        from tools.todo_tool import TODO_INJECTION_HEADER

        db = storage_handle(tmp_path)
        session_id = "PARENT_TODO_CANCELLED"
        seed_session(db, session_id, "cli")
        agent = _build_agent_with_db(db, session_id, platform="cli")
        agent.context_compressor.compress.return_value = [
            {"role": "user", "content": "Keep the request"},
            {"role": "assistant", "content": "acknowledged"},
            {
                "role": "user",
                "content": f"{TODO_INJECTION_HEADER}\n- [ ] obsolete task",
                "_todo_snapshot_synthetic": True,
            },
        ]
        agent._todo_store.write(
            [{"id": "nope", "content": "obsolete task", "status": "cancelled"}]
        )

        compressed, _ = agent._compress_context(
            _msgs(), "sys", approx_tokens=120_000
        )

        assert [message.get("role") for message in compressed] == [
            "user",
            "assistant",
        ]
        assert all(
            TODO_INJECTION_HEADER not in str(message.get("content") or "")
            for message in compressed
        )

    def test_structured_snapshot_only_tail_is_removed(self, tmp_path: Path):
        """A flagged list row is removable only when no other part remains."""
        from tools.todo_tool import TODO_INJECTION_HEADER

        db = storage_handle(tmp_path)
        session_id = "PARENT_TODO_STRUCTURED_ONLY"
        seed_session(db, session_id, "cli")
        agent = _build_agent_with_db(db, session_id, platform="cli")
        agent.context_compressor.compress.return_value = [
            {"role": "user", "content": "Keep the request"},
            {"role": "assistant", "content": "acknowledged"},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": f"{TODO_INJECTION_HEADER}\n- [ ] stale task",
                    }
                ],
                "_todo_snapshot_synthetic": True,
            },
        ]
        agent._todo_store.write(
            [{"id": "done", "content": "stale task", "status": "completed"}]
        )

        compressed, _ = agent._compress_context(
            _msgs(), "sys", approx_tokens=120_000
        )

        assert [message.get("role") for message in compressed] == [
            "user",
            "assistant",
        ]

    def test_non_tail_snapshot_deletion_repairs_assistant_alternation(
        self, tmp_path: Path
    ):
        from tools.todo_tool import TODO_INJECTION_HEADER

        db = storage_handle(tmp_path)
        session_id = "PARENT_TODO_MIDDLE"
        seed_session(db, session_id, "cli")
        agent = _build_agent_with_db(db, session_id, platform="cli")
        agent.context_compressor.compress.return_value = [
            {"role": "user", "content": "Keep the request"},
            {
                "role": "assistant",
                "content": "before snapshot",
                "api_content": "stale assistant wire copy",
            },
            {
                "role": "user",
                "content": f"{TODO_INJECTION_HEADER}\n- [ ] stale task",
                "_todo_snapshot_synthetic": True,
            },
            {"role": "assistant", "content": "after snapshot"},
            {"role": "user", "content": "new request"},
        ]
        agent._todo_store.write(
            [{"id": "done", "content": "stale task", "status": "completed"}]
        )

        compressed, _ = agent._compress_context(
            _msgs(), "sys", approx_tokens=120_000
        )

        assert [message.get("role") for message in compressed] == [
            "user",
            "assistant",
            "user",
        ]
        repaired = compressed[1]
        assert "before snapshot" in repaired["content"]
        assert "after snapshot" in repaired["content"]
        assert "api_content" not in repaired
        assert not any(
            previous.get("role") == current.get("role")
            for previous, current in itertools.pairwise(compressed)
        )

    def test_multimodal_content_survives_and_synthetic_provenance_clears(
        self, tmp_path: Path
    ):
        from tools.todo_tool import TODO_INJECTION_HEADER

        db = storage_handle(tmp_path)
        session_id = "PARENT_TODO_MULTIMODAL_RETIRE"
        seed_session(db, session_id, "cli")
        agent = _build_agent_with_db(db, session_id, platform="cli")
        surviving_parts = [
            {"type": "text", "text": "Keep this caption"},
            {
                "type": "image_url",
                "image_url": {"url": "https://example.com/context.png"},
            },
            {"type": "input_audio", "input_audio": {"data": "audio-data"}},
        ]
        agent.context_compressor.compress.return_value = [
            {"role": "user", "content": "summary"},
            {"role": "assistant", "content": "acknowledged"},
            {
                "role": "user",
                "content": surviving_parts
                + [
                    {
                        "type": "text",
                        "text": f"{TODO_INJECTION_HEADER}\n- [ ] stale task",
                    }
                ],
                "api_content": "stale wire copy containing the snapshot",
                "_todo_snapshot_synthetic": True,
                "unrelated_metadata": "keep-me",
            },
        ]
        agent._todo_store.write(
            [{"id": "done", "content": "stale task", "status": "completed"}]
        )

        input_msgs = [
            {
                "role": "user" if index % 2 == 0 else "assistant",
                "content": f"message {index} " + "x" * 1000,
            }
            for index in range(40)
        ]
        compressed, _ = agent._compress_context(
            input_msgs, "sys", approx_tokens=120_000
        )

        retained = next(
            message for message in compressed if isinstance(message.get("content"), list)
        )
        assert retained["content"] == surviving_parts
        assert retained["unrelated_metadata"] == "keep-me"
        assert "api_content" not in retained
        assert "_todo_snapshot_synthetic" not in retained

    def test_unhydrated_empty_todo_store_preserves_pending_snapshot(
        self, tmp_path: Path
    ):
        """A fresh empty store must not erase pending work retained by compression."""
        from tools.todo_tool import TODO_INJECTION_HEADER

        db = storage_handle(tmp_path)
        session_id = "PARENT_TODO_UNHYDRATED"
        seed_session(db, session_id, "telegram")
        agent = _build_agent_with_db(db, session_id, platform="telegram")
        pending_task = "- [ ] pending-task. Continue after the next compaction"
        agent.context_compressor.compress.return_value = [
            {"role": "user", "content": "[CONTEXT COMPACTION] summary"},
            {"role": "assistant", "content": "acknowledged"},
            {
                "role": "user",
                "content": f"{TODO_INJECTION_HEADER}\n{pending_task}",
                "_todo_snapshot_synthetic": True,
            },
        ]

        compressed, _ = agent._compress_context(
            _msgs(), "sys", approx_tokens=120_000
        )

        combined = "\n".join(str(m.get("content") or "") for m in compressed)
        assert TODO_INJECTION_HEADER in combined
        assert pending_task in combined
