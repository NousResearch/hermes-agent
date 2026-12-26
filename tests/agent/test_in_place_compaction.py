"""Tests for in-place context compaction (config: compression.in_place, #38763).

When ``compression.in_place`` is True, ``compress_context()`` rewrites the
message list and rebuilds the system prompt but keeps the SAME ``session_id``:
no ``end_session``, no ``parent_session_id`` child row, no ``name #N`` title
renumber, no flush-cursor reset. This eliminates the session-rotation bug
cluster (#33618 /goal loss, #14238 lost response, #33907 orphans, #45117 search
gaps, #42228 null cwd). When the flag is False (default), rotation behaves
exactly as before.
"""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_read import conversation, session_row, transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle


def _make_agent(session_db, session_id, *, in_place):
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        from run_agent import AIAgent

        agent = AIAgent(
            api_key="test-key",
            base_url="https://openrouter.ai/api/v1",
            model="test/model",
            quiet_mode=True,
            persistence=session_db,
            session_id=session_id,
            skip_context_files=True,
            skip_memory=True,
        )
    agent.compression_in_place = in_place
    # Mock the compressor to return a deterministic shrunk transcript so the
    # test exercises the DB-mutation path, not summarization quality.
    def _fake_compress(messages, current_tokens=None, focus_topic=None, force=False):
        agent.context_compressor._last_compression_made_progress = True  # as a real shrinking compress() does
        return [
            {"role": "user", "content": "[CONTEXT COMPACTION] summary of prior turns"},
            {"role": "assistant", "content": "recent reply"},
        ]

    agent.context_compressor.compress = _fake_compress
    agent.context_compressor._last_compress_aborted = False
    agent.context_compressor._last_summary_error = None
    agent.context_compressor.compression_count = 1
    return agent


def _seed(db, sid, title, n=8):
    seed_session(db, sid, "cli", model="test/model", title=title)
    for i in range(n):
        seed_messages(db, sid, {
            "role": "user" if i % 2 == 0 else "assistant",
            "content": f"msg {i}",
        })


class TestInPlaceCompaction:
    def test_in_place_keeps_same_session_id(self):
        """In-place mode: id unchanged, no child row, no rename, history kept."""
        from agent.conversation_compression import compress_context

        with tempfile.TemporaryDirectory() as tmp:
            db = storage_handle(Path(tmp))
            sid = "20260619_120000_aaaaaa"
            _seed(db, sid, "my-research")
            agent = _make_agent(db, sid, in_place=True)
            agent._last_flushed_db_idx = 5

            messages = [{"role": "user", "content": f"m{i}"} for i in range(8)]
            compressed, _sp = compress_context(
                agent, messages, approx_tokens=100_000, system_message="sys"
            )

            # Identity never moved.
            assert agent.session_id == sid
            # No continuation row forked.
            with raw_holder(db)._read_ctx() as conn:
                child = conn.execute(
                    "SELECT id FROM sessions WHERE parent_session_id = ?", (sid,)
                ).fetchall()
            assert child == []
            # Session not ended; title untouched (no "#2").
            row = session_row(db, sid)
            assert row["end_reason"] is None
            assert row["title"] == "my-research"
            # DURABLE, NON-DESTRUCTIVE compaction (the core invariant, per
            # Teknium's review): the LIVE context is the compacted set, but the
            # pre-compaction turns are PRESERVED on disk (active=0), not deleted
            # — searchable + recoverable under the SAME id. A resume reloads the
            # compacted set so compaction actually shrinks the live session and
            # doesn't immediately re-compact (#38763).
            reloaded = conversation(db, sid)
            assert len(reloaded) == 2
            assert [m.get("content") for m in reloaded] == [
                "[CONTEXT COMPACTION] summary of prior turns",
                "recent reply",
            ]
            assert row["message_count"] == 2  # live (active) count
            # NON-DESTRUCTIVE: the 8 seeded originals survive at active=0
            # alongside the 2 compacted rows — nothing was DELETEd.
            all_rows = transcript_rows(db, sid, TranscriptRead(view=TranscriptView.ALL))
            assert len(all_rows) == 10
            archived = [m for m in all_rows if not m.get("active", 1)]
            assert len(archived) == 8
            # The originals remain FTS-searchable (active=0 is a content-
            # preserving UPDATE; the fts triggers don't key on active).
            with raw_holder(db)._read_ctx() as conn:
                hit = conn.execute(
                    "SELECT 1 FROM messages_fts f JOIN messages m ON m.id = f.rowid "
                    "WHERE m.session_id = ? AND messages_fts MATCH 'msg' AND m.active = 0 "
                    "LIMIT 1",
                    (sid,),
                ).fetchone()
            assert hit is not None
            # Flush identity/cursor reset so next-turn appends diff against the
            # compacted transcript (rebuilds the identity set on next flush).
            assert agent._last_flushed_db_idx == 0
            assert agent._flushed_db_message_ids == set()
            # Rotation-independent in-place signal set for the gateway.
            assert agent._last_compaction_in_place is True
            # Live transcript actually shrank.
            assert len(compressed) == 2


    def test_rotation_still_preflushes(self):
        """Rotation MUST pre-flush so current-turn messages survive in the
        preserved old (parent) session before it is ended (#47202)."""
        from agent.conversation_compression import compress_context

        with tempfile.TemporaryDirectory() as tmp:
            db = storage_handle(Path(tmp))
            _seed(db, "rot_flush", "f")
            agent = _make_agent(db, "rot_flush", in_place=False)
            calls = {"n": 0}
            agent._flush_messages_to_session_db = lambda *a, **k: calls.__setitem__(
                "n", calls["n"] + 1
            )
            compress_context(
                agent, [{"role": "user", "content": "x"}] * 8,
                approx_tokens=100_000, system_message="sys",
            )
            assert calls["n"] == 1


class TestRotationFallbackWhenFlagOff:
    def test_rotation_when_flag_off(self):
        """Rotation is now the OPT-OUT fallback (default flipped to in-place in
        #38763). With in_place=False explicitly set, legacy rotation is
        unchanged — forks a renamed continuation session."""
        from agent.conversation_compression import compress_context

        with tempfile.TemporaryDirectory() as tmp:
            db = storage_handle(Path(tmp))
            sid = "20260619_130000_bbbbbb"
            _seed(db, sid, "my-research")
            agent = _make_agent(db, sid, in_place=False)
            agent._last_flushed_db_idx = 5

            messages = [{"role": "user", "content": f"m{i}"} for i in range(8)]
            compress_context(
                agent, messages, approx_tokens=100_000, system_message="sys"
            )

            # Identity rotated to a fresh id.
            assert agent.session_id != sid
            # Old session ended via compression; continuation forked and
            # carries the SAME name. Compression is an internal detail — the
            # conversation didn't change topic, so it must not be renumbered
            # into "my-research #2" and shown as a separate piece of work.
            assert session_row(db, sid)["end_reason"] == "compression"
            with raw_holder(db)._read_ctx() as conn:
                child = conn.execute(
                    "SELECT id, title FROM sessions WHERE parent_session_id = ?", (sid,)
                ).fetchall()
            assert len(child) == 1
            assert child[0]["title"] == "my-research"
            # The compacted child is persisted atomically at the rotation
            # boundary, so a headless process killed before finalization can
            # still resume it without duplicating the two handoff messages.
            assert agent._last_flushed_db_idx == 2
            assert [m.get("content") for m in conversation(db, agent.session_id)] == [
                "[CONTEXT COMPACTION] summary of prior turns",
                "recent reply",
            ]
            # Rotation mode does NOT set the in-place signal.
            assert getattr(agent, "_last_compaction_in_place", False) is False


class TestInPlaceAntiGrowthGuard:
    """A compression whose result is LARGER than its input must never be
    persisted. In-place compaction commits inside compress_context() via
    archive_and_compact — BEFORE the gateway's rotation-only anti-growth
    guard (#83339) can inspect the result — so the guard must live at the
    commit site and cover the in-place path too. Observed failure: session
    hygiene "compressed" 426 -> 426 msgs, ~379,216 -> ~687,888 tokens and
    durably persisted the growth."""

    def test_in_place_refuses_growing_compression(self):
        from agent.conversation_compression import compress_context

        with tempfile.TemporaryDirectory() as tmp:
            db = storage_handle(Path(tmp))
            sid = "20260619_antigrow"
            _seed(db, sid, "grow")
            agent = _make_agent(db, sid, in_place=True)
            agent._last_flushed_db_idx = 5

            def _growing_compress(messages, current_tokens=None, focus_topic=None, force=False):
                # A "summary" bigger than the entire input transcript.
                return [
                    {"role": "user", "content": "X" * 200_000},
                    {"role": "assistant", "content": "tiny tail"},
                ]

            agent.context_compressor.compress = _growing_compress
            messages = [{"role": "user", "content": f"m{i}"} for i in range(8)]
            compressed, _sp = compress_context(
                agent, messages, approx_tokens=100_000, system_message="sys"
            )

            # Guard refused: the original transcript is returned untouched.
            assert compressed == messages
            # No in-place commit signal — nothing was persisted.
            assert getattr(agent, "_last_compaction_in_place", False) is False
            # Durable state is byte-for-byte the pre-compression live set:
            # nothing archived, nothing inserted.
            reloaded = conversation(db, sid)
            assert [m["content"] for m in reloaded] == [f"msg {i}" for i in range(8)]
            all_rows = transcript_rows(db, sid, TranscriptRead(view=TranscriptView.ALL))
            assert len(all_rows) == 8
            assert not any(not m.get("active", 1) for m in all_rows)
            # Session identity untouched.
            assert agent.session_id == sid
            assert session_row(db, sid)["end_reason"] is None

    @pytest.mark.parametrize("grows, in_place", [(True, True), (True, False), (False, True)])
    def test_prompt_changes_only_when_the_compaction_commits(self, tmp_path, grows, in_place):
        """A refusal must leave the running prompt, tools and stored prompt as they were; a commit
        refreshes the prompt from disk and stores exactly those bytes."""
        from agent.agent_init_session import agent_interface
        from agent.conversation_compression import compress_context
        from tools.memory_tool import MemoryStore

        db = storage_handle(tmp_path)
        sid = "20261222_prompt_admission"
        _seed(db, sid, "prompt-admission")
        agent = _make_agent(db, sid, in_place=in_place)
        agent._memory_store, agent._memory_enabled = MemoryStore(), True
        before = agent._cached_system_prompt = agent._build_system_prompt("sys")
        static, tools = agent._cached_system_prompt_static, agent.tools
        agent_interface(agent).sessions.update_system_prompt(sid, before)
        # Another session saves a fact this one has not loaded.
        other = MemoryStore()
        other.load_from_disk()
        assert other.add("memory", "fact saved elsewhere")["success"]
        if grows:
            agent.context_compressor.compress = lambda *a, **k: [{"role": "user", "content": "X" * 200_000}]

        messages = [{"role": "user", "content": f"m{i} " * 50} for i in range(8)]
        _, returned = compress_context(agent, messages, approx_tokens=100_000, system_message="sys")

        assert agent.session_id == sid
        assert returned == agent._cached_system_prompt == session_row(db, sid)["system_prompt"]
        assert ("fact saved elsewhere" in returned) is not grows
        if grows:
            assert returned is before
            assert agent._cached_system_prompt_static is static
            assert agent.tools is tools

    @pytest.mark.parametrize("force", [False, True])
    @pytest.mark.parametrize("in_place", [True, False])
    def test_unmeasurable_candidate_is_a_failed_attempt(self, tmp_path, in_place, force):
        """An engine row the size estimator cannot read keeps the conversation and arms the cooldown;
        raising instead would end the turn and retry the same summary on the next one."""
        from agent.agent_init_session import agent_interface
        from agent.conversation_compression import compress_context

        db = storage_handle(tmp_path)
        sid = "20261222_malformed_engine"
        _seed(db, sid, "malformed-engine")
        agent = _make_agent(db, sid, in_place=in_place)
        before = agent._cached_system_prompt = agent._build_system_prompt("sys")
        agent_interface(agent).sessions.update_system_prompt(sid, before)
        malformed = [{"role": "user", "content": [{"type": ["text"], "text": "bad part"}]}]
        agent.context_compressor.compress = lambda *a, **k: malformed

        messages = [{"role": "user", "content": f"msg {i}"} for i in range(8)]
        original = [dict(m) for m in messages]
        returned, prompt = compress_context(
            agent, messages, approx_tokens=100_000, system_message="sys", force=force)

        assert returned == original
        assert prompt is agent._cached_system_prompt is before
        assert session_row(db, sid)["system_prompt"] == before
        assert [m["content"] for m in conversation(db, sid)] == [m["content"] for m in original]
        assert agent.session_id == sid
        assert agent.context_compressor.get_active_compression_failure_cooldown()
        assert agent_interface(agent).coordination.get_compression_lock_holder(session_id=sid) is None

    def test_in_place_salvages_near_break_even_growth(self):
        """Fat retained tool output + todo state should be salvaged and committed."""
        from agent.conversation_compression import compress_context
        from agent.model_metadata import estimate_messages_tokens_rough

        with tempfile.TemporaryDirectory() as tmp:
            db = storage_handle(Path(tmp))
            sid = "20260819_salvage"
            _seed(db, sid, "salvage")
            agent = _make_agent(db, sid, in_place=True)
            agent._last_flushed_db_idx = 5

            tool_calls = [
                {"id": call_id, "function": {"name": "terminal", "arguments": "{}"}}
                for call_id in ("c1", "c2", "c3")
            ]
            original = [
                {"role": "user", "content": "do the work"},
                {"role": "assistant", "content": "calling tools", "tool_calls": tool_calls},
                {"role": "tool", "tool_call_id": "c1", "content": "OLD1 " + ("x" * 8000)},
                {"role": "tool", "tool_call_id": "c2", "content": "OLD2 " + ("y" * 8000)},
                {"role": "tool", "tool_call_id": "c3", "content": "keep-me " + ("z" * 100)},
                {"role": "user", "content": "thanks"},
            ]
            grown = [
                {"role": "user", "content": "[CONTEXT COMPACTION] " + ("S" * 200)},
                {"role": "assistant", "content": "calling tools", "tool_calls": tool_calls},
                {"role": "tool", "tool_call_id": "c1", "content": "OLD1 " + ("x" * 8000)},
                {"role": "tool", "tool_call_id": "c2", "content": "OLD2 " + ("y" * 8000)},
                {"role": "tool", "tool_call_id": "c3", "content": "keep-me " + ("z" * 100)},
                {
                    "role": "user",
                    "content": "Current todos:\n- [ ] leftover",
                    "_todo_snapshot_synthetic": True,
                },
            ]
            assert estimate_messages_tokens_rough(grown) > estimate_messages_tokens_rough(original)
            compressor = agent.context_compressor
            compressor.compress = (
                lambda messages, current_tokens=None, focus_topic=None, force=False: grown
            )

            compressed, _sp = compress_context(
                agent, original, approx_tokens=100_000, system_message="sys"
            )

            assert agent._last_compaction_in_place is True
            assert estimate_messages_tokens_rough(compressed) < estimate_messages_tokens_rough(original)
            tool_bodies = [m.get("content") for m in compressed if m.get("role") == "tool"]
            assert any(isinstance(body, str) and body.startswith("keep-me") for body in tool_bodies)
            assert any("cleared to save context space" in (body or "") for body in tool_bodies)
            # Tool stubbing alone got under budget, so the todo snapshot (the
            # only in-transcript todo re-injection) survives the salvage.
            assert any(m.get("_todo_snapshot_synthetic") for m in compressed)


class TestCompactedTurnsStaySearchable:
    """Teknium's review hinges on the pre-compaction transcript staying
    DISCOVERABLE after in-place compaction. Compaction-archived rows
    (active=0, compacted=1) must surface in session_search by default, while
    rewind/undo rows (active=0, compacted=0) must stay hidden. The two share
    the active flag but are distinguished by the compacted flag."""

    def test_compacted_turns_found_by_default_search(self):

        with tempfile.TemporaryDirectory() as tmp:
            db = storage_handle(Path(tmp))
            sid = "20260619_search"
            seed_session(db, sid, "cli", model="test/model")
            for r, c in [
                ("user", "configure the HMAC secret"),
                ("assistant", "set it in config.yaml"),
                ("user", "deploy returns 403"),
                ("assistant", "rotate the HMAC"),
                ("user", "works now"),
                ("assistant", "great"),
            ]:
                seed_messages(db, sid, {"role": r, "content": c})

            before = db.search.search_messages("HMAC", role_filter=["user", "assistant"])
            assert len(before) == 2

            db.messages.compact(
                sid,
                [
                    NewMessage.from_live({"role": "user", "content": "[SUMMARY] earlier setup"}),
                    NewMessage.from_live({"role": "assistant", "content": "ok"}),
                ],
            )

            # The archived originals (active=0, compacted=1) are still found by
            # the DEFAULT search — this is the durability requirement.
            after = db.search.search_messages("HMAC", role_filter=["user", "assistant"])
            assert {hit.message_id for hit in after} == {1, 4}
            # Live context still excludes them.
            assert len(conversation(db, sid)) == 2

    def test_rewound_turns_stay_hidden(self):
        """Rewind/undo (active=0, compacted=0) must NOT leak into default
        search — the distinction the compacted flag preserves."""

        with tempfile.TemporaryDirectory() as tmp:
            db = storage_handle(Path(tmp))
            sid = "20260619_undo"
            seed_session(db, sid, "cli", model="test/model")
            seed_messages(db, sid, {"role": "user", "content": "ZEBRAWORD remember this"},
                          {"role": "assistant", "content": "noted"})
            db.messages.rewind_user_turn(sid, 0)

            assert db.search.search_messages("ZEBRAWORD", role_filter=["user", "assistant"]) == ()
            recovered = db.search.search_messages(
                "ZEBRAWORD", role_filter=["user", "assistant"], include_inactive=True
            )
            assert len(recovered) == 1
