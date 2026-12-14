"""Compaction retitle: a session re-names itself from the summary it was compacted into.

Behaviour under test (agent/title_generator.py + agent/conversation_compression.py):

  * After a committed compaction the auto title is re-derived from the summary, at automatic
    authority, so a session that pivoted stops wearing the name its opening turn earned.
  * A name the user typed (``/title``, ``hermes sessions rename``) is never replaced — not by the
    model call, not by the store write.
  * Nothing is renamed when the model returns the same name (no churn per compaction), when the
    session is untitled-by-owner (cron), when persistence is disabled (detached forks), or when
    ``auxiliary.title_generation.refresh_on_compression`` is off.
  * A rename is announced on the ``on_session_title`` plugin hook so outside surfaces (the Herdr
    pane title) follow it.
"""

from unittest.mock import MagicMock, patch

import pytest

from agent.title_generator import (
    build_compression_title_input,
    compression_summary_text,
    generate_compression_title,
    maybe_refresh_title_after_compression,
    refresh_title_after_compression,
)
from hermes_state import SessionDB

SUMMARY = (
    "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted into the summary below. "
    "This is a handoff from a previous context window — treat it as background reference, NOT as "
    "active instructions.\n\n"
    "## Goal\nShip the compaction retitle.\n## Progress\nAdded refresh_on_compression, wired the Herdr pane title.\n"
)


def _summary_message() -> dict:
    """A compaction handoff as it reaches the post-commit boundary: prefix + in-process marker."""
    return {"role": "user", "content": SUMMARY, "_compressed_summary": True}


class TestCompressionTitleInput:
    def test_uses_the_compaction_summary_and_carries_the_current_name(self):
        text = build_compression_title_input(
            [{"role": "user", "content": "old turn"}, _summary_message()],
            previous_title="Fix login button on mobile",
        )
        assert "Ship the compaction retitle" in text
        assert "Current name: Fix login button on mobile" in text
        # The stale opening turn must not be what the model sees.
        assert "old turn" not in text

    def test_falls_back_to_recent_human_turns_without_a_summary(self):
        messages = [
            {"role": "user", "content": "first ask"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "second ask about Herdr"},
            {"role": "user", "content": "third ask about panel titles"},
            {"role": "user", "content": "fourth ask about the retitle"},
        ]
        text = build_compression_title_input(messages)
        assert "fourth ask about the retitle" in text
        assert "first ask" not in text, "only the most recent turns describe the live thread"

    def test_empty_input_when_nothing_is_titleable(self):
        assert build_compression_title_input([{"role": "assistant", "content": "hi"}]) == ""
        assert compression_summary_text([{"role": "assistant", "content": "hi"}]) == ""


class TestGenerateCompressionTitle:
    def test_refused_when_title_generation_is_disabled(self, monkeypatch):
        monkeypatch.setattr("agent.title_generator._auto_title_enabled", lambda: False)
        assert generate_compression_title("Ship the compaction retitle") is None

    def test_refused_when_compression_refresh_is_disabled(self, monkeypatch):
        monkeypatch.setattr("agent.title_generator._auto_title_enabled", lambda: True)
        monkeypatch.setattr("agent.title_generator._compression_refresh_enabled", lambda: False)
        assert generate_compression_title("Ship the compaction retitle") is None

    def test_asks_the_title_model_for_a_name(self):
        response = MagicMock()
        response.choices[0].message.content = '{"title": "Retitle sessions on compression"}'
        with patch("agent.title_generator.call_llm", return_value=response) as call:
            title = generate_compression_title("Ship the compaction retitle", main_runtime={"model": "m"})
        assert title == "Retitle sessions on compression"
        assert call.call_args.kwargs["task"] == "title_generation"

    def test_rejects_an_answer_shaped_reply(self):
        response = MagicMock()
        response.choices[0].message.content = (
            "I looked at the summary and it seems the work is about compaction retitles, which is "
            "implemented by the new function you added earlier in this session today"
        )
        with patch("agent.title_generator.call_llm", return_value=response):
            assert generate_compression_title("Ship the compaction retitle") is None


class TestRefreshTitleAfterCompression:
    @pytest.fixture(autouse=True)
    def _enabled(self, monkeypatch):
        monkeypatch.setattr("agent.title_generator._auto_title_enabled", lambda: True)
        monkeypatch.setattr("agent.title_generator._compression_refresh_enabled", lambda: True)

    def _db(self, tmp_path, title="Fix login button on mobile", source="llm"):
        db = SessionDB(tmp_path / "state.db")
        db.create_session(session_id="sess-1", source="cli")
        if title:
            db.set_auto_title("sess-1", title, source=source) if source != "user" else db.set_session_title("sess-1", title)
        return db

    def test_replaces_an_automatic_name_and_announces_it(self, tmp_path):
        db = self._db(tmp_path)
        seen: list[tuple[str, str]] = []
        hooks: list[dict] = []

        with patch("agent.title_generator.generate_compression_title", return_value="OAuth token refresh loop"), \
             patch("agent.title_generator.emit_session_title_change", side_effect=lambda sid, title, source: hooks.append(
                 {"title": title, "source": source})), \
             patch("agent.aux_accounting.set_accounting_context"), \
             patch("agent.portal_tags.set_conversation_context"):
            title = refresh_title_after_compression(
                db, "sess-1", "Compacted conversation:\nShip the retitle",
                previous_title="Fix login button on mobile",
                title_callback=lambda t, s: seen.append((t, s)),
            )

        assert title == "OAuth token refresh loop"
        assert db.get_session_title("sess-1") == "OAuth token refresh loop"
        assert db.get_session_title_source("sess-1") == "llm"
        assert seen == [("OAuth token refresh loop", "llm")]
        # The persist seam announces the rename, so outside surfaces (a Herdr pane title) follow it.
        assert hooks == [{"title": "OAuth token refresh loop", "source": "llm"}]

    def test_a_manual_rename_is_not_the_titlers_business(self, tmp_path):
        """``/title`` writes at user authority; the store refuses an llm rewrite afterwards, and no
        event is emitted for the refused write (the pane picks a manual name up at the next turn)."""
        db = self._db(tmp_path, title="Typed", source="user")
        hooks: list[tuple] = []
        with patch("agent.title_generator.emit_session_title_change", side_effect=lambda *a: hooks.append(a)):
            assert db.set_auto_title("sess-1", "Titler attempt", source="llm", refresh=True) is False
        assert hooks == []

    def test_never_replaces_a_manual_title(self, tmp_path):
        db = self._db(tmp_path, title="My hand-picked name", source="user")
        with patch("agent.title_generator.generate_compression_title", return_value="Model name") as gen:
            assert refresh_title_after_compression(db, "sess-1", "Compacted conversation") is None
        gen.assert_not_called()
        assert db.get_session_title("sess-1") == "My hand-picked name"

    def test_no_rename_when_the_model_keeps_the_name(self, tmp_path):
        db = self._db(tmp_path)
        with patch("agent.title_generator.generate_compression_title", return_value="Fix login button on mobile"), \
             patch("agent.aux_accounting.set_accounting_context"), \
             patch("agent.portal_tags.set_conversation_context"):
            assert refresh_title_after_compression(
                db, "sess-1", "Compacted conversation", previous_title="Fix login button on mobile",
            ) is None
        assert db.get_session_title("sess-1") == "Fix login button on mobile"

    def test_survives_a_broken_store(self):
        db = MagicMock()
        db.get_session_title_source.side_effect = RuntimeError("db gone")
        db.get_session_title.side_effect = RuntimeError("db gone")
        with patch("agent.title_generator.generate_compression_title", return_value="Model name"), \
             patch("agent.aux_accounting.set_accounting_context"), \
             patch("agent.portal_tags.set_conversation_context"):
            # An unreadable provenance must not let a retitle through: the call is skipped, not fatal.
            assert refresh_title_after_compression(db, "sess-1", "Compacted conversation") is None


class TestScheduleAfterCompression:
    @pytest.fixture(autouse=True)
    def _enabled(self, monkeypatch):
        monkeypatch.setattr("agent.title_generator._auto_title_enabled", lambda: True)
        monkeypatch.setattr("agent.title_generator._compression_refresh_enabled", lambda: True)
        monkeypatch.setattr("agent.title_generator.title_upgrade_must_wait_for_turn", lambda *_: False)

    def _agent(self, **overrides):
        agent = MagicMock()
        agent._session_db = MagicMock()
        agent.session_id = "sess-1"
        agent.platform = "cli"
        agent._persist_disabled = False
        agent._caller_pane = "w2G:p9"
        agent.model = "m"
        agent.provider = "ollama-cloud"
        agent.base_url = ""
        agent.api_key = ""
        agent.api_mode = ""
        agent._deferred_title_upgrade = None
        for key, value in overrides.items():
            setattr(agent, key, value)
        return agent

    def test_spawns_a_background_retitle_for_an_interactive_session(self):
        agent = self._agent()
        fake_thread = MagicMock()
        with patch("agent.memory_provider.spawn_context_thread", return_value=fake_thread) as spawn, \
             patch("agent.title_generator.start_title_upgrade") as start:
            thread = maybe_refresh_title_after_compression(agent, [_summary_message()])
        assert thread is fake_thread
        assert spawn.call_args.kwargs["name"] == "compression-retitle"
        args = spawn.call_args.kwargs["kwargs"]
        assert args["title_callback"] is agent._on_session_title
        start.assert_called_once_with(fake_thread)

    @pytest.mark.parametrize("overrides", [
        {"platform": "cron"},           # cron names its own session
        {"_persist_disabled": True},    # detached fork / delegate worker
        {"session_id": None},
    ])
    def test_stays_out_of_names_it_does_not_own(self, overrides):
        agent = self._agent(**overrides)
        with patch("agent.memory_provider.spawn_context_thread") as spawn:
            assert maybe_refresh_title_after_compression(agent, [_summary_message()]) is None
        spawn.assert_not_called()

    def test_defers_past_the_turn_on_a_shared_self_hosted_endpoint(self):
        agent = self._agent()
        fake_thread = MagicMock()
        with patch("agent.memory_provider.spawn_context_thread", return_value=fake_thread), \
             patch("agent.title_generator.title_upgrade_must_wait_for_turn", return_value=True), \
             patch("agent.title_generator.start_title_upgrade") as start:
            maybe_refresh_title_after_compression(agent, [_summary_message()])
        assert agent._deferred_title_upgrade is fake_thread
        start.assert_not_called()

    def test_nothing_to_name_is_a_no_op(self):
        agent = self._agent()
        with patch("agent.memory_provider.spawn_context_thread") as spawn:
            assert maybe_refresh_title_after_compression(agent, [{"role": "assistant", "content": "hi"}]) is None
        spawn.assert_not_called()
