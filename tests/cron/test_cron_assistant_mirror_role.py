"""Tests for opt-in assistant-role cron mirroring, display_metadata persistence, and wire-mode alternation."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore
from persistence_assembly import open_persistence, profile_scope


class TestCronAssistantMirrorRole:
    def test_default_mirror_role_stays_user_and_persists_mirror_metadata(self, tmp_path):
        """Default config keeps user-role labelled mirrors while persisting mirror_source metadata."""
        from cron.scheduler_delivery import _maybe_mirror_cron_delivery

        store = SessionStore(tmp_path / "sessions", GatewayConfig())
        source = SessionSource(platform=Platform.TELEGRAM, chat_id="7701", chat_type="dm")
        entry = store.get_or_create_session(source)

        with patch("cron.scheduler.load_config", return_value={}):
            _maybe_mirror_cron_delivery(
                {"id": "j-def", "name": "Daily Digest"},
                "telegram", "7701", "All services healthy.", enabled=True,
            )

        with open_persistence(profile_scope()) as p:
            rows = p.messages.read_transcript(entry.session_id)
        assert len(rows) == 1
        assert rows[0].role == "user"
        assert rows[0].content == "[Cron delivery: Daily Digest]\nAll services healthy."
        assert rows[0].display_metadata == {"mirror": True, "mirror_source": "cron"}

    def test_assistant_mirror_role_strips_prefix_and_persists_redacted_metadata(self, tmp_path):
        """With cron.delivery.mirror_role='assistant', mirrors land as plain assistant rows with
        structured display_metadata and secret-redacted cron_job_name."""
        from cron.scheduler_delivery import _maybe_mirror_cron_delivery

        fake_secret = "sk-" + "Q" * 32
        store = SessionStore(tmp_path / "sessions", GatewayConfig())
        source = SessionSource(platform=Platform.TELEGRAM, chat_id="7702", chat_type="dm")
        entry = store.get_or_create_session(source)

        cfg = {"cron": {"delivery": {"mirror_role": "assistant"}}}
        with patch("cron.scheduler.load_config", return_value=cfg):
            _maybe_mirror_cron_delivery(
                {"id": "j-asst", "name": f"Brief {fake_secret}"},
                "telegram", "7702", "## Summary\nAll clear.", enabled=True,
            )

        with open_persistence(profile_scope()) as p:
            rows = p.messages.read_transcript(entry.session_id)
        assert len(rows) == 1
        assert rows[0].role == "assistant"
        assert rows[0].content == "## Summary\nAll clear."
        assert not rows[0].content.startswith("[Cron delivery:")
        meta = rows[0].display_metadata or {}
        assert meta.get("mirror") is True
        assert meta.get("mirror_source") == "cron"
        assert isinstance(meta.get("cron_job_name"), str)
        assert "Brief" in meta["cron_job_name"]
        assert fake_secret not in meta["cron_job_name"]

    def test_seed_cron_session_honors_assistant_mirror_role(self, tmp_path):
        """Thread/channel seeding also honors cron.delivery.mirror_role='assistant'."""
        from cron.scheduler_delivery import _seed_cron_thread_session

        session_store = SessionStore(tmp_path / "sessions", GatewayConfig())
        adapter = MagicMock()
        adapter._session_store = session_store

        cfg = {"cron": {"delivery": {"mirror_role": "assistant"}}}
        with patch("cron.scheduler.load_config", return_value=cfg):
            _seed_cron_thread_session(
                {"id": "j-seed", "name": "Ops Brief"},
                adapter, "slack", "C900", "1700.55", "Cluster nominal.", chat_name="ops",
            )

        seeded_source = SessionSource(
            platform=Platform.SLACK, chat_id="C900", chat_type="group",
            user_id="system:cron", thread_id="1700.55",
        )
        entry = session_store.get_or_create_session(seeded_source)
        with open_persistence(profile_scope()) as p:
            rows = p.messages.read_transcript(entry.session_id)
        assert len(rows) == 1
        assert rows[0].role == "assistant"
        assert rows[0].content == "Cluster nominal."
        assert rows[0].display_metadata == {
            "mirror": True, "mirror_source": "cron", "cron_job_name": "Ops Brief",
        }

    @pytest.mark.parametrize("bad_value", [None, "", "system", "tool", 123, ["assistant"]])
    def test_invalid_mirror_role_falls_back_to_user(self, bad_value):
        from cron.scheduler_delivery import _cron_mirror_role

        assert _cron_mirror_role({"cron": {"delivery": {"mirror_role": bad_value}}}) == "user"


class TestAssistantMirrorWireAlternation:
    """Verify assistant-role cron mirrors produce valid wire sequences across providers."""

    def test_repair_message_sequence_merges_consecutive_assistants_before_provider_call(self):
        """A cron assistant row appended after an assistant reply collapses cleanly via
        repair_message_sequence before chat_completions / provider calls."""
        from session_rules.turns import repair_message_sequence

        messages = [
            {"role": "user", "content": "How are deploys?"},
            {"role": "assistant", "content": "Deploys are green."},
            {
                "role": "assistant",
                "content": "Nightly audit passed.",
                "display_metadata": {"mirror": True, "mirror_source": "cron", "cron_job_name": "Nightly"},
            },
            {"role": "user", "content": "Any warnings in that audit?"},
        ]
        repairs = repair_message_sequence(None, messages)
        assert repairs == 1
        assert [m["role"] for m in messages] == ["user", "assistant", "user"]
        assert "Deploys are green." in messages[1]["content"]
        assert "Nightly audit passed." in messages[1]["content"]

    def test_anthropic_converter_enforces_alternation_and_leading_user_on_seeded_session(self):
        """Anthropic wire conversion handles both consecutive assistants and seeded assistant-first sessions."""
        from agent.anthropic_message_convert import convert_messages_to_anthropic

        # Consecutive assistants (including after a codex-shaped row).
        _sys, converted = convert_messages_to_anthropic([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello", "codex_message_items": [{"type": "message", "role": "assistant"}]},
            {"role": "assistant", "content": "cron report"},
            {"role": "user", "content": "thanks"},
        ])
        assert [m["role"] for m in converted] == ["user", "assistant", "user"]

        # Seeded assistant-first session followed by human reply.
        _sys2, seeded = convert_messages_to_anthropic([
            {"role": "assistant", "content": "Fresh morning brief."},
            {"role": "user", "content": "Tell me more."},
        ])
        assert [m["role"] for m in seeded] == ["user", "assistant", "user"]

    def test_bedrock_converse_enforces_alternation_and_leading_user_on_seeded_session(self):
        """Bedrock Converse wire conversion produces strict user/assistant alternation in both shapes."""
        from agent.bedrock_adapter import convert_messages_to_converse

        _sys, converted = convert_messages_to_converse([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "assistant", "content": "cron report"},
            {"role": "user", "content": "follow-up"},
        ])
        assert [m["role"] for m in converted] == ["user", "assistant", "user"]

        _sys2, seeded = convert_messages_to_converse([
            {"role": "assistant", "content": "Fresh morning brief."},
            {"role": "user", "content": "Tell me more."},
        ])
        assert [m["role"] for m in seeded] == ["user", "assistant", "user"]

    def test_codex_responses_input_handles_assistant_mirror_after_reply_and_seeded_first(self):
        """Codex Responses input builder serializes both consecutive and leading assistant mirrors cleanly."""
        from agent.codex_responses_adapter import _chat_messages_to_responses_input

        items = _chat_messages_to_responses_input([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "assistant", "content": "cron report"},
            {"role": "user", "content": "follow-up"},
        ])
        roles = [it.get("role") for it in items if it.get("type") == "message"]
        assert roles == ["user", "assistant", "assistant", "user"]

        seeded_items = _chat_messages_to_responses_input([
            {"role": "assistant", "content": "Fresh morning brief."},
            {"role": "user", "content": "Tell me more."},
        ])
        seeded_roles = [it.get("role") for it in seeded_items if it.get("type") == "message"]
        assert seeded_roles == ["assistant", "user"]
