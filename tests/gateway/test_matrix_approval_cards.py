"""Tests for Matrix approval card formatting and compact lifecycle."""

from __future__ import annotations

import asyncio
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.matrix.approval_cards import (
    force_redact_command,
    format_pending_expanded,
    format_terminal_compact,
)


class TestApprovalCardFormatting:
    def test_pending_expanded_includes_full_command_and_reason(self):
        text, html = format_pending_expanded(
            command="rm -rf /tmp/example",
            description="recursive delete",
            allow_permanent=True,
        )
        assert "Dangerous command requires approval" in text
        assert "recursive delete" in text
        assert "rm -rf /tmp/example" in text
        assert "✅ once" in text
        assert "🌀 session" in text
        assert "♾️ always" in text
        assert "❌ deny" in text
        assert html is not None
        assert "<pre>" in html
        assert "rm -rf /tmp/example" in html

    def test_pending_cards_respect_session_approval_scope(self):
        text, html = format_pending_expanded(
            command="rm -rf /tmp/example",
            description="recursive delete",
            allow_permanent=True,
            allow_session=False,
        )
        for rendered in (text, html):
            assert rendered is not None
            assert "🌀" not in rendered
            assert "session" not in rendered.lower()
            assert "♾️" not in rendered
            assert "always" not in rendered.lower()

    def test_long_command_is_audit_complete_in_all_card_states(self):
        tail_marker = "TAIL_SENTINEL_MUST_REMAIN_VISIBLE"
        long_cmd = "echo " + ("a" * 3000) + f" && rm -rf /tmp/{tail_marker}"
        p_text, p_html = format_pending_expanded(command=long_cmd, description="long command")
        t_text, t_html = format_terminal_compact(choice="once", command=long_cmd, description="long command", actor="@u:x")
        for rendered in (p_text, p_html, t_text, t_html):
            assert rendered is not None
            assert tail_marker in rendered

    def test_terminal_compact_includes_outcome_actor_and_command(self):
        text, html = format_terminal_compact(
            choice="once",
            command="rm -rf /tmp/probe",
            description="recursive delete",
            actor="@alice:example.org",
        )
        assert "Approved once" in text
        assert "@alice:example.org" in text
        assert "rm -rf /tmp/probe" in text
        assert html is not None
        assert "<strong>Approved once</strong>" in html
        assert "<pre>rm -rf /tmp/probe</pre>" in html

    def test_force_redact_known_prefix(self):
        redacted = force_redact_command("curl -H 'Authorization: Bearer sk-1234567890abcdef1234567890' https://example.com")
        assert "sk-1234567890abcdef1234567890" not in redacted

    def test_force_redact_failure_is_fail_closed(self):
        with patch("agent.redact.redact_sensitive_text", side_effect=RuntimeError("boom")):
            redacted = force_redact_command("echo secret_value_123")
        assert "secret_value_123" not in redacted
        assert "hidden" in redacted.lower()


class TestMatrixApprovalCardLifecycle:
    def _make_adapter(self):
        from plugins.platforms.matrix.adapter import MatrixAdapter

        adapter = MatrixAdapter(
            PlatformConfig(
                enabled=True,
                token="syt_test_token",
                extra={"homeserver": "https://matrix.example.org", "user_id": "@bot:example.org"},
            )
        )
        adapter._client = MagicMock()
        adapter._client.send_message_event = AsyncMock(return_value="$evt1")
        adapter._send_reaction = AsyncMock(return_value="$react1")
        adapter._redact_bot_approval_reactions = AsyncMock()
        return adapter

    @pytest.mark.asyncio
    async def test_pending_expanded_send_sanitizes_formatted_body(self):
        adapter = self._make_adapter()
        result = await adapter.send(
            "!room:example.org",
            "fallback body",
            metadata={"matrix_formatted_body": "<p>ok</p><script>alert(1)</script><pre>ls</pre>"},
        )
        assert result.success is True
        payload = adapter._client.send_message_event.await_args.args[2]
        assert payload["format"] == "org.matrix.custom.html"
        assert "<script>" not in payload["formatted_body"]
        assert "<pre>ls</pre>" in payload["formatted_body"]

    @pytest.mark.asyncio
    async def test_preformatted_payload_over_transport_limit_fails_closed(self):
        adapter = self._make_adapter()
        adapter.max_message_length = 200
        result = await adapter.send(
            "!room:example.org",
            "x" * 300,
            metadata={"matrix_formatted_body": f"<pre>{'x' * 300}</pre>"},
        )
        assert result.success is False
        adapter._client.send_message_event.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_reaction_card_without_request_id_fails_closed(self, monkeypatch):
        monkeypatch.setenv("MATRIX_ALLOWED_USERS", "@alice:example.org")
        adapter = self._make_adapter()
        result = await adapter.send_exec_approval(
            chat_id="!room:example.org",
            command="rm -rf /tmp/x",
            session_key="sess-no-id",
            description="dangerous",
        )
        assert result.success is False
        adapter._client.send_message_event.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_concurrent_same_session_prompts_keep_distinct_identity(self, monkeypatch):
        monkeypatch.setenv("MATRIX_ALLOWED_USERS", "@alice:example.org")
        adapter = self._make_adapter()
        adapter._client.send_message_event = AsyncMock(side_effect=["$card1", "$card2"])
        adapter._observe_approval_settle = lambda _p: True

        r1 = await adapter.send_exec_approval(
            chat_id="!room:example.org", command="rm -rf /tmp/a", session_key="sess-c", request_id="req-a",
        )
        r2 = await adapter.send_exec_approval(
            chat_id="!room:example.org", command="rm -rf /tmp/b", session_key="sess-c", request_id="req-b",
        )
        assert (r1.success, r2.success) == (True, True)
        assert adapter._approval_prompt_by_session["sess-c"] == {"$card1", "$card2"}
        assert adapter._approval_prompts_by_event["$card1"].request_id == "req-a"
        assert adapter._approval_prompts_by_event["$card2"].request_id == "req-b"

    @pytest.mark.asyncio
    async def test_reaction_resolve_edits_terminal_card(self, monkeypatch):
        monkeypatch.setenv("MATRIX_ALLOWED_USERS", "@alice:example.org")
        adapter = self._make_adapter()
        adapter._observe_approval_settle = lambda _p: True
        await adapter.send_exec_approval(
            chat_id="!room:example.org", command="rm -rf /tmp/a", session_key="sess-r", request_id="req-r",
        )
        adapter.edit_message = AsyncMock(return_value=types.SimpleNamespace(success=True, message_id="$edit"))
        event = types.SimpleNamespace(
            sender="@alice:example.org", event_id="$rx1", room_id="!room:example.org",
            content={"m.relates_to": {"event_id": "$evt1", "key": "✅"}},
        )
        with patch("approval.gate.resolve_gateway_approval_card", return_value=1) as mock_res:
            await adapter._on_reaction(event)
        mock_res.assert_called_once()
        adapter.edit_message.assert_awaited_once()
        assert "$evt1" not in adapter._approval_prompts_by_event
        assert "$evt1" in adapter._retired_approval_cards

    @pytest.mark.asyncio
    async def test_terminal_edit_failure_keeps_registry_and_notifies_once(self, monkeypatch):
        monkeypatch.setenv("MATRIX_ALLOWED_USERS", "@alice:example.org")
        adapter = self._make_adapter()
        adapter._observe_approval_settle = lambda _p: True
        await adapter.send_exec_approval(
            chat_id="!room:example.org", command="rm -rf /tmp/fail", session_key="sess-f", request_id="req-f",
        )
        prompt = adapter._approval_prompts_by_event["$evt1"]
        adapter.edit_message = AsyncMock(return_value=types.SimpleNamespace(success=False, error="502"))
        adapter._send_invalid_reaction_feedback = AsyncMock(return_value=True)

        await adapter._finalize_matrix_approval_prompt(
            "!room:example.org", "$evt1", prompt, choice="once", actor="@alice:example.org", max_attempts=2,
        )
        assert prompt.terminal_visible is False
        assert "$evt1" in adapter._approval_prompts_by_event
        assert adapter.edit_message.await_count == 2
        assert adapter._send_invalid_reaction_feedback.await_count == 1

        # Second retry succeeds and removes the registry entry.
        adapter.edit_message = AsyncMock(return_value=types.SimpleNamespace(success=True, message_id="$edit2"))
        await adapter._finalize_matrix_approval_prompt(
            "!room:example.org", "$evt1", prompt, choice="once", actor="@alice:example.org", max_attempts=2,
        )
        assert prompt.terminal_visible is True
        assert "$evt1" not in adapter._approval_prompts_by_event

    @pytest.mark.asyncio
    async def test_typed_settle_observer_compacts_card(self, monkeypatch):
        from approval import gate as approval
        from approval.gateway_wait import _await_gateway_decision

        monkeypatch.setenv("MATRIX_ALLOWED_USERS", "@alice:example.org")
        adapter = self._make_adapter()
        adapter.edit_message = AsyncMock(return_value=types.SimpleNamespace(success=True, message_id="$edit"))
        loop = asyncio.get_running_loop()
        sent = asyncio.Event()

        def notify(data: dict) -> None:
            async def _post() -> None:
                await adapter.send_exec_approval(
                    chat_id="!room:example.org", command=data["command"],
                    session_key="sess-typed", request_id=data["request_id"],
                )
                sent.set()
            loop.call_soon_threadsafe(lambda: asyncio.create_task(_post()))

        try:
            waiter = asyncio.create_task(
                asyncio.to_thread(_await_gateway_decision, "sess-typed", notify, {
                    "command": "rm -rf /tmp/typed", "description": "recursive delete", "pattern_key": "rm",
                })
            )
            await asyncio.wait_for(sent.wait(), timeout=5.0)
            assert approval.resolve_gateway_approval("sess-typed", "once") == 1
            decision = await asyncio.wait_for(waiter, timeout=5.0)
            assert decision["choice"] == "once"
            await asyncio.sleep(0)
            for task in list(adapter._background_tasks):
                await task
            adapter.edit_message.assert_awaited_once()
            assert "Resolved" in adapter.edit_message.await_args.args[2]
            assert "$evt1" not in adapter._approval_prompts_by_event
        finally:
            approval.clear_session("sess-typed")

    @pytest.mark.asyncio
    async def test_reaction_exception_restores_prompt_state_for_retry(self, monkeypatch):
        """If resolving raises transiently, prompt.resolved must be restored so a retry reaction works."""
        monkeypatch.setenv("MATRIX_ALLOWED_USERS", "@alice:example.org")
        adapter = self._make_adapter()
        adapter._observe_approval_settle = lambda _prompt: True
        adapter.edit_message = AsyncMock(return_value=types.SimpleNamespace(success=True, message_id="$edit"))
        await adapter.send_exec_approval(
            chat_id="!room:example.org", command="rm -rf /tmp/err",
            session_key="sess-err", request_id="req-err",
        )
        prompt = adapter._approval_prompts_by_event["$evt1"]
        event = types.SimpleNamespace(
            sender="@alice:example.org", event_id="$rx1", room_id="!room:example.org",
            content={"m.relates_to": {"event_id": "$evt1", "key": "✅"}},
        )
        with patch("approval.gate.resolve_gateway_approval_card", side_effect=RuntimeError("boom")):
            await adapter._on_reaction(event)
        assert prompt.resolved is False
        assert prompt.terminal_choice is None
        retry_event = types.SimpleNamespace(
            sender="@alice:example.org", event_id="$rx2", room_id="!room:example.org",
            content={"m.relates_to": {"event_id": "$evt1", "key": "✅"}},
        )
        with patch("approval.gate.resolve_gateway_approval_card", return_value=1):
            await adapter._on_reaction(retry_event)
        assert prompt.resolved is True
        adapter.edit_message.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_retired_card_reaction_sends_expired_feedback(self, monkeypatch):
        monkeypatch.setenv("MATRIX_ALLOWED_USERS", "@alice:example.org")
        adapter = self._make_adapter()
        adapter._retired_approval_cards["$old"] = None
        adapter._send_invalid_reaction_feedback = AsyncMock(return_value=True)
        event = types.SimpleNamespace(
            sender="@alice:example.org", event_id="$rx-late", room_id="!room:example.org",
            content={"m.relates_to": {"event_id": "$old", "key": "✅"}},
        )
        await adapter._on_reaction(event)
        adapter._send_invalid_reaction_feedback.assert_awaited_once()


def test_settle_observer_reports_already_settled_request():
    from approval.gate import observe_gateway_settle

    assert observe_gateway_settle("nonexistent-session", "nonexistent-req", lambda _r: None) is False
