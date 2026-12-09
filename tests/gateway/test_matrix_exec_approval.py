import types

import pytest
from unittest.mock import AsyncMock, patch

from gateway.config import PlatformConfig


class TestMatrixExecApprovalReactions:


    @pytest.mark.asyncio
    async def test_reaction_resolves_pending_approval(self, monkeypatch):
        monkeypatch.setenv("MATRIX_ALLOWED_USERS", "@liizfq:liizfq.top")
        from plugins.platforms.matrix.adapter import MatrixAdapter, _MatrixApprovalPrompt

        adapter = MatrixAdapter(PlatformConfig(enabled=True, token="tok", extra={"homeserver": "https://matrix.example.org"}))
        # Resolve user_id so _is_self_sender doesn't defensively drop all traffic (#15763).
        adapter._user_id = "@bot:example.org"
        adapter._approval_prompts_by_event["$target"] = _MatrixApprovalPrompt(
            session_key="sess-1", chat_id="!room:example.org", message_id="$target", request_id="req-1"
        )
        adapter._approval_prompt_by_session["sess-1"] = "$target"

        content = {"m.relates_to": {"event_id": "$target", "key": "✅"}}
        event = types.SimpleNamespace(
            sender="@liizfq:liizfq.top",
            event_id="$react1",
            room_id="!room:example.org",
            content=content,
        )

        with patch("approval.gate.resolve_gateway_approval", return_value=1) as mock_resolve:
            await adapter._on_reaction(event)

        mock_resolve.assert_called_once_with("sess-1", "once", request_id="req-1")
        assert "$target" not in adapter._approval_prompts_by_event
        assert "sess-1" not in adapter._approval_prompt_by_session


def _adapter(monkeypatch):
    monkeypatch.setenv("MATRIX_ALLOWED_USERS", "@user:example.org")
    from plugins.platforms.matrix.adapter import MatrixAdapter

    adapter = MatrixAdapter(PlatformConfig(enabled=True, token="tok", extra={"homeserver": "https://matrix.example.org"}))
    adapter._user_id = "@bot:example.org"
    adapter._send_invalid_reaction_feedback = AsyncMock()
    return adapter


def _reaction(key):
    return types.SimpleNamespace(
        sender="@user:example.org", event_id="$react", room_id="!room:example.org",
        content={"m.relates_to": {"event_id": "$target", "key": key}})


@pytest.mark.asyncio
@pytest.mark.parametrize("key, choice", [
    ("✅️", "once"), ("❌️", "deny"), ("♾️", "always"), ("♾", "always")])
async def test_approval_reaction_matches_with_or_without_variation_selector(monkeypatch, key, choice):
    """Some clients (Beeper) add U+FE0F to the emoji they react with; others send it bare."""
    from plugins.platforms.matrix.adapter import _MatrixApprovalPrompt

    adapter = _adapter(monkeypatch)
    adapter._approval_prompts_by_event["$target"] = _MatrixApprovalPrompt(
        session_key="sess-1", chat_id="!room:example.org", message_id="$target", request_id="req-1")

    with patch("approval.gate.resolve_gateway_approval", return_value=1) as mock_resolve:
        await adapter._on_reaction(_reaction(key))

    mock_resolve.assert_called_once_with("sess-1", choice, request_id="req-1")
    adapter._send_invalid_reaction_feedback.assert_not_awaited()


@pytest.mark.asyncio
async def test_picker_reaction_matches_without_variation_selector(monkeypatch):
    """The pickers seed keycaps with U+FE0F; a client may send them back without it."""
    from plugins.platforms.matrix.adapter import _MATRIX_CHOICE_PICKER_REACTIONS, _MatrixChoicePickerPrompt

    adapter = _adapter(monkeypatch)
    on_selected = AsyncMock(return_value=None)
    seeded = _MATRIX_CHOICE_PICKER_REACTIONS[0]
    adapter._choice_picker_prompts_by_event["$target"] = _MatrixChoicePickerPrompt(
        chat_id="!room:example.org", message_id="$target", session_key="sess-1", choices={seeded: "high"},
        on_selected=on_selected)

    await adapter._on_reaction(_reaction(seeded.replace("️", "")))

    on_selected.assert_awaited_once_with("!room:example.org", "high")
