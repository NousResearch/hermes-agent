import types

import pytest
from unittest.mock import AsyncMock, patch

from gateway.config import PlatformConfig


class TestMatrixExecApprovalReactions:


    @pytest.mark.asyncio
    @pytest.mark.parametrize("key", ["✅", "✅\ufe0f"])  # Some clients add U+FE0F
    async def test_reaction_resolves_pending_approval(self, monkeypatch, key):
        monkeypatch.setenv("MATRIX_ALLOWED_USERS", "@liizfq:liizfq.top")
        from plugins.platforms.matrix.adapter import MatrixAdapter, _MatrixApprovalPrompt

        adapter = MatrixAdapter(PlatformConfig(enabled=True, token="tok", extra={"homeserver": "https://matrix.example.org"}))
        # Resolve user_id so _is_self_sender doesn't defensively drop all traffic (#15763).
        adapter._user_id = "@bot:example.org"
        adapter._approval_prompts_by_event["$target"] = _MatrixApprovalPrompt(
            session_key="sess-1", chat_id="!room:example.org", message_id="$target", request_id="req-1"
        )
        adapter._approval_prompt_by_session["sess-1"] = "$target"

        content = {"m.relates_to": {"event_id": "$target", "key": key}}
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

    @pytest.mark.asyncio
    @pytest.mark.parametrize("key", ["1\ufe0f\u20e3", "1\u20e3"])  # Some clients omit U+FE0F
    async def test_picker_reaction_resolves_choice(self, monkeypatch, key):
        monkeypatch.setenv("MATRIX_ALLOWED_USERS", "@user:example.org")
        from plugins.platforms.matrix.adapter import MatrixAdapter, _MatrixChoicePickerPrompt

        adapter = MatrixAdapter(PlatformConfig(enabled=True, token="tok", extra={"homeserver": "https://matrix.example.org"}))
        adapter._user_id = "@bot:example.org"
        on_selected = AsyncMock(return_value=None)
        adapter._choice_picker_prompts_by_event["$target"] = _MatrixChoicePickerPrompt(
            chat_id="!room:example.org", message_id="$target", session_key="sess-1",
            choices={"1️⃣": "high"}, on_selected=on_selected,
        )

        event = types.SimpleNamespace(
            sender="@user:example.org", event_id="$react1", room_id="!room:example.org",
            content={"m.relates_to": {"event_id": "$target", "key": key}},
        )
        await adapter._on_reaction(event)

        on_selected.assert_awaited_once_with("!room:example.org", "high")
