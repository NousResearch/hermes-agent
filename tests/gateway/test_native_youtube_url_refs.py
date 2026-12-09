"""Tests for YouTube @url: direct-to-model Turn-1 fast-path in gateway session_context_refs."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gateway.config import Platform
from gateway.run_inbound_native_media import materialize_native_media_parts_with_skipped
from gateway.session_context_refs import turn_references


def _make_runner():
    persistent = SimpleNamespace(native_media_attachments=[])
    state = SimpleNamespace(persistent=persistent)
    runner = SimpleNamespace(
        _session_state=lambda _key: state,
        _peek_session_state=lambda _key: state,
        _adapter_for_source=lambda _source: None,
    )
    return runner, persistent


@pytest.mark.asyncio
async def test_turn_references_queues_youtube_url_natively_without_web_extract(tmp_path):
    runner, persistent = _make_runner()
    source = SimpleNamespace(platform=Platform.LOCAL)
    event = SimpleNamespace(message_id="msg-1")
    prompt = "Omg!! شوف الفيديو @url:https://www.youtube.com/watch?v=OZ_oCpKYQJ0"

    with patch("gateway.session_cli_turn.cli_turn", return_value={}), \
         patch("gateway.session_context_refs._inbound_cwd", return_value=str(tmp_path)), \
         patch("gateway.run_inbound_native_media._resolve_runtime_readonly", return_value=(
             "gemini-2.5-flash",
             {"provider": "gemini", "base_url": "", "requested_provider": "gemini", "api_mode": ""},
         )), \
         patch("gateway.run_inbound_native_media._hermes_config.load_config", return_value={}), \
         patch("tools.context.host_feature_enabled", return_value=True), \
         patch("tools.website_policy.check_website_access", return_value=None), \
         patch("gateway.session_context_refs.inbound_references", new_callable=AsyncMock) as mock_inbound:
        expanded = await turn_references(runner, event, source, "local:1", prompt)

    mock_inbound.assert_not_awaited()
    assert len(persistent.native_media_attachments) == 1
    assert persistent.native_media_attachments[0] == {
        "kind": "video",
        "url": "https://www.youtube.com/watch?v=OZ_oCpKYQJ0",
        "mime_type": "video/mp4",
        "filename": "https://www.youtube.com/watch?v=OZ_oCpKYQJ0",
    }
    assert "Attached video natively: https://www.youtube.com/watch?v=OZ_oCpKYQJ0" in expanded

    parts, skipped = materialize_native_media_parts_with_skipped(persistent.native_media_attachments)
    assert skipped == []
    assert parts == [{"type": "video_url", "video_url": {"url": "https://www.youtube.com/watch?v=OZ_oCpKYQJ0"}}]


@pytest.mark.asyncio
async def test_turn_references_keeps_non_youtube_url_for_web_extract(tmp_path):
    runner, persistent = _make_runner()
    source = SimpleNamespace(platform=Platform.LOCAL)
    event = SimpleNamespace(message_id="msg-2")
    prompt = "Watch @url:https://youtu.be/OZ_oCpKYQJ0 and read @url:https://example.com/post"

    async def _fake_inbound(_runner, _source, _key, masked):
        assert "youtu.be" not in masked
        assert "@url:https://example.com/post" in masked
        return f"{masked.strip()}\n\n--- Attached Context ---\n\nExample post", None

    with patch("gateway.session_cli_turn.cli_turn", return_value={}), \
         patch("gateway.session_context_refs._inbound_cwd", return_value=str(tmp_path)), \
         patch("gateway.run_inbound_native_media._resolve_runtime_readonly", return_value=(
             "gemini-2.5-flash",
             {"provider": "gemini", "base_url": "", "requested_provider": "gemini", "api_mode": ""},
         )), \
         patch("gateway.run_inbound_native_media._hermes_config.load_config", return_value={}), \
         patch("tools.context.host_feature_enabled", return_value=True), \
         patch("tools.website_policy.check_website_access", return_value=None), \
         patch("gateway.session_context_refs.inbound_references", side_effect=_fake_inbound):
        expanded = await turn_references(runner, event, source, "local:2", prompt)

    assert len(persistent.native_media_attachments) == 1
    assert "Example post" in expanded
    assert "Attached video natively:" in expanded
