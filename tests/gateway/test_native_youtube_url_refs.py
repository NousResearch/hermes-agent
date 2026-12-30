"""Tests for YouTube @url: direct-to-model Turn-1 fast-path in gateway session_context_refs."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gateway.config import Platform
from gateway.run_inbound_native_media import materialize_native_media_parts_with_skipped
from gateway.session_context_refs import authored_reference_context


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
async def test_authored_reference_context_queues_youtube_url_natively_without_web_extract(tmp_path):
    runner, persistent = _make_runner()
    source = SimpleNamespace(platform=Platform.LOCAL)
    prompt = "Omg!! شوف الفيديو @url:https://www.youtube.com/watch?v=OZ_oCpKYQJ0"
    event = SimpleNamespace(message_id="msg-1", text=prompt)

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
        result = await authored_reference_context(runner, event, source, "local:1", prompt)

    assert result is not None
    rendered, attached_ctx = result
    expanded = f"{rendered}{attached_ctx}"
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
async def test_authored_reference_context_keeps_non_youtube_url_for_web_extract(tmp_path):
    runner, persistent = _make_runner()
    source = SimpleNamespace(platform=Platform.LOCAL)
    prompt = "Watch @url:https://youtu.be/OZ_oCpKYQJ0 and read @url:https://example.com/post"
    event = SimpleNamespace(message_id="msg-2", text=prompt)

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
        result = await authored_reference_context(runner, event, source, "local:2", prompt)

    assert result is not None
    rendered, attached_ctx = result
    expanded = f"{rendered}{attached_ctx}"
    assert len(persistent.native_media_attachments) == 1
    assert "Example post" in expanded
    assert "Attached video natively:" in expanded


def test_normalize_youtube_url_property_invariants():
    """Valid 11-char YouTube URLs canonicalize idempotently; duplicate/ambiguous v= params are rejected."""
    from hypothesis import example, given, strategies as st
    from agent.gemini_urls import normalize_youtube_url

    vid_id = st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-", min_size=11, max_size=11)
    forms = st.sampled_from([
        "https://www.youtube.com/watch?v={vid}",
        "https://m.youtube.com/watch?foo=1&v={vid}&t=30s",
        "https://youtu.be/{vid}?si=abc",
        "https://www.youtube.com/shorts/{vid}",
        "https://www.youtube.com/live/{vid}",
        "https://www.youtube-nocookie.com/embed/{vid}",
    ])

    @given(vid=vid_id, template=forms)
    @example(vid="dQw4w9WgXcQ", template="https://www.youtube.com/watch?v={vid}")
    def _check_canonical(vid: str, template: str) -> None:
        canon = normalize_youtube_url(template.format(vid=vid))
        assert canon == f"https://www.youtube.com/watch?v={vid}"
        assert normalize_youtube_url(canon) == canon

    @given(raw=st.text(max_size=120))
    @example(raw="https://www.youtube.com/watch?v=AAAAAAAAAAA&v=BBBBBBBBBBB")
    @example(raw="https://www.youtube.com/watch?foo=1&v=AAAAAAAAAAA&v=BBBBBBBBBBB")
    @example(raw="https://www.youtube.com/watch?v=invalid&v=BBBBBBBBBBB")
    @example(raw="https://evil.example/watch?v=dQw4w9WgXcQ")
    def _check_arbitrary_never_raises(raw: str) -> None:
        res = normalize_youtube_url(raw)
        assert res is None or res.startswith("https://www.youtube.com/watch?v=")

    _check_canonical()
    _check_arbitrary_never_raises()

    # Duplicate conflicting or invalid v= parameters are rejected deterministically
    assert normalize_youtube_url("https://www.youtube.com/watch?v=AAAAAAAAAAA&v=BBBBBBBBBBB") is None
    assert normalize_youtube_url("https://www.youtube.com/watch?foo=1&v=AAAAAAAAAAA&v=BBBBBBBBBBB") is None
    assert normalize_youtube_url("https://www.youtube.com/watch?v=invalid&v=BBBBBBBBBBB") is None
    assert normalize_youtube_url("https://www.youtube.com/watch?v=AAAAAAAAAAA&v=AAAAAAAAAAA") == "https://www.youtube.com/watch?v=AAAAAAAAAAA"
