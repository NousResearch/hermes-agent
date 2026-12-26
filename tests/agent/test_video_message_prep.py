"""Behavior-contract tests for native video handling across message prep, recovery, persistence, and traces."""

from __future__ import annotations

from unittest.mock import patch

from agent.client_lifecycle import ClientLifecycleMixin
from agent.tool_dispatch_helpers import _trajectory_normalize_msg
from agent.trace_upload import _part_to_block
from agent.vision_message_prep import VisionMessagePrepMixin
from session_rules.turns import _durable_content


class _StubAgent(VisionMessagePrepMixin):
    def __init__(self, provider: str, model: str) -> None:
        self.provider = provider
        self.model = model
        self._anthropic_image_fallback_cache: dict[str, str] = {}
        self._no_list_tool_content_models: set[tuple[str, str]] = set()


def _video_envelope() -> dict:
    return {
        "_multimodal": True,
        "content": [
            {"type": "text", "text": "Video loaded into your context."},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
        ],
        "text_summary": "Video attached natively for the main model (1.0 MB).",
        "meta": {"native_video": True},
    }


def test_tool_result_video_passes_for_video_capable_gemini_and_degrades_for_image_only_claude():
    gemini_agent = _StubAgent("gemini", "gemini-3.8-flash")
    claude_agent = _StubAgent("anthropic", "claude-sonnet-4-6")
    envelope = _video_envelope()

    with (
        patch.object(gemini_agent, "_model_supports_video", return_value=True),
        patch.object(gemini_agent, "_provider_supports_vision_tool_messages", return_value=True),
    ):
        gemini_content = gemini_agent._tool_result_content_for_active_model("video_analyze", envelope)
    assert isinstance(gemini_content, list)
    assert gemini_content[1]["type"] == "video_url"

    with (
        patch.object(claude_agent, "_model_supports_vision", return_value=True),
        patch.object(claude_agent, "_model_supports_video", return_value=False),
        patch.object(claude_agent, "_provider_supports_vision_tool_messages", return_value=True),
    ):
        claude_content = claude_agent._tool_result_content_for_active_model("video_analyze", envelope)
    assert claude_content == envelope["text_summary"]


def test_mid_session_fallback_from_gemini_to_claude_strips_video_on_send_path_only():
    """Switching mid-session to an image-only model strips historical video_url on the outbound copy without mutating canonical history."""
    claude_agent = _StubAgent("anthropic", "claude-sonnet-4-6")
    canonical = [
        {"role": "user", "content": "Analyze this clip"},
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [
                {"type": "text", "text": "Video loaded natively"},
                {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
            ],
        },
    ]

    with (
        patch.object(claude_agent, "_model_supports_vision", return_value=True),
        patch.object(claude_agent, "_model_supports_video", return_value=False),
    ):
        outbound = claude_agent._prepare_messages_for_non_vision_model(canonical)

    assert outbound is not canonical
    assert canonical[1]["content"][1]["type"] == "video_url"
    # Stripped tool-role message is flattened to a string (safe for strict OpenAI-compat providers).
    assert isinstance(outbound[1]["content"], str)
    assert "video" in outbound[1]["content"].lower()
    assert "Video loaded natively" in outbound[1]["content"]


def test_video_token_estimation_compaction_bedrock_and_sanitization():
    """Base64 video parts never inflate token estimates, are evicted on compaction, sanitize cleanly, and stay safe on Bedrock & traces."""
    from types import SimpleNamespace
    from agent.bedrock_adapter import _convert_content_to_converse
    from agent.chat_completion_helpers import estimate_request_context_tokens
    from agent.compaction.context_compressor import _strip_historical_media
    from agent.message_sanitization import _messages_carry_images, strip_request_images
    from agent.model_metadata import estimate_messages_tokens_rough
    from agent.trace_upload import _tool_result_message

    huge_b64 = "A" * (2 * 1024 * 1024)
    video_msg = {
        "role": "tool",
        "tool_call_id": "call_v1",
        "content": [
            {"type": "text", "text": "Video loaded natively"},
            {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{huge_b64}"}},
        ],
    }

    # Bounded token estimates (never len(base64) // 4 ~= 500,000 tokens); video_url prices at 32x image cost
    assert estimate_messages_tokens_rough([video_msg]) < 10_000
    req_tokens = estimate_request_context_tokens({"messages": [video_msg]})
    assert 10_000 <= req_tokens < 100_000

    # Context compressor strips older video tool results with a [video ...] marker
    history = [
        {"role": "user", "content": "first"},
        video_msg,
        {"role": "user", "content": "second"},
        {
            "role": "tool",
            "tool_call_id": "call_v2",
            "content": [
                {"type": "text", "text": "Newer video"},
                {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,BBBB"}},
            ],
        },
    ]
    stripped_history = _strip_historical_media(history)
    assert any(
        isinstance(p, dict) and "video" in str(p.get("text", "")).lower() and "screenshot" not in str(p.get("text", "")).lower()
        for p in stripped_history[1]["content"]
    )

    # Bedrock Converse placeholder (never drops silently or dumps base64)
    converse_blocks = _convert_content_to_converse(video_msg["content"])
    assert any("video" in b.get("text", "").lower() for b in converse_blocks)
    assert all(huge_b64 not in str(b) for b in converse_blocks)

    # Corrupt-image stripping preserves healthy video; broad all-media strip removes video cleanly
    from agent.message_sanitization import _strip_images_from_messages

    san_copy = [dict(video_msg, content=list(video_msg["content"]))]
    assert _messages_carry_images(san_copy) is True
    assert _strip_images_from_messages(san_copy) is False
    assert strip_request_images(SimpleNamespace(session_id=""), san_copy, all_media=True) is True
    assert san_copy[0]["content"] == "Video loaded natively"

    # Trace upload _tool_result_message never dumps base64 for in-memory list content
    trace_msg = _tool_result_message(video_msg, "gemini-3.8-flash", redact=False)
    assert huge_b64 not in str(trace_msg)
    assert {"type": "text", "text": "[video omitted]"} in trace_msg["content"][0]["content"]


def test_evict_stale_outbound_tool_videos_and_bedrock_kwargs_and_auxiliary_mode_preservation(tmp_path, monkeypatch):
    """Outbound eviction labels _multimodal video envelopes as [video removed], Bedrock kwargs strips videos, and video_input_mode=auxiliary preserves historical videos on Gemini 3+."""
    from unittest.mock import MagicMock

    from agent import models_dev
    from agent.chat_completion_helpers import _build_bedrock_kwargs
    from agent.compaction.context_compressor import _strip_images_from_tool_msg, evict_stale_outbound_tool_images
    from agent.runtime_scope import bind_profile_scope

    # 1. _strip_images_from_tool_msg labels _multimodal video envelopes as [video removed], not [screenshot removed]
    vid_env_msg = {"role": "tool", "tool_call_id": "call_env", "content": _video_envelope()}
    stripped_env = _strip_images_from_tool_msg(vid_env_msg)
    assert stripped_env is not None
    assert stripped_env["content"].startswith("[video removed]")
    assert "[screenshot" not in stripped_env["content"]

    # 2. evict_stale_outbound_tool_images retires older 15 MB videos under the 24 MB budget
    blob = "A" * (15 * 1024 * 1024)
    api_msgs = [
        {"role": "tool", "tool_call_id": "v1", "content": [{"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{blob}"}}]},
        {"role": "tool", "tool_call_id": "v2", "content": [{"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{blob}"}}]},
    ]
    pruned = evict_stale_outbound_tool_images(api_msgs)
    assert pruned == 1
    assert api_msgs[0]["content"] == "[video removed to save context]"

    # 3. _build_bedrock_kwargs strips video_url & "video" parts via _prepare_messages_for_non_vision_model
    bedrock_agent = _StubAgent("bedrock", "us.anthropic.claude-sonnet-4-6")
    bedrock_agent.max_tokens = 1024
    captured: dict = {}
    fake_transport = MagicMock()
    fake_transport.build_kwargs.side_effect = lambda **kw: captured.update(kw) or kw
    bedrock_agent._get_transport = lambda: fake_transport
    raw_msgs = [
        {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "video", "video": {"url": "data:video/mp4;base64,AAAA"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "t"}, {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}]},
    ]
    with (
        patch.object(bedrock_agent, "_model_supports_vision", return_value=True),
        patch.object(bedrock_agent, "_model_supports_video", return_value=False),
    ):
        _build_bedrock_kwargs(bedrock_agent, raw_msgs, [], None)
    assert isinstance(captured["messages"][1]["content"], str)
    assert all(p.get("type") != "video" for p in captured["messages"][0]["content"])

    # 4. _model_supports_video stays True on Gemini 3.8 even when agent.video_input_mode is auxiliary
    home = tmp_path / "aux_home"
    home.mkdir()
    (home / "config.yaml").write_text(
        "model:\n  provider: gemini\n  default: gemini-3.8-flash\nagent:\n  video_input_mode: auxiliary\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        models_dev,
        "_models_dev_cache",
        {"google": {"models": {"gemini-3.8-flash": {"modalities": {"input": ["text", "image", "video"], "output": ["text"]}, "tool_call": True}}}},
    )
    monkeypatch.setattr(models_dev, "_models_dev_cache_time", float("inf"))
    gem_agent = _StubAgent("gemini", "gemini-3.8-flash")
    with bind_profile_scope(home):
        assert gem_agent._model_supports_video() is True




def test_413_recovery_strips_video_tool_parts_without_blacklisting_model():
    gemini_agent = _StubAgent("gemini", "gemini-3.8-flash")
    api_messages = [
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [
                {"type": "text", "text": "Video loaded natively"},
                {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
            ],
        }
    ]
    assert ClientLifecycleMixin._api_kwargs_have_image_parts({"messages": api_messages}) is True
    changed = gemini_agent._try_strip_image_parts_from_tool_messages(api_messages, remember_model=False)
    assert changed is True
    assert api_messages[0]["content"] == "Video loaded natively"
    assert ("gemini", "gemini-3.8-flash") not in gemini_agent._no_list_tool_content_models


def test_persistence_trajectory_and_trace_upload_never_leak_base64_video_or_screenshot_marker():
    content = [
        {"type": "text", "text": "Look at this"},
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,HUGEBASE64"}},
    ]

    durable = _durable_content(content)
    assert durable == "Look at this\n[video]"
    assert "[screenshot]" not in durable
    assert "HUGEBASE64" not in durable

    traj_msg = _trajectory_normalize_msg({"role": "tool", "content": content})
    assert traj_msg["content"] == [
        {"type": "text", "text": "Look at this"},
        {"type": "text", "text": "[video]"},
    ]

    trace_block = _part_to_block(content[1], redact=False)
    assert trace_block == {"type": "text", "text": "[video omitted]"}


def test_video_does_not_poison_image_ema_or_vision_rejection_and_preserves_model_defaults(monkeypatch):
    from types import SimpleNamespace
    from agent.compaction.context_accounting import calibrate_from_usage, count_images
    from agent.message_sanitization import record_media_rejection, strip_images_for_rejecting_model

    # 1. Video parts are excluded from count_images so video turns never poison image_token_costs.json EMA
    vid_msgs = [
        {"role": "user", "content": "hi"},
        {"role": "user", "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}]},
    ]
    assert count_images(vid_msgs) == 0
    monkeypatch.setattr("agent.compaction.context_accounting._LEARNED", {})
    monkeypatch.setattr("agent.compaction.context_accounting._LOADED", True)
    ag_ema = SimpleNamespace(
        model="gemini-3-flash-ema-test",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        _usage_anchor={"base_count": 1, "prompt_tokens": 500, "base_msg_ids": []},
    )
    with patch("agent.compaction.context_accounting.anchored_context_tokens", return_value=520), patch("utils.atomic_json_write") as w:
        assert calibrate_from_usage(ag_ema, vid_msgs, prompt_tokens=18_520) is None
        assert not w.called

    # 2. Explicit and generic video rejections mark "video" modality without poisoning _image_rejecting_models
    ag1 = SimpleNamespace(provider="openai", model="gpt-5", _image_rejecting_models=set(), _rejected_media_modalities={})
    assert record_media_rejection(ag1, "400: video is not supported by this model", vid_msgs) == "video"
    assert ag1._image_rejecting_models == set()

    ag2 = SimpleNamespace(provider="openai", model="gpt-5-b", _image_rejecting_models=set(), _rejected_media_modalities={})
    assert record_media_rejection(ag2, "400: multimodal input is not supported", vid_msgs) == "video"
    assert ag2._image_rejecting_models == set()

    # 3. _strip_all_media_from_messages (via strip_images_for_rejecting_model) preserves captionless user turns with accurate labels
    ag3 = SimpleNamespace(provider="openai", model="text-only", _image_rejecting_models={("openai", "text-only")}, _rejected_media_modalities={})
    cap_doc = [{"role": "user", "content": [{"type": "document", "mime_type": "application/pdf", "data": "JVBERi0x"}]}]
    assert strip_images_for_rejecting_model(ag3, cap_doc) is True
    assert len(cap_doc) == 1 and cap_doc[0]["role"] == "user"
    assert "document content removed" in cap_doc[0]["content"].lower()


def test_video_hardening_no_base64_leaks_ema_isolation_and_rejection_isolation():
    """Verify Anthropic/Bedrock no-leak guards, EMA isolation, video rejection isolation, api_mode gating, and models_dev sparse overrides."""
    import base64
    import struct
    from types import SimpleNamespace
    from agent.anthropic_message_convert import _tool_result_content
    from agent.bedrock_adapter import convert_messages_to_converse
    from agent.compaction.context_compressor import evict_stale_outbound_tool_images
    from agent.native_media_routing import supports_video_in_tool_results
    from agent.message_sanitization import record_media_rejection, strip_images_for_rejecting_model
    from agent.model_metadata import _count_image_tokens, estimate_messages_tokens_rough
    from agent.models_dev import _merge_catalog_entry_with_override, get_model_capabilities

    huge_b64 = "V" * 16384
    video_list_tool = {
        "role": "tool",
        "tool_call_id": "call_vid_leak",
        "content": [
            {"type": "text", "text": "Clip attached"},
            {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{huge_b64}"}},
        ],
    }

    # 1. Anthropic list-typed tool_result never falls through to json.dumps(content)
    ant_out = _tool_result_content(video_list_tool)
    assert huge_b64 not in str(ant_out)
    assert "Clip attached" in str(ant_out)

    # 2. Bedrock Converse tool_result (both list and _multimodal dict) never leaks base64
    converse_msgs, _ = convert_messages_to_converse([video_list_tool])
    assert huge_b64 not in str(converse_msgs)
    mm_tool = {"role": "tool", "tool_call_id": "call_mm", "content": _video_envelope()}
    converse_mm, _ = convert_messages_to_converse([mm_tool])
    assert "AAAA" not in str(converse_mm)

    # 3. _count_image_tokens returns 0 for video (never poisons image_token_costs.json EMA);
    #    list-typed user messages with a string api_content sidecar keep their media on the wire (matching _wire_message_shadow)
    assert _count_image_tokens(video_list_tool, 1000) == 0
    assert estimate_messages_tokens_rough([video_list_tool]) >= 1_500
    sidecar_list_msg = {
        "role": "user",
        "content": [{"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{huge_b64}"}}],
        "api_content": "memory delta note",
    }
    assert estimate_messages_tokens_rough([sidecar_list_msg]) >= 1_500
    sidecar_nonlist_msg = {
        "role": "user",
        "content": _video_envelope(),
        "api_content": "text replacement only",
    }
    assert estimate_messages_tokens_rough([sidecar_nonlist_msg]) < 100

    # 4. Video rejection (explicit & generic) never poisons _image_rejecting_models
    agent = SimpleNamespace(
        provider="gemini", model="gemini-3.8-flash", _image_rejecting_models=set(),
    )
    mixed = [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,BBBB"}},
        ]},
    ]
    assert record_media_rejection(agent, "unexpected item type in content", mixed) == "video"
    assert ("gemini", "gemini-3.8-flash") not in agent._image_rejecting_models
    assert strip_images_for_rejecting_model(agent, mixed) is True
    assert [p["type"] for p in mixed[0]["content"]] == ["image_url"]

    # 5. api_mode gating blocks non-native transports even if provider/model look Gemini-like
    assert supports_video_in_tool_results("gemini", "gemini-3.8-flash", {}, api_mode="anthropic_messages") is False
    assert supports_video_in_tool_results("gemini", "gemini-3.8-flash", {}, api_mode="bedrock_converse") is False
    assert supports_video_in_tool_results("gemini", "gemini-3.8-flash", {}, api_mode="codex_responses") is False
    assert supports_video_in_tool_results("gemini", "gemini-3.8-flash", {}) is True
    assert supports_video_in_tool_results(
        "gemini", "gemini-3.8-flash", {}, base_url="https://generativelanguage.googleapis.com/v1",
    ) is True

    # 6. Remote URLs (YouTube video_url / https images) are excluded from inline eviction counts
    from agent.vision_message_prep import extract_media_payloads
    remote_parts = [
        {"type": "video_url", "video_url": {"url": "https://www.youtube.com/watch?v=jNQXAC9IVRw"}},
        {"type": "image_url", "image_url": {"url": "https://example.com/pic.png"}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]
    assert extract_media_payloads(remote_parts, exclude_remote_urls=True) == ["data:image/png;base64,AAAA"]
    assert len(extract_media_payloads(remote_parts, exclude_remote_urls=False)) == 3

    png_100 = b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sII", 13, b"IHDR", 100, 100) + b"\x08\x02\x00\x00\x00" + b"\x00" * 4
    png_url = "data:image/png;base64," + base64.b64encode(png_100).decode("ascii")
    msgs = [
        {"role": "tool", "tool_call_id": f"img_{i}", "content": [{"type": "image_url", "image_url": {"url": png_url}}]}
        for i in range(21)
    ]
    # 105 remote YouTube URLs would exceed OUTBOUND_IMAGE_HARD_LIMIT (100) if not excluded!
    msgs.extend(
        {
            "role": "tool", "tool_call_id": f"yt_{i}",
            "content": [{"type": "video_url", "video_url": {"url": "https://www.youtube.com/watch?v=jNQXAC9IVRw"}}],
        }
        for i in range(105)
    )
    assert evict_stale_outbound_tool_images(msgs) == 0

    # 7. Catalog-miss supports_video override via native_media_routing with strict bool coercion
    from agent.native_media_routing import _lookup_supports_video

    cfg_ov = {
        "model_overrides": {
            "custom-unknown-provider": {
                "custom-vid-model": {"supports_video": True},
                "custom-vid-model-2": {"supports_video": "false"},
            }
        }
    }
    assert _lookup_supports_video("custom-unknown-provider", "custom-vid-model", cfg_ov, allow_network=False) is True
    assert _lookup_supports_video("custom-unknown-provider", "custom-vid-model-2", cfg_ov, allow_network=False) is False


def test_gemini_25_retains_user_turn_video_but_strips_tool_result_video():
    from agent.native_media_routing import supports_video_in_tool_results, supports_video_in_user_turns

    assert supports_video_in_user_turns("gemini", "gemini-2.5-flash", {}) is True
    assert supports_video_in_tool_results("gemini", "gemini-2.5-flash", {}) is False
    assert supports_video_in_user_turns("gemini", "gemini-2.5-flash", {}, api_mode="anthropic_messages") is False

    g25 = _StubAgent("gemini", "gemini-2.5-flash")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Watch this"},
                {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_v1",
            "content": [
                {"type": "text", "text": "Tool video"},
                {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,BBBB"}},
            ],
        },
    ]
    with patch("hermes_cli.config.load_config", return_value={}):
        outbound = g25._prepare_messages_for_non_vision_model(messages)
    assert outbound[0]["content"][1]["type"] == "video_url"
    assert isinstance(outbound[1]["content"], str)
    assert "Tool video" in outbound[1]["content"]


def test_recover_before_classification_hands_native_video_refusal_to_frame_fallback():
    """attach_native_videos refusals must hit recover_video_refused before record_media_rejection."""
    from types import SimpleNamespace
    from agent.turn_recovery import recover_before_classification

    class _BadRequest(Exception):
        def __init__(self, body: str, status_code: int = 400):
            super().__init__(body)
            self.status_code = status_code
            self.body = body

    def _mk_agent(native_video_sent: bool):
        return SimpleNamespace(
            provider="openrouter",
            model="qwen/qwen-vl-max",
            base_url="https://openrouter.ai/api/v1",
            api_mode="chat_completions",
            _native_video_sent=native_video_sent,
            _video_refused_by=set(),
            _image_rejecting_models=set(),
            _rejected_media_modalities={},
            log_prefix="",
            quiet_mode=True,
            _vprint=lambda *a, **k: None,
        )

    api_msgs = [{"role": "user", "content": [{"type": "text", "text": "[Video frames from /tmp/a.mp4 | 2 frames]"}, {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}]}]
    wire_kwargs = {"messages": [{"role": "user", "content": [
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
        {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "mp3"}},
    ]}]}

    # 1. Explicit video_url rejection with _native_video_sent=True -> falls back to frames, no modality poison
    ag1 = _mk_agent(True)
    rec1, _ = recover_before_classification(ag1, _BadRequest("video_url is not supported"), messages=api_msgs, api_messages=api_msgs, api_kwargs=wire_kwargs, active_system_prompt="")
    assert rec1 is True
    assert ("openrouter", "qwen/qwen-vl-max", "https://openrouter.ai/api/v1") in ag1._video_refused_by
    assert ag1._native_video_sent is False
    assert ag1._rejected_media_modalities == {}

    # 2. Generic rejection ("unexpected item type in content") with _native_video_sent=True does NOT poison audio
    ag2 = _mk_agent(True)
    rec2, _ = recover_before_classification(ag2, _BadRequest("unexpected item type in content"), messages=api_msgs, api_messages=api_msgs, api_kwargs=wire_kwargs, active_system_prompt="")
    assert rec2 is True
    assert ("openrouter", "qwen/qwen-vl-max", "https://openrouter.ai/api/v1") in ag2._video_refused_by
    assert ag2._rejected_media_modalities == {}

    # 3. Non-native_video rejection (_native_video_sent=False) still uses record_media_rejection
    ag3 = _mk_agent(False)
    rec3, _ = recover_before_classification(ag3, _BadRequest("video_url is not supported"), messages=api_msgs, api_messages=api_msgs, api_kwargs=wire_kwargs, active_system_prompt="")
    assert rec3 is True
    assert ag3._video_refused_by == set()
    assert ag3._rejected_media_modalities == {("openrouter", "qwen/qwen-vl-max"): {"video"}}


def test_normalize_youtube_url_handles_malformed_ports_and_ipv6_without_raising():
    """Malformed ports, bracketed IPv6 URLs, and percent-encoded newlines/whitespace return None."""
    from agent.gemini_urls import normalize_youtube_url

    assert normalize_youtube_url("https://youtube.com:abc/watch?v=dQw4w9WgXcQ") is None
    assert normalize_youtube_url("https://[::1/watch?v=dQw4w9WgXcQ") is None
    assert normalize_youtube_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ%0A") is None
    assert normalize_youtube_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ%20") is None
    assert normalize_youtube_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def test_audit_regressions_video_cost_remote_eviction_typed_ask_codex_anthropic_and_recovery():
    """Regression coverage for P1-1, P1-2, P1-4, P1-8, P2-1, P2-2, and P2-3."""
    import base64
    import struct
    from types import SimpleNamespace
    from agent.anthropic_message_convert import convert_messages_to_anthropic
    from agent.chat_completion_helpers import _payload_chars
    from agent.codex_responses_adapter import (
        CodexUnsupportedVideoError,
        NativeReplayRoute,
        _chat_messages_to_responses_input,
        native_responses_replay_items,
    )
    from agent.compaction.context_accounting import calibrate_from_usage, capture_usage_anchor
    from agent.compaction.media import evict_stale_outbound_tool_images
    from agent.model_metadata import estimate_messages_tokens_rough
    from agent.model_metadata_token_memo import estimate_non_image_media_tokens
    from agent.turn_recovery import recover_before_classification
    from session_rules.typed_ask import typed_ask_view

    # P1-1: video_url gets 32x frame budget, never shadowed by _ALL_MEDIA_PART_TYPES 1x image cost
    assert _payload_chars({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}, 1500) == 1500 * 4 * 32

    # P1-2a: multimodal user turn + memory-delta string api_content keeps non-image estimate & blocks EMA poisoning
    tiny_png = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32).decode()
    pdf_b64 = base64.b64encode(b"%PDF-1.4\n" + b"x" * 200_000 + b"\n%%EOF\n").decode()
    base_msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]
    anchor = capture_usage_anchor(100, 10, base_msgs)
    mm_sidecar = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Compare"},
            {"type": "image_url", "image_url": {"url": tiny_png}},
            {"type": "document", "mime_type": "application/pdf", "data": pdf_b64},
        ],
        "api_content": "<memory-delta>remember X</memory-delta>",
    }
    assert estimate_non_image_media_tokens(mm_sidecar) > 0
    ag_ema = SimpleNamespace(model="gemini-3-pro", base_url="", _usage_anchor=anchor)
    assert calibrate_from_usage(ag_ema, base_msgs + [mm_sidecar], prompt_tokens=15_000) is None

    # P1-2b: mixed input_audio + raw Gemini audio part prices both without dropping the raw audio part
    wav = b"RIFF" + struct.pack("<I", 36 + 8000) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 8000, 8000, 1, 8) + b"data" + struct.pack("<I", 8000) + b"\x80" * 8000
    raw_aud_b64 = base64.b64encode(b"x" * (512 * 1024)).decode()
    mixed_aud = {
        "role": "user",
        "content": [
            {"type": "input_audio", "input_audio": {"data": base64.b64encode(wav).decode(), "format": "wav"}},
            {"type": "audio", "mime_type": "audio/mpeg", "data": raw_aud_b64},
        ],
    }
    assert estimate_messages_tokens_rough([mixed_aud]) >= 1_000

    # P1-4: remote https:// image URLs count toward the 20-image ceiling and evict tool carriers
    msgs_remote = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"https://example.com/u{i}.png"}} for i in range(15)]},
    ] + [
        {"role": "tool", "tool_call_id": f"t{i}", "content": [{"type": "text", "text": f"s{i}"}, {"type": "image_url", "image_url": {"url": f"https://example.com/t{i}.png"}}]}
        for i in range(15)
    ]
    retired: set[str] = set()
    assert evict_stale_outbound_tool_images(msgs_remote, retired_ids=retired) > 0
    assert retired

    # P1-8: typed_ask_view preserves native document/video/audio parts and flattened markers (incl. captionless PDF)
    doc_part = {"type": "document", "mime_type": "application/pdf", "data": "JVBERi0="}
    mem_part = {"type": "text", "text": "<memory-context>recalled</memory-context>"}
    view_list = typed_ask_view({
        "role": "user",
        "content": [{"type": "text", "text": "Summarize"}, doc_part, mem_part],
        "display_metadata": {"typed_ask": "Summarize"},
    })
    assert view_list is not None and view_list["content"] == [{"type": "text", "text": "Summarize"}, doc_part]
    view_captionless = typed_ask_view({
        "role": "user",
        "content": [doc_part, mem_part],
        "display_metadata": {"typed_ask": ""},
    })
    assert view_captionless is not None and view_captionless["content"] == [doc_part]
    view_flat = typed_ask_view({
        "role": "user",
        "content": "Summarize\n[document: spec[v2].pdf]\n[video]\n[audio omitted: not kept in saved history]\n<memory-context>x</memory-context>",
        "display_metadata": {"typed_ask": "Summarize"},
    })
    assert view_flat is not None
    assert view_flat["content"] == "Summarize\n[document: spec[v2].pdf]\n[video]\n[audio omitted: not kept in saved history]"

    # P2-1: Codex audio_url converts cleanly (never silently dropped) & preflight replay handles historical video_url
    codex_au = _chat_messages_to_responses_input([
        {"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": "https://example.com/a.mp3"}}]},
    ])
    assert "audio omitted" in str(codex_au).lower()
    hist_vid = [{"role": "user", "content": [{"type": "text", "text": "Check"}, {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}]}]
    try:
        _chat_messages_to_responses_input(hist_vid)
        raise AssertionError("direct Codex send must still reject video_url")
    except CodexUnsupportedVideoError:
        pass
    route = NativeReplayRoute(False, False, False, "openai", "gpt-5")
    replay_items = native_responses_replay_items(route, hist_vid)
    assert replay_items is not None and any("video omitted" in str(it).lower() for it in replay_items)

    # P2-2: Anthropic blank-text scrubbing relocates cache_control onto surviving document block
    _, ant_msgs = convert_messages_to_anthropic([
        {"role": "user", "content": [
            {"type": "document", "mime_type": "application/pdf", "data": base64.b64encode(b"%PDF-1.4\n%%EOF\n").decode()},
            {"type": "text", "text": "   ", "cache_control": {"type": "ephemeral"}},
        ]},
    ], base_url="https://api.anthropic.com", model="claude-sonnet-4-6")
    assert ant_msgs[0]["content"][0]["type"] == "document"
    assert ant_msgs[0]["content"][0].get("cache_control") == {"type": "ephemeral"}

    # P2-3: corrupt-image phrase on an image-free video request falls through to record_media_rejection
    class _ComboErr(Exception):
        status_code = 400
        body = "failed to decode image; video_url is not supported"

    ag_fall = SimpleNamespace(
        provider="openai", model="gpt-5", base_url="", api_mode="chat_completions",
        _native_video_sent=False, _video_refused_by=set(), _image_rejecting_models=set(),
        _rejected_media_modalities={}, log_prefix="", quiet_mode=True, _vprint=lambda *a, **k: None,
    )
    vid_only = [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}]}]
    retried, _ = recover_before_classification(
        ag_fall, _ComboErr(), messages=vid_only, api_messages=vid_only, api_kwargs={"messages": vid_only}, active_system_prompt="",
    )
    assert retried is True
    assert ag_fall._rejected_media_modalities == {("openai", "gpt-5"): {"video"}}


def test_evict_excludes_user_pdf_from_reserved_bytes_and_flattens_non_image_strip():
    """Turn-1 huge user PDF never starves tool-image budget; older tool clips still retire under pressure; non-image strip flattens."""
    from agent.compaction.media import _strip_images_from_tool_msg, evict_stale_outbound_tool_images

    # 1. 19.5 MiB Turn-1 user PDF must not evict a fresh 1x1 PNG tool screenshot (or latch retired_ids)
    pdf_blob = "B" * (19 * 1024 * 1024 + 512 * 1024)
    tiny_png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    retired: set[str] = set()
    msgs_pdf = [
        {"role": "user", "content": [{"type": "document", "mime_type": "application/pdf", "data": pdf_blob}]},
        {"role": "assistant", "tool_calls": [{"id": "tc_new", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "tc_new", "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{tiny_png}"}}]},
    ]
    assert evict_stale_outbound_tool_images(msgs_pdf, retired_ids=retired) == 0
    assert retired == set()
    assert msgs_pdf[2]["content"][0]["type"] == "image_url"

    # 2. Older tool video still retires when newer tool video fits within the 24 MB budget
    vid_blob = "D" * (15 * 1024 * 1024)
    msgs_rounds = [
        {"role": "user", "content": "Analyze clips"},
        {"role": "assistant", "tool_calls": [{"id": "old1", "type": "function", "function": {"name": "x", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "old1", "content": [{"type": "text", "text": "old"}, {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{vid_blob}"}}]},
        {"role": "assistant", "tool_calls": [{"id": "new1", "type": "function", "function": {"name": "x", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "new1", "content": [{"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{vid_blob}"}}]},
    ]
    pruned = evict_stale_outbound_tool_images(msgs_rounds)
    assert pruned == 1
    assert isinstance(msgs_rounds[2]["content"], str) and "old" in msgs_rounds[2]["content"]
    assert msgs_rounds[4]["content"][0]["type"] == "video_url"

    # 3. _strip_images_from_tool_msg flattens non-image tool lists without cache_control, preserves lists with cache_control
    stripped_plain = _strip_images_from_tool_msg({
        "role": "tool", "tool_call_id": "p1",
        "content": [{"type": "text", "text": "summary"}, {"type": "document", "mime_type": "application/pdf", "data": "JVBERi0="}],
    })
    assert stripped_plain is not None and isinstance(stripped_plain["content"], str) and "summary" in stripped_plain["content"]
    stripped_cc = _strip_images_from_tool_msg({
        "role": "tool", "tool_call_id": "p2",
        "content": [{"type": "text", "text": "summary", "cache_control": {"type": "ephemeral"}}, {"type": "document", "mime_type": "application/pdf", "data": "JVBERi0="}],
    })
    assert stripped_cc is not None and isinstance(stripped_cc["content"], list)
