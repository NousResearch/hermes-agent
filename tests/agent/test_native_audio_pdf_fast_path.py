"""Contract tests for native Audio & Document (PDF/Office) support across agent/wire adapters."""
from __future__ import annotations

import base64
from unittest.mock import patch

from agent.anthropic_message_convert import (
    _convert_content_part_to_anthropic,
    convert_messages_to_anthropic,
)
from agent.bedrock_adapter import convert_messages_to_converse
from agent.codex_responses_adapter import _chat_content_to_responses_parts
from agent.compaction.context_compressor import (
    _strip_images_from_tool_msg,
    evict_stale_outbound_tool_images,
)
from agent.native_media_routing import (
    decide_audio_input_mode,
    decide_pdf_input_mode,
    decide_video_input_mode,
    supports_audio_in_tool_results,
    supports_pdf_in_tool_results,
)
from agent.message_sanitization import record_media_rejection, strip_images_for_rejecting_model
from agent.model_metadata import _count_image_tokens, _estimate_message_tokens_without_images
from agent.models_dev import ModelInfo
from agent.trace_upload import _part_to_block
from agent.vision_message_prep import VisionMessagePrepMixin
from session_rules.turns import _durable_content, is_content_blank

_TINY_PDF = (
    b"%PDF-1.4\n1 0 obj << /Type /Catalog >> endobj\ntrailer << /Root 1 0 R >>\n%%EOF\n"
)
_TINY_PDF_B64 = base64.b64encode(_TINY_PDF).decode("ascii")
_TINY_WAV_B64 = base64.b64encode(b"RIFF\x24\x00\x00\x00WAVEfmt ").decode("ascii")
# Valid 1x1 PNG header so image_eviction_policy.images_all_within_many_image_limit reads dimensions (1x1 <= 2000).
_TINY_1X1_PNG_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


class _DummyAgent(VisionMessagePrepMixin):
    def __init__(
        self,
        *,
        vision=False,
        video=False,
        audio=False,
        doc=False,
        provider="openai",
        model="gpt-4o",
        api_mode="chat_completions",
    ):
        self._v = vision
        self._vid = video
        self._aud = audio
        self._doc = doc
        self.provider = provider
        self.model = model
        self.api_mode = api_mode
        self.base_url = ""
        self.requested_provider = provider
        self._no_list_tool_content_models = set()
        self._image_rejecting_models = set()

    def _model_supports_vision(self) -> bool:
        return self._v

    def _model_supports_video(self) -> bool:
        return self._vid

    def _model_supports_audio(self) -> bool:
        return self._aud

    def _model_supports_document(self) -> bool:
        return self._doc


def test_session_rules_audio_and_document_persistence_and_non_blank():
    audio_msg = [{"type": "input_audio", "input_audio": {"data": _TINY_WAV_B64, "format": "wav"}}]
    doc_msg = [{"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64, "filename": "spec.pdf"}]
    assert is_content_blank(audio_msg) is False
    assert is_content_blank(doc_msg) is False
    assert _durable_content(audio_msg) == "[audio omitted: not kept in saved history]"
    assert _durable_content(doc_msg) == "[document: spec.pdf]"


def test_models_dev_modality_overrides_generalized():
    info = ModelInfo(id="m", name="m", family="", provider_id="google", input_modalities=("text", "audio", "pdf"))
    assert info.supports_audio_input() is True
    assert info.supports_pdf() is True
    assert info.supports_video_input() is False


def test_option_a_review_regressions_video_swap_openrouter_and_auxiliary_alias():
    """Pins Critical #1 (PDF/YouTube survives native_video._swap), Critical #2 (non-Gemini chat_completions
    keeps inline data:video/mp4 swapped by attach_native_videos while stripping YouTube), and Critical #3
    (media_input coerces legacy 'auxiliary' mode to 'text')."""
    from agent.media_input import VIDEO_GROUP_LABEL_PREFIX, decide_media_input_mode
    from agent.native_media_refs import attach_native_media_parts
    from agent.native_video import _swap

    # Critical #1: PDF + YouTube appended onto a message carrying an upstream VIDEO_GROUP stay BEFORE the group
    video_group_msg = [
        {"type": "text", "text": "Inspect both"},
        {"type": "text", "text": f"{VIDEO_GROUP_LABEL_PREFIX}/tmp/clip.mp4 | 4 frames; soundtrack]"},
        {"type": "image_url", "image_url": {"url": _TINY_1X1_PNG_URL}},
    ]
    pdf_part = {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64, "filename": "spec.pdf"}
    yt_part = {"type": "video_url", "video_url": {"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}}
    merged = attach_native_media_parts(video_group_msg, [pdf_part, yt_part], ["[Attached PDF natively: spec.pdf]"])
    group_idx = next(i for i, p in enumerate(merged) if str(p.get("text", "")).startswith(VIDEO_GROUP_LABEL_PREFIX))
    swapped = _swap(merged, {group_idx: ("/tmp/clip.mp4", "data:video/mp4;base64,AAAAGGZ0eXBtcDQy")})
    types_after_swap = [p["type"] for p in swapped]
    assert "document" in types_after_swap
    assert any(p.get("type") == "video_url" and "youtube.com" in p["video_url"]["url"] for p in swapped)
    assert any(p.get("type") == "video_url" and p["video_url"]["url"].startswith("data:video/mp4;base64,") for p in swapped)

    # Critical #2: OpenRouter / Nous Portal chat_completions keeps data:video/mp4 while stripping YouTube URLs
    class _PortalVideoAgent(VisionMessagePrepMixin):
        provider = "openrouter"
        model = "qwen/qwen-vl-max"
        api_mode = "chat_completions"
        base_url = "https://openrouter.ai/api/v1"
        requested_provider = "openrouter"
        _no_list_tool_content_models = set()

    portal = _PortalVideoAgent()
    msg_portal = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "Watch"},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
            {"type": "video_url", "video_url": {"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}},
        ],
    }]
    with (
        patch("hermes_cli.config.load_config", return_value={}),
        patch("agent.native_video.route_takes_video", return_value=True),
    ):
        prepared = portal._prepare_messages_for_non_vision_model(msg_portal)
    assert prepared[0]["content"][1] == {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}
    assert prepared[0]["content"][2]["type"] == "text" and "omitted" in prepared[0]["content"][2]["text"].lower()

    # Critical #3: upstream media_input coerces legacy 'auxiliary' mode to 'text'
    cfg_aux = {
        "model": {"default": "gpt-6.3-astra", "provider": "openai-codex", "supports_audio": True},
        "agent": {"audio_input_mode": "auxiliary", "video_input_mode": "auxiliary"},
    }
    with patch("agent.image_routing._lookup_supports_vision", return_value=True):
        assert decide_media_input_mode("audio", "openai-codex", "gpt-6.3-astra", cfg_aux, api_mode="codex_responses") == "text"
        assert decide_media_input_mode("video", "openai-codex", "gpt-6.3-astra", cfg_aux, api_mode="codex_responses") == "text"


def test_image_routing_audio_and_pdf_modes_and_gemini_auto():
    cfg_native = {"agent": {"audio_input_mode": "native", "pdf_input_mode": "native", "video_input_mode": "native"}}
    cfg_text = {"agent": {"audio_input_mode": "text", "pdf_input_mode": "auxiliary", "video_input_mode": "auxiliary"}}
    assert decide_audio_input_mode("gemini", "gemini-4-neon", cfg_native, allow_network=False) == "native"
    assert decide_pdf_input_mode("gemini", "gemini-4-neon", cfg_native, allow_network=False) == "native"
    assert decide_video_input_mode("gemini", "gemini-4-neon", cfg_native, allow_network=False) == "native"
    assert decide_audio_input_mode("gemini", "gemini-4-neon", cfg_text, allow_network=False) == "text"
    assert decide_pdf_input_mode("gemini", "gemini-4-neon", cfg_text, allow_network=False) == "text"
    assert decide_video_input_mode("gemini", "gemini-4-neon", cfg_text, allow_network=False) == "text"
    assert supports_audio_in_tool_results("gemini", "gemini-3.5-flash", {}) is True
    assert supports_pdf_in_tool_results("gemini", "gemini-3.5-flash", {}) is True
    assert supports_pdf_in_tool_results("gemini", "gemini-4-neon", {}) is True
    assert supports_pdf_in_tool_results("gemini", "gemini-2.5-pro", {}) is False

    # Empty config {} -> default "auto" mode activates native audio & PDF on gemini/gemini-4-neon
    assert decide_audio_input_mode("gemini", "gemini-4-neon", {}, allow_network=False) == "native"
    assert decide_pdf_input_mode("gemini", "gemini-4-neon", {}, allow_network=False) == "native"
    override_cfg = {"model_overrides": {"gemini": {"gemini-4-neon": {"supports_pdf": False, "supports_audio": False}}}}
    assert decide_audio_input_mode("gemini", "gemini-4-neon", override_cfg, allow_network=False) == "text"
    assert decide_pdf_input_mode("gemini", "gemini-4-neon", override_cfg, allow_network=False) == "text"


def test_cross_provider_stripping_anthropic_codex_bedrock_and_user_vs_tool_gating():
    # DeepSeek (non-multimodal) strips tool-result PDFs and flattens role: "tool"
    ds = _DummyAgent(vision=True, video=False, audio=False, doc=False, provider="deepseek", model="deepseek-chat")
    env = {
        "_multimodal": True,
        "content": [
            {"type": "text", "text": "Attached PDF"},
            {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64},
        ],
        "text_summary": "PDF summary fallback",
    }
    assert ds._tool_result_content_for_active_model("read_file", env) == "PDF summary fallback"
    msgs = [
        {
            "role": "tool",
            "tool_call_id": "t1",
            "content": [
                {"type": "text", "text": "Read PDF"},
                {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64},
            ],
        }
    ]
    out = ds._prepare_messages_for_non_vision_model(msgs)
    assert isinstance(out[0]["content"], str) and "omitted" in out[0]["content"].lower()
    assert isinstance(msgs[0]["content"], list)

    # Anthropic user-turn PDF pass-through vs tool-result PDF downgrade (real VisionMessagePrepMixin methods)
    class _AnthropicAgent(VisionMessagePrepMixin):
        provider = "anthropic"
        model = "claude-sonnet-4-5"
        api_mode = "anthropic_messages"
        base_url = ""
        requested_provider = "anthropic"
        _no_list_tool_content_models = set()

    ant = _AnthropicAgent()
    with patch("hermes_cli.config.load_config", return_value={}):
        assert ant._model_supports_document() is True
        assert ant._model_supports_document_in_tool_results() is False
        history = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Summarize"},
                    {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64},
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "t1",
                "content": [
                    {"type": "text", "text": "From tool"},
                    {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64},
                ],
            },
        ]
        prepared = ant._prepare_messages_for_non_vision_model(history)
        assert prepared[0]["content"][1]["type"] == "document"
        assert isinstance(prepared[1]["content"], str) and "omitted" in prepared[1]["content"].lower()
        _, ant_msgs = convert_messages_to_anthropic([prepared[0]])
        assert ant_msgs[0]["content"][1]["type"] == "document"
        assert ant_msgs[0]["content"][1]["source"]["media_type"] == "application/pdf"

    # Gemini 2.5 Pro with models.dev audio+pdf support: keeps user-turn audio/PDF, downgrades tool results
    class _Gemini25Agent(VisionMessagePrepMixin):
        provider = "gemini"
        model = "gemini-2.5-pro"
        api_mode = "chat_completions"
        base_url = ""
        requested_provider = "gemini"
        _no_list_tool_content_models = set()

    g25 = _Gemini25Agent()
    info_25 = ModelInfo(id="gemini-2.5-pro", name="gemini-2.5-pro", family="gemini", provider_id="google", input_modalities=("text", "image", "audio", "pdf"))
    with (
        patch("hermes_cli.config.load_config", return_value={}),
        patch("agent.models_dev.get_model_info", return_value=info_25),
    ):
        assert g25._model_supports_audio() is True
        assert g25._model_supports_document() is True
        assert g25._model_supports_audio_in_tool_results() is False
        assert g25._model_supports_document_in_tool_results() is False

    # Anthropic strips whitespace in PDF base64 and never passes raw input_audio
    assert _convert_content_part_to_anthropic({"type": "input_audio", "input_audio": {"data": _TINY_WAV_B64, "format": "wav"}}) == {
        "type": "text", "text": "[audio omitted — unsupported by Anthropic]"
    }
    pdf_blk = _convert_content_part_to_anthropic(
        {"type": "document", "mime_type": "application/pdf", "data": f"{_TINY_PDF_B64[:8]}\n{_TINY_PDF_B64[8:]}"}
    )
    assert pdf_blk["type"] == "document" and "\n" not in pdf_blk["source"]["data"]

    # Codex Responses passes input_audio natively (#169673) and converts document to an explicit omission note
    codex_parts = _chat_content_to_responses_parts([
        {"type": "input_audio", "input_audio": {"data": _TINY_WAV_B64, "format": "wav"}},
        {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64},
    ])
    assert codex_parts == [
        {"type": "input_audio", "audio_url": f"data:audio/wav;base64,{_TINY_WAV_B64}"},
        {"type": "input_text", "text": "[document omitted — unsupported by Codex Responses]"},
    ]

    # Bedrock role: "tool" never dumps raw base64 JSON
    _, converse = convert_messages_to_converse(msgs)
    tool_text = converse[0]["content"][0]["toolResult"]["content"][0]["text"]
    assert _TINY_PDF_B64 not in tool_text and "[document]" in tool_text


def test_per_modality_rejection_never_poisons_vision():
    agent = _DummyAgent(vision=True, video=False, audio=False, doc=True, provider="custom", model="m1")
    pdf_only_msgs = [
        {"role": "user", "content": [{"type": "text", "text": "Read"}, {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64}]}
    ]
    # Generic "unexpected item type in content" on a PDF-only message must mark "document", NEVER _image_rejecting_models
    assert record_media_rejection(agent, "unexpected item type in content", pdf_only_msgs) == "document"
    assert agent._image_rejecting_models == set()

    # Audio-specific rejection marks "audio" only
    audio_msgs = [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": _TINY_WAV_B64, "format": "wav"}}]}]
    assert record_media_rejection(agent, "audio input is not supported", audio_msgs) == "audio"
    assert agent._image_rejecting_models == set()

    # Subsequent mixed message keeps images intact while stripping rejected PDF/audio
    mixed = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "check"},
            {"type": "image_url", "image_url": {"url": _TINY_1X1_PNG_URL}},
            {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64},
            {"type": "input_audio", "input_audio": {"data": _TINY_WAV_B64, "format": "wav"}},
        ],
    }]
    assert strip_images_for_rejecting_model(agent, mixed) is True
    assert [p["type"] for p in mixed[0]["content"]] == ["text", "image_url"]


def test_token_estimation_traces_and_many_image_safe_eviction():
    big_b64 = "A" * 400_000
    msg = {
        "role": "user",
        "content": [
            {"type": "text", "text": "Check this"},
            {"type": "document", "mime_type": "application/pdf", "data": big_b64, "filename": "huge.pdf"},
        ],
    }
    # Stripped in wire shadow (not 100K fake tokens) + conservative non-EMA floor (>= 1500)
    est = _estimate_message_tokens_without_images(msg)
    assert 1_500 <= est < 5_000
    # _count_image_tokens stays strictly image/video so image_token_cost EMA is never poisoned
    assert _count_image_tokens(msg, 1) == 0

    assert _part_to_block({"type": "document", "data": big_b64}, False) == {"type": "text", "text": "[document omitted]"}
    assert _part_to_block({"type": "input_audio", "data": big_b64}, False) == {"type": "text", "text": "[audio omitted]"}

    stripped = _strip_images_from_tool_msg({
        "role": "tool",
        "tool_call_id": "t1",
        "content": {
            "_multimodal": True,
            "meta": {"native_document": True},
            "content": [{"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64}],
            "text_summary": "Attached PDF",
        },
    })
    assert stripped is not None and "[document removed]" in stripped["content"]

    # >20 small valid PNGs + bare-base64 PDF must keep many_image_safe=True (cap 100, so 21 images are NOT evicted)
    api_messages = [
        {
            "role": "user",
            "content": [{"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64}],
        },
        *[
            {
                "role": "tool",
                "tool_call_id": f"c{i}",
                "content": [{"type": "image_url", "image_url": {"url": _TINY_1X1_PNG_URL}}],
            }
            for i in range(21)
        ],
    ]
    assert evict_stale_outbound_tool_images(api_messages) == 0


def test_bedrock_user_turn_omission_anthropic_gemini_parity_and_user_turn_helpers():
    from agent.native_media_routing import supports_audio_in_user_turns, supports_pdf_in_user_turns

    # User-turn helpers allow Anthropic (PDF) and Gemini 2.5 (audio & PDF) while tool-result gating stays Gemini 3+
    assert supports_pdf_in_user_turns("anthropic", "claude-sonnet-4-5", {}, api_mode="anthropic_messages") is True
    assert supports_pdf_in_tool_results("anthropic", "claude-sonnet-4-5", {}) is False
    assert supports_pdf_in_user_turns("gemini", "gemini-2.5-pro", {}) is True
    assert supports_audio_in_user_turns("gemini", "gemini-2.5-pro", {}) is True
    assert supports_audio_in_tool_results("gemini", "gemini-2.5-pro", {}) is False

    # Bedrock Converse user turns emit explicit omission text for audio/document (never silently dropped to "(empty)")
    _, converse_user = convert_messages_to_converse([{
        "role": "user",
        "content": [
            {"type": "input_audio", "input_audio": {"data": _TINY_WAV_B64, "format": "wav"}},
            {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64},
        ],
    }])
    converse_texts = [b["text"] for b in converse_user[0]["content"]]
    assert any("audio" in t.lower() and "omitted" in t.lower() for t in converse_texts)
    assert any("document" in t.lower() and "omitted" in t.lower() for t in converse_texts)

    # Bedrock Converse VisionMessagePrep strips user-turn PDFs even if models.dev advertises pdf support
    class _BedrockConverseAgent(VisionMessagePrepMixin):
        provider = "bedrock"
        model = "anthropic.claude-sonnet-4-5"
        api_mode = "bedrock_converse"
        base_url = ""
        requested_provider = "bedrock"
        _no_list_tool_content_models = set()

    bc = _BedrockConverseAgent()
    with patch("hermes_cli.config.load_config", return_value={}):
        assert bc._model_supports_document() is False
        assert bc._model_supports_audio() is False

    # Anthropic converter rejects malformed base64 PDFs instead of passing invalid payloads
    assert _convert_content_part_to_anthropic(
        {"type": "document", "mime_type": "application/pdf", "data": "not!valid!b64"}
    ) == {"type": "text", "text": "[document omitted — unsupported by Anthropic]"}

    # Per-modality rejection preserves media-only user turns as a placeholder instead of deleting them
    agent = _DummyAgent(vision=True, video=False, audio=False, doc=True, provider="custom", model="m-user-only")
    pdf_only = [{"role": "user", "content": [{"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64}]}]
    assert record_media_rejection(agent, "pdf input is not supported", pdf_only) == "document"
    assert strip_images_for_rejecting_model(agent, pdf_only) is True
    assert len(pdf_only) == 1 and pdf_only[0]["role"] == "user"
    assert isinstance(pdf_only[0]["content"], str) and "document content removed" in pdf_only[0]["content"].lower()


def test_chat_completions_transport_gating_mixed_rejection_and_corrupt_image_isolation():
    from agent.message_sanitization import _strip_images_from_messages

    # 1. Chat Completions route whose models.dev entry declares audio+pdf MUST still strip raw Gemini-shaped
    #    {type: "audio"|"document", mime_type, data} parts (Chat Completions does not accept that wire schema).
    class _OpenAIChatAgent(VisionMessagePrepMixin):
        provider = "openai"
        model = "gpt-4o-audio-preview"
        api_mode = "chat_completions"
        base_url = "https://api.openai.com/v1"
        requested_provider = "openai"
        _no_list_tool_content_models = set()

    oa = _OpenAIChatAgent()
    info_all = ModelInfo(id="gpt-4o-audio-preview", name="gpt-4o-audio-preview", family="gpt-4o", provider_id="openai", input_modalities=("text", "image", "audio", "pdf"))
    with (
        patch("hermes_cli.config.load_config", return_value={}),
        patch("agent.models_dev.get_model_info", return_value=info_all),
    ):
        assert oa._model_supports_raw_gemini_audio() is False
        assert oa._model_supports_document() is False
        raw_user = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Inspect these"},
                {"type": "audio", "mime_type": "audio/wav", "data": _TINY_WAV_B64},
                {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64},
            ],
        }]
        prepared = oa._prepare_messages_for_non_vision_model(raw_user)
        part_types = [p["type"] for p in prepared[0]["content"]]
        assert part_types == ["text", "text", "text"]
        assert "audio" in prepared[0]["content"][1]["text"].lower()
        assert "document" in prepared[0]["content"][2]["text"].lower()

    # 2. Generic "unexpected item type in content" on mixed image+audio+document must NOT poison vision
    #    on the first failure: strip audio/document first, keeping image intact for retry.
    mixed_agent = _DummyAgent(vision=True, video=False, audio=True, doc=True, provider="dashscope", model="qwen-vl")
    mixed_msgs = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "check"},
            {"type": "image_url", "image_url": {"url": _TINY_1X1_PNG_URL}},
            {"type": "audio", "mime_type": "audio/wav", "data": _TINY_WAV_B64},
            {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64},
        ],
    }]
    assert record_media_rejection(mixed_agent, "unexpected item type in content", mixed_msgs) == "audio/document"
    assert mixed_agent._image_rejecting_models == set()
    retry_copy = [dict(mixed_msgs[0], content=list(mixed_msgs[0]["content"]))]
    assert strip_images_for_rejecting_model(mixed_agent, retry_copy) is True
    assert [p["type"] for p in retry_copy[0]["content"]] == ["text", "image_url"]
    # If the image-only retry STILL fails with the same generic error, then mark image-rejecting
    assert record_media_rejection(mixed_agent, "unexpected item type in content", retry_copy) == "image"
    assert ("dashscope", "qwen-vl") in mixed_agent._image_rejecting_models

    # 3. _strip_images_from_messages (used for corrupt-image retry) removes ONLY images, keeping healthy media intact
    corrupt_retry = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "mixed"},
            {"type": "image_url", "image_url": {"url": _TINY_1X1_PNG_URL}},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
            {"type": "audio", "mime_type": "audio/wav", "data": _TINY_WAV_B64},
            {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64},
        ],
    }]
    assert _strip_images_from_messages(corrupt_retry) is True
    assert [p["type"] for p in corrupt_retry[0]["content"]] == ["text", "video_url", "audio", "document"]


def test_tool_result_base64_leak_guard_anthropic_and_bedrock():
    big_pdf = _TINY_PDF_B64 + "A" * 2000
    # 1. Anthropic list-typed tool result with document/audio/video (no image) never falls through to json.dumps
    for part, expected in (
        ({"type": "document", "mime_type": "application/pdf", "data": big_pdf}, "document omitted"),
        ({"type": "audio", "mime_type": "audio/mpeg", "data": big_pdf}, "audio omitted"),
        ({"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{big_pdf}"}}, "video omitted"),
    ):
        _, am = convert_messages_to_anthropic([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "Header"}, part]},
        ])
        tr_content = am[-1]["content"][0]["content"]
        assert isinstance(tr_content, str)
        assert big_pdf not in tr_content
        assert "Header" in tr_content and expected in tr_content.lower()

    # 2. Bedrock Converse tool result with _multimodal dict uses _durable_content instead of json.dumps
    _, bm = convert_messages_to_converse([
        {"role": "user", "content": "hi"},
        {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": {
            "_multimodal": True,
            "text_summary": "Attached PDF summary",
            "content": [{"type": "document", "mime_type": "application/pdf", "data": big_pdf}],
        }},
    ])
    tr_text = bm[-1]["content"][0]["toolResult"]["content"][0]["text"]
    assert big_pdf not in tr_text and "Attached PDF summary" in tr_text


def test_models_dev_sparse_modality_override_and_bool_string_coercion():
    from agent.native_media_routing import _lookup_supports_audio, _lookup_supports_pdf, _lookup_supports_video

    # Explicit model_overrides flags resolve cleanly through native_media_routing without patching models_dev.py
    cfg_aud = {"model_overrides": {"custom": {"unk-model": {"supports_audio": True}}}}
    assert _lookup_supports_audio("custom", "unk-model", cfg_aud, allow_network=False) is True
    assert _lookup_supports_video("custom", "unk-model", cfg_aud, allow_network=False) is None
    assert _lookup_supports_pdf("custom", "unk-model", cfg_aud, allow_network=False) is None

    # Setting supports_vision=True on an unindexed Gemini model preserves Gemini audio/PDF fallbacks
    cfg_vis = {"model_overrides": {"gemini": {"gemini-99-unk": {"supports_vision": True}}}}
    assert _lookup_supports_audio("gemini", "gemini-99-unk", cfg_vis, allow_network=False) is True
    assert _lookup_supports_pdf("gemini", "gemini-99-unk", cfg_vis, allow_network=False) is True

    # String "false" coerces to False (not bool("false") == True)
    cfg_false = {"model_overrides": {"gemini": {"gemini-99-unk": {"supports_video": "false"}}}}
    assert _lookup_supports_video("gemini", "gemini-99-unk", cfg_false, allow_network=False) is False

    # Provider aliases (e.g. claude-oauth -> anthropic) resolve PDF capability consistently
    assert _lookup_supports_pdf("claude-oauth", "claude-opus-9-9", {}, allow_network=False) is True


def test_anthropic_pdf_gating_native_google_v1_and_token_accounting_fixes():
    from types import SimpleNamespace
    from agent.chat_completion_helpers import estimate_request_context_tokens
    from agent.vision_message_prep import extract_media_payloads
    from agent.native_media_routing import (
        is_native_gemini_video_route,
        supports_audio_in_user_turns,
        supports_pdf_in_user_turns,
    )
    from agent.model_metadata_token_memo import _b64_payload_len, estimate_non_image_media_tokens
    from agent.turn_recovery import recover_before_classification

    # Non-Anthropic anthropic_messages providers (MiniMax, custom proxy) do NOT advertise PDF support
    assert supports_pdf_in_user_turns("minimax", "MiniMax-M2.5", {}, api_mode="anthropic_messages") is False
    assert supports_pdf_in_user_turns("bedrock", "anthropic.claude-sonnet-4-6", {}, api_mode="anthropic_messages") is True
    assert supports_pdf_in_tool_results("gemini", "gemini-3-pro", {}, api_mode="anthropic_messages") is False
    assert supports_audio_in_tool_results("gemini", "gemini-3-pro", {}, api_mode="anthropic_messages") is False

    class _MiniMaxAgent(VisionMessagePrepMixin):
        provider = "minimax"
        model = "MiniMax-M2.5-unk"
        api_mode = "anthropic_messages"
        base_url = "https://api.minimax.io/anthropic"
        requested_provider = "minimax"

    with patch("hermes_cli.config.load_config", return_value={}):
        assert _MiniMaxAgent()._model_supports_document() is False

    # Google native /v1 Gemini endpoint is accepted (not falsely rejected as OpenAI-compat /v1)
    v1_url = "https://generativelanguage.googleapis.com/v1"
    assert is_native_gemini_video_route("gemini", "gemini-3-pro", {}, base_url=v1_url) is True
    assert supports_audio_in_user_turns("gemini", "gemini-2.5-pro", {}, base_url=v1_url) is True
    assert supports_pdf_in_user_turns("gemini", "gemini-2.5-pro", {}, base_url=v1_url) is True

    # Mirror _wire_message_shadow: list-typed user content keeps media on the wire even with string api_content;
    # non-list _multimodal envelope is displaced by a string api_content sidecar -> 0.
    sidecar_list_msg = {
        "role": "user",
        "api_content": "short text",
        "content": [{"type": "document", "mime_type": "application/pdf", "data": "A" * 400_000}],
    }
    assert estimate_non_image_media_tokens(sidecar_list_msg) >= 1_500
    sidecar_envelope_msg = {
        "role": "user",
        "api_content": "short text",
        "content": {
            "_multimodal": True,
            "content": [{"type": "document", "mime_type": "application/pdf", "data": "A" * 400_000}],
            "text_summary": "PDF",
        },
    }
    assert estimate_non_image_media_tokens(sidecar_envelope_msg) == 0

    # Flat input_file file_data is measured by both token memo and eviction payload extractor
    flat_file = {"type": "input_file", "file_data": f"data:application/pdf;base64,{'A' * 1000}"}
    assert _b64_payload_len(flat_file) == 1000
    assert extract_media_payloads([flat_file]) == [flat_file["file_data"]]

    # Watchdog payload char estimator strips audio/document base64
    big_pdf_payload = {"messages": [{"role": "user", "content": [{"type": "document", "mime_type": "application/pdf", "data": "A" * 4_000_000}]}]}
    assert estimate_request_context_tokens(big_pdf_payload) < 10_000

    # turn_recovery checks sent wire messages (api_kwargs["messages"]) instead of un-stripped api_messages
    ag = SimpleNamespace(
        provider="deepseek", model="deepseek-chat", api_mode="chat_completions",
        base_url="https://api.deepseek.com/v1", log_prefix="",
        _image_rejecting_models=set(), _rejected_media_modalities={},
        _rejected_reasoning_fields={}, _unicode_sanitization_passes=0,
        _vprint=lambda *a, **k: None,
    )
    api_msgs = [{"role": "user", "content": [{"type": "text", "text": "q"}, {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64}]}]
    sent_kwargs = {"messages": [{"role": "user", "content": [{"type": "text", "text": "q"}, {"type": "text", "text": "[Document omitted]"}]}]}
    err = type("E", (Exception,), {"status_code": 400, "body": "echoed 'pdf is not supported'"})()
    retry_now, _ = recover_before_classification(ag, err, messages=api_msgs, api_messages=api_msgs, api_kwargs=sent_kwargs, active_system_prompt="")
    assert retry_now is False and ag._rejected_media_modalities == {}


def test_config_backend_unavailable_fails_closed_instead_of_exiting():
    """ConfigBackendUnavailable inherits from SystemExit; capability probes must return False, not kill daemons."""
    from agent.native_media_refs import _agent_native_flags
    from hermes_cli.config_backend import ConfigBackendUnavailable

    class _ProbeAgent(VisionMessagePrepMixin):
        provider = "gemini"
        model = "gemini-3-pro"
        api_mode = ""

    probe = _ProbeAgent()
    with patch("hermes_cli.config.load_config", side_effect=ConfigBackendUnavailable("backend down")):
        assert probe._model_supports_vision() is False
        assert probe._model_supports_video() is False
        assert probe._model_supports_audio() is False
        assert probe._model_supports_document() is False
        assert probe._model_supports_video_in_tool_results() is False
        assert probe._model_supports_audio_in_tool_results() is False
        assert probe._model_supports_document_in_tool_results() is False
        assert _agent_native_flags(probe) == {"audio": False, "video": False, "document": False}


def test_astra_codex_audio_preserved_without_mocking_eviction_policy():
    """Unmocked _prepare_messages_for_non_vision_model keeps Astra input_audio and strips when unsupported."""
    import base64

    class _AstraAgent(VisionMessagePrepMixin):
        provider = "openai-codex"
        model = "gpt-6.3-astra"
        api_mode = "codex_responses"
        base_url = ""
        requested_provider = "openai-codex"

    audio_msg = {
        "role": "user",
        "content": [
            {"type": "text", "text": "listen\n\n[Audio attached at: /c/note.mp3 | 5.0s]"},
            {"type": "input_audio", "input_audio": {"data": base64.b64encode(b"\x01" * 2048).decode("ascii"), "format": "mp3"}},
        ],
    }
    supported_cfg = {"model": {"default": "gpt-6.3-astra", "provider": "openai-codex", "supports_audio": True}}
    unsupported_cfg = {"model": {"default": "gpt-6.3-astra", "provider": "openai-codex", "supports_audio": False}}
    with patch("hermes_cli.config.load_config_readonly", return_value=supported_cfg):
        out_ok = _AstraAgent()._prepare_messages_for_non_vision_model([audio_msg])
    assert any(isinstance(p, dict) and p.get("type") == "input_audio" for p in out_ok[0]["content"])
    with patch("hermes_cli.config.load_config_readonly", return_value=unsupported_cfg):
        out_stripped = _AstraAgent()._prepare_messages_for_non_vision_model([audio_msg])
    assert not any(isinstance(p, dict) and p.get("type") == "input_audio" for p in out_stripped[0]["content"])


def test_context_compressor_budget_prices_audio_by_duration():
    """_content_length_for_budget must scale input_audio by duration (not flat ~6000-char image cost)."""
    import base64
    from agent.compaction.context_compressor import _content_length_for_budget

    short_audio = [{"type": "input_audio", "input_audio": {"data": base64.b64encode(b"\x01" * 4_000).decode("ascii"), "format": "mp3"}}]
    long_audio = [{"type": "input_audio", "input_audio": {"data": base64.b64encode(b"\x01" * 480_000).decode("ascii"), "format": "mp3"}}]
    short_chars = _content_length_for_budget(short_audio)
    long_chars = _content_length_for_budget(long_audio)
    assert short_chars < 500
    assert long_chars > short_chars * 10


def test_trace_upload_strips_multimodal_tool_result_dict():
    """trace_upload must strip _multimodal tool-result dicts instead of json-dumping raw base64."""
    from agent.trace_upload import _tool_result_message

    b64_blob = "QUFB" * 500
    tr = _tool_result_message(
        {
            "role": "tool",
            "tool_call_id": "tc1",
            "content": {
                "_multimodal": True,
                "text_summary": "loaded video",
                "content": [
                    {"type": "text", "text": "loaded video"},
                    {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{b64_blob}"}},
                ],
            },
        },
        model="gemini-3-pro",
        redact=False,
    )
    rendered = str(tr)
    assert b64_blob not in rendered and "[video omitted]" in rendered


def test_mixed_image_and_pdf_turn_skips_ema_calibration_while_image_only_calibrates(monkeypatch):
    """Valid anchor control calibrates image-only turns, whereas mixed image+PDF skips EMA calibration."""
    from types import SimpleNamespace
    from agent.compaction.context_accounting import calibrate_from_usage, capture_usage_anchor

    monkeypatch.setattr("agent.compaction.context_accounting._LEARNED", {})
    monkeypatch.setattr("agent.compaction.context_accounting._LOADED", True)
    writes: list[dict] = []
    monkeypatch.setattr("utils.atomic_json_write", lambda _p, data, **kw: writes.append(data))

    base_msgs = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
    anchor = capture_usage_anchor(1000, 50, base_msgs)
    fake_agent = SimpleNamespace(model="gemini-3-pro", base_url="", _usage_anchor=anchor)

    img_only = [*base_msgs, {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}]
    learned = calibrate_from_usage(fake_agent, img_only, prompt_tokens=2000)
    assert isinstance(learned, int) and learned > 0 and len(writes) == 1

    mixed = [
        *base_msgs,
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64},
            ],
        },
    ]
    assert calibrate_from_usage(fake_agent, mixed, prompt_tokens=5000) is None
    assert len(writes) == 1


def test_multiplex_aux_video_override_and_main_scoped_capability_flags():
    """UnscopedSecretError fails closed, auxiliary.video 'auto' is not explicit, and model.supports_* stays main-scoped."""
    from agent.native_media_routing import (
        _explicit_aux_video_override,
        _lookup_supports_pdf,
        _lookup_supports_video,
        decide_video_input_mode,
        supports_pdf_in_user_turns,
    )
    from agent.secret_scope import UnscopedSecretError

    with patch("agent.secret_scope.get_secret", side_effect=UnscopedSecretError("unbound")):
        assert _explicit_aux_video_override({}) is False
        assert decide_video_input_mode("gemini", "gemini-3-pro", {}, allow_network=False) == "native"
    assert _explicit_aux_video_override({"auxiliary": {"video": {"model": "auto"}}}) is False
    assert _explicit_aux_video_override({"auxiliary": {"video": {"model": "gemini-2.5-flash"}}}) is True

    # Main-scoped model.supports_pdf / supports_video must not leak onto another model on the same provider
    cfg_main = {"model": {"provider": "gemini", "default": "gemini-4-neon", "supports_pdf": False, "supports_video": False}}
    assert _lookup_supports_pdf("gemini", "gemini-4-neon", cfg_main, allow_network=False) is False
    assert _lookup_supports_pdf("gemini", "gemini-2.5-pro", cfg_main, allow_network=False) is True
    assert _lookup_supports_video("gemini", "gemini-4-neon", cfg_main, allow_network=False) is False
    assert _lookup_supports_video("gemini", "gemini-2.5-pro", cfg_main, allow_network=False) is True

    # Anthropic proxy URLs & non-Messages api_mode do not advertise native Anthropic PDF
    assert supports_pdf_in_user_turns("anthropic", "claude-sonnet-4-6", {}, base_url="https://proxy.example.com/v1", api_mode="anthropic_messages") is False
    assert supports_pdf_in_user_turns("anthropic", "claude-sonnet-4-6", {}, api_mode="chat_completions") is False
    assert supports_pdf_in_user_turns("custom", "claude-sonnet-4-6", {}, base_url="https://proxy.example.com/v1", api_mode="anthropic_messages") is False
    assert supports_pdf_in_user_turns("custom", "claude-sonnet-4-6", {}, base_url="https://api.anthropic.com", api_mode="anthropic_messages") is True


def test_rejection_stripping_flattens_tool_role_messages_to_string():
    """Strict OpenAI-compat providers reject list-typed role='tool' content after media removal."""
    from types import SimpleNamespace
    from agent.message_sanitization import record_media_rejection, strip_images_for_rejecting_model

    ag = SimpleNamespace(provider="deepseek", model="deepseek-chat", _image_rejecting_models=set(), _rejected_media_modalities={})
    msgs = [
        {
            "role": "tool",
            "tool_call_id": "tc1",
            "content": [
                {"type": "text", "text": "PDF loaded"},
                {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64},
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tc2",
            "content": [{"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64}],
        },
    ]
    record_media_rejection(ag, "model does not support document input", msgs)
    assert strip_images_for_rejecting_model(ag, msgs) is True
    assert msgs[0]["content"] == "PDF loaded"
    assert isinstance(msgs[1]["content"], str) and "document" in msgs[1]["content"].lower()


def test_collect_turn_native_media_denies_cross_profile_staged_and_preserves_on_non_native(tmp_path):
    """Both staged and unstaged cross-profile @file: PDFs are refused under own_home, while own-profile succeeds."""
    import threading
    from types import SimpleNamespace
    from agent.native_media_refs import collect_turn_native_media_split

    home_a = tmp_path / "profiles" / "a"
    home_b = tmp_path / "profiles" / "b"
    home_a.mkdir(parents=True)
    home_b.mkdir(parents=True)
    own_pdf = home_a / "mine.pdf"
    own_pdf.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n")
    other_pdf = home_b / "secret.pdf"
    other_pdf.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n")

    gemini_agent = SimpleNamespace(provider="gemini", model="gemini-3-pro", base_url="", api_mode="", requested_provider="gemini")
    text_agent = SimpleNamespace(provider="deepseek", model="deepseek-chat", base_url="", api_mode="chat_completions", requested_provider="deepseek")
    sess = {
        "history_lock": threading.Lock(),
        "staged_native_media": {
            "staged.pdf": {"path": str(other_pdf), "filename": "secret.pdf", "kind": "document", "mime_type": "application/pdf"},
            "mine.pdf": {"path": str(own_pdf), "filename": "mine.pdf", "kind": "document", "mime_type": "application/pdf"},
        },
    }
    with patch("hermes_cli.config.load_config", return_value={}), \
         patch("hermes_constants.get_default_hermes_root", return_value=tmp_path):
        # Non-native model must not consume/pop staged_native_media
        _, parts_txt, _, _ = collect_turn_native_media_split(text_agent, sess, "Check @file:mine.pdf", tmp_path, own_home=home_a)
        assert parts_txt == []
        assert "mine.pdf" in sess["staged_native_media"]
        # Cross-profile STAGED and UNSTAGED @file: are both denied under own_home=home_a
        _, parts_staged_cross, _, _ = collect_turn_native_media_split(gemini_agent, sess, "Check @file:staged.pdf", tmp_path, own_home=home_a)
        assert parts_staged_cross == []
        _, parts_unstaged_cross, _, _ = collect_turn_native_media_split(gemini_agent, sess, "Check @file:profiles/b/secret.pdf", tmp_path, own_home=home_a)
        assert parts_unstaged_cross == []
        # Own-profile staged file succeeds and is popped only once consume_staged_native_media runs
        from agent.native_media_refs import consume_staged_native_media
        _, parts_own, _, handled_own = collect_turn_native_media_split(gemini_agent, sess, "Check @file:mine.pdf", tmp_path, own_home=home_a)
        assert len(parts_own) == 1
        assert "mine.pdf" in sess["staged_native_media"]
        consume_staged_native_media(sess, "Check @file:mine.pdf", handled_own)
        assert "mine.pdf" not in sess["staged_native_media"]


def test_model_override_precedence_and_default_fill_gap():
    """providers.<p>.models.<m> beats model_overrides; _default only fills catalog misses and never shadows exact aliases."""
    from agent.native_media_routing import (
        _lookup_supports_audio,
        _lookup_supports_pdf,
        _lookup_supports_video,
        _model_override_modality,
    )

    cfg_prec = {
        "providers": {
            "gemini": {
                "models": {
                    "gemini-3-flash": {"supports_video": True, "supports_audio": True, "supports_pdf": True},
                },
            },
        },
        "model_overrides": {
            "gemini": {
                "gemini-3-flash": {"supports_video": False, "supports_audio": False, "supports_pdf": False},
            },
        },
    }
    assert _lookup_supports_pdf("gemini", "gemini-3-flash", cfg_prec, allow_network=False) is True
    assert _lookup_supports_video("gemini", "gemini-3-flash", cfg_prec, allow_network=False) is True
    assert _lookup_supports_audio("gemini", "gemini-3-flash", cfg_prec, allow_network=False) is True

    # _default must NOT shadow a catalog-known model, but DOES fill the gap on a catalog miss
    cfg_def = {"model_overrides": {"gemini": {"_default": {"supports_pdf": False, "supports_video": False, "supports_audio": False}}}}
    known_info = ModelInfo(
        id="gemini-2.5-pro", name="gemini-2.5-pro", family="gemini", provider_id="google",
        input_modalities=("text", "image", "audio", "video", "pdf"),
    )
    with patch("agent.models_dev.get_model_info", return_value=known_info):
        assert _lookup_supports_pdf("gemini", "gemini-2.5-pro", cfg_def, allow_network=False) is True
        assert _lookup_supports_video("gemini", "gemini-2.5-pro", cfg_def, allow_network=False) is True
        assert _lookup_supports_audio("gemini", "gemini-2.5-pro", cfg_def, allow_network=False) is True
    with patch("agent.models_dev.get_model_info", return_value=None):
        assert _lookup_supports_pdf("gemini", "gemini-99-unknown", cfg_def, allow_network=False) is False
        assert _lookup_supports_video("gemini", "gemini-99-unknown", cfg_def, allow_network=False) is False
        assert _lookup_supports_audio("gemini", "gemini-99-unknown", cfg_def, allow_network=False) is False

    # Alias _default must not shadow an exact model under canonical/models.dev key; mixed case & requested_provider work
    cfg_alias = {
        "model_overrides": {
            "gemini": {"_default": {"supports_pdf": False}},
            "google": {"Gemini-99-New": {"supports_pdf": True}},
            "my-proxy": {"custom-audio": {"supports_audio": True}},
        },
    }
    assert _model_override_modality(cfg_alias, "gemini", "gemini-99-new", "supports_pdf") is True
    assert _model_override_modality(cfg_alias, "custom", "custom-audio", "supports_audio", requested_provider="my-proxy") is True


def test_prepare_audio_route_preserves_native_gemini_and_flattens_tool_audio():
    """Uncataloged Gemini & model_overrides keep native audio; strict providers flatten tool audio; audio_url stripped off-Gemini."""
    from agent.vision_message_prep import media_part_budget_chars

    class _RealAgent(VisionMessagePrepMixin):
        def __init__(self, provider, model, api_mode="chat_completions", base_url=""):
            self.provider = provider
            self.model = model
            self.api_mode = api_mode
            self.base_url = base_url
            self.requested_provider = provider
            self._no_list_tool_content_models = set()
            self._image_rejecting_models = set()

    # 1. Uncataloged Gemini model keeps native {"type": "audio"} even on cold models.dev cache
    gem = _RealAgent("gemini", "gemini-4-helium")
    aud_msg = [{"role": "user", "content": [{"type": "text", "text": "Listen"}, {"type": "audio", "mime_type": "audio/mpeg", "data": _TINY_WAV_B64}]}]
    with patch("hermes_cli.config.load_config_readonly", return_value={}), patch("agent.models_dev.get_model_info", return_value=None):
        out_gem = gem._prepare_messages_for_non_vision_model(aud_msg)
    assert out_gem[0]["content"][1]["type"] == "audio"

    # 2. model_overrides.supports_audio=True on custom Gemini model is preserved through _prepare_audio_for_route
    cfg_ov = {"model_overrides": {"gemini": {"gemini-99-custom": {"supports_audio": True}}}}
    gem_ov = _RealAgent("gemini", "gemini-99-custom")
    with patch("hermes_cli.config.load_config_readonly", return_value=cfg_ov), patch("agent.models_dev.get_model_info", return_value=None):
        out_ov = gem_ov._prepare_messages_for_non_vision_model(aud_msg)
    assert out_ov[0]["content"][1]["type"] == "audio"

    # 3. DeepSeek (strict OpenAI-compat) flattens tool-result audio lists to plain string
    ds = _RealAgent("deepseek", "deepseek-chat")
    tool_aud = [{"role": "tool", "tool_call_id": "t1", "content": [{"type": "text", "text": "Clip"}, {"type": "audio", "mime_type": "audio/mpeg", "data": _TINY_WAV_B64}]}]
    with patch("hermes_cli.config.load_config_readonly", return_value={}):
        out_ds = ds._prepare_messages_for_non_vision_model(tool_aud)
    assert isinstance(out_ds[0]["content"], str)
    assert "Clip" in out_ds[0]["content"] and "audio omitted" in out_ds[0]["content"].lower()

    # 4. Non-Gemini audio-capable route strips {"type": "audio_url", ...} on user turns
    astra = _RealAgent("openrouter", "openai/gpt-6.3-astra", base_url="https://openrouter.ai/api/v1")
    au_msg = [{"role": "user", "content": [{"type": "text", "text": "Hear"}, {"type": "audio_url", "audio_url": {"url": f"data:audio/mpeg;base64,{_TINY_WAV_B64}"}}]}]
    with patch("hermes_cli.config.load_config_readonly", return_value={"agent": {"audio_input_mode": "native"}}):
        out_au = astra._prepare_messages_for_non_vision_model(au_msg)
    assert out_au[0]["content"][1]["type"] == "text" and "omitted" in out_au[0]["content"][1]["text"].lower()

    # 5. media_part_budget_chars prices Gemini {"type": "audio", "data": ...} by duration (not 0 or fallback)
    from agent.media_input import audio_part_context_tokens
    gem_audio_part = {"type": "audio", "mime_type": "audio/mpeg", "data": "A" * 64_000}
    assert media_part_budget_chars(gem_audio_part, 6000, 4) == audio_part_context_tokens(gem_audio_part) * 4 == 240

    # 6. _model_supports_document passes api_mode to _lookup_supports_pdf
    bed = _RealAgent("bedrock", "us.anthropic.claude-sonnet-4-6", api_mode="anthropic_messages")
    seen_kwargs: dict = {}

    def _spy_lookup(*args, **kwargs):
        seen_kwargs.update(kwargs)
        return True

    with patch("hermes_cli.config.load_config", return_value={}), patch("agent.native_media_routing._lookup_supports_pdf", side_effect=_spy_lookup):
        assert bed._model_supports_document() is True
    assert seen_kwargs.get("api_mode") == "anthropic_messages"


def test_media_stripping_preserves_cache_control_breakpoints():
    """Stripping unsupported media parts preserves Anthropic/OpenRouter cache_control breakpoints."""
    from types import SimpleNamespace

    cc = {"type": "ephemeral", "ttl": "1h"}

    class _AntAgent(VisionMessagePrepMixin):
        provider = "anthropic"
        model = "claude-sonnet-4-6"
        api_mode = "anthropic_messages"
        base_url = ""
        requested_provider = "anthropic"
        _no_list_tool_content_models = set()

    ant = _AntAgent()
    user_vid = [{"role": "user", "content": [{"type": "text", "text": "Watch"}, {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}, "cache_control": dict(cc)}]}]
    user_aud = [{"role": "user", "content": [{"type": "text", "text": "Hear"}, {"type": "audio", "mime_type": "audio/mpeg", "data": _TINY_WAV_B64, "cache_control": dict(cc)}]}]
    with patch("hermes_cli.config.load_config_readonly", return_value={}):
        out_vid = ant._prepare_messages_for_non_vision_model(user_vid)
        out_aud = ant._prepare_messages_for_non_vision_model(user_aud)
    assert out_vid[0]["content"][-1].get("cache_control") == cc
    assert out_aud[0]["content"][-1].get("cache_control") == cc

    # Reactive media-rejection strip relocates cache_control onto surviving part or placeholder block
    ag = SimpleNamespace(provider="openrouter", model="anthropic/claude-sonnet-4-6", _image_rejecting_models=set(), _rejected_media_modalities={})
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "Read"}, {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64, "cache_control": dict(cc)}]},
        {"role": "user", "content": [{"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64, "cache_control": dict(cc)}]},
    ]
    assert record_media_rejection(ag, "document input is not supported", msgs) == "document"
    assert strip_images_for_rejecting_model(ag, msgs) is True
    assert msgs[0]["content"][-1].get("cache_control") == cc
    assert isinstance(msgs[1]["content"], list) and msgs[1]["content"][-1].get("cache_control") == cc


def test_bedrock_converse_preserves_non_part_json_list_tool_results():
    """Bedrock Converse keeps arbitrary JSON-list tool results while still stripping base64 media."""
    _, conv_json = convert_messages_to_converse([
        {"role": "tool", "tool_call_id": "c1", "content": [{"id": 1, "status": "ok"}]},
        {"role": "tool", "tool_call_id": "c2", "content": []},
    ])
    texts = [b["toolResult"]["content"][0]["text"] for b in conv_json[0]["content"]]
    assert '"status": "ok"' in texts[0]
    assert texts[1] == "[]"

    _, conv_media = convert_messages_to_converse([
        {"role": "tool", "tool_call_id": "c3", "content": [{"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64, "filename": "a.pdf"}]},
    ])
    media_text = conv_media[0]["content"][0]["toolResult"]["content"][0]["text"]
    assert _TINY_PDF_B64 not in media_text
    assert "a.pdf" in media_text


def test_audit_regressions_routing_gemma_overrides_ultra_cache_control_and_sanitization():
    """Regression coverage for P0-2, P1-3, P1-5, P1-6, P1-7, P1-17 Part A, and P2-4."""
    from types import SimpleNamespace
    from agent.media_input import MediaDigests
    from agent.message_sanitization import _strip_media_types_from_messages
    from agent.native_media_routing import (
        _lookup_supports_audio,
        _lookup_supports_pdf,
        _lookup_supports_video,
        decide_pdf_input_mode,
        is_native_gemini_video_route,
        supports_audio_in_user_turns,
        supports_pdf_in_user_turns,
        supports_video_in_user_turns,
    )
    from session_rules.turns import _DOCUMENT_PART_TYPES, _IMAGE_PART_TYPES

    # P0-2: tool flattening keeps input_text/str, strips whitespace-only, preserves list for image-only/only=
    doc_tool_msgs = [
        {
            "role": "tool",
            "tool_call_id": "t1",
            "content": [
                {"type": "input_text", "text": "Header"},
                "Bare note",
                {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64},
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "t2",
            "content": [
                {"type": "text", "text": "   "},
                {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64},
            ],
        },
    ]
    assert _strip_media_types_from_messages(doc_tool_msgs, _DOCUMENT_PART_TYPES, label="document") is True
    assert doc_tool_msgs[0]["content"] == "Header\n\nBare note"
    assert doc_tool_msgs[1]["content"].strip() and "document content removed" in doc_tool_msgs[1]["content"].lower()

    img_tool_only = [{
        "role": "tool",
        "tool_call_id": "t3",
        "content": [
            {"type": "text", "text": "Captured"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    }]
    assert _strip_media_types_from_messages(img_tool_only, _IMAGE_PART_TYPES, label="image", only=lambda _: True) is True
    assert img_tool_only[0]["content"] == [{"type": "text", "text": "Captured"}]

    # P1-3: unrelated model_overrides._default.context_window must not disable native PDF/video/audio on uncataloged models
    cfg_ctx = {"model_overrides": {"_default": {"context_window": 200_000}}}
    cfg_gem_def = {"model_overrides": {"gemini": {"_default": {"context_window": 500_000, "supports_pdf": True}}}}
    with patch("agent.models_dev._registry_models", return_value={}):
        assert _lookup_supports_pdf("anthropic", "claude-opus-5-9", cfg_ctx) is True
        assert _lookup_supports_video("gemini", "gemini-4-argon", cfg_ctx) is True
        assert _lookup_supports_audio("gemini", "gemini-4-argon", cfg_ctx) is True
        assert _lookup_supports_pdf("gemini", "gemini-4-argon", cfg_gem_def) is True

    # P1-5: _prepare_audio_for_route preserves video groups on uncataloged Gemini models and reuses MediaDigests
    class _Gem4Agent(VisionMessagePrepMixin):
        provider = "gemini"
        model = "gemini-4-argon"
        api_mode = "chat_completions"
        base_url = "https://generativelanguage.googleapis.com/v1beta"
        requested_provider = "gemini"

    g4 = _Gem4Agent()
    vid_group_msg = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "[Video frames from /tmp/clip.mp4 | 1 frame]"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
            {"type": "input_audio", "input_audio": {"data": _TINY_WAV_B64, "format": "wav"}},
        ],
    }]
    with patch("hermes_cli.config.load_config", return_value={}), patch("agent.models_dev._registry_models", return_value={}):
        out_g4 = g4._prepare_audio_for_route(vid_group_msg)
    assert any(isinstance(p, dict) and p.get("type") == "image_url" for p in out_g4[0]["content"])
    assert isinstance(g4._media_digests, MediaDigests)

    # P1-6: Gemma on Google AI Studio is NOT treated as native Gemini multimodal PDF/video/audio
    assert supports_pdf_in_user_turns("gemini", "gemma-3-1b-it", {}) is False
    assert supports_video_in_user_turns("gemini", "gemma-3-27b-it", {}) is False
    assert supports_audio_in_user_turns("gemini", "gemma-4-31b-it", {}) is False
    assert supports_pdf_in_user_turns("gemini", "gemini-2.5-flash", {}) is True

    # P1-7: non-vision stripping preserves relocated cache_control even when strip_images=True
    class _TextOnlyCachedAgent(VisionMessagePrepMixin):
        provider = "deepseek"
        model = "deepseek-chat"
        api_mode = "chat_completions"
        _anthropic_image_fallback_cache: dict[str, str] = {}

        def _model_supports_vision(self) -> bool:
            return False

        def _model_supports_document(self) -> bool:
            return False

        def _preprocess_anthropic_content(self, content, role="user"):
            return " ".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")

    cc = {"type": "ephemeral"}
    mixed_cc = [{
        "role": "user",
        "content": [
            {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64, "cache_control": dict(cc)},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    }]
    out_cc = _TextOnlyCachedAgent()._prepare_messages_for_non_vision_model(mixed_cc)
    assert isinstance(out_cc[0]["content"], list)
    assert out_cc[0]["content"][-1].get("cache_control") == cc

    # P1-17 Part A: plugin provider profile base_url (e.g. google-ai-ultra) resolves without hardcoding plugin slugs
    from providers.base import ProviderProfile

    ultra_profile = ProviderProfile(
        name="google-ai-ultra",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        models_dev_id="google",
        api_mode="gemini_native",
    )
    with patch("providers.get_provider_profile", return_value=ultra_profile):
        assert is_native_gemini_video_route("google-ai-ultra", "gemini-3-pro", {}) is True
        assert supports_pdf_in_user_turns("google-ai-ultra", "gemini-2.5-flash", {}) is True

    # P2-4: decide_pdf_input_mode gates unsupported api_mode when provided
    pdf_info = ModelInfo(
        id="gpt-5", name="gpt-5", family="gpt", provider_id="openai",
        input_modalities=("text", "image", "pdf"),
    )
    with patch("agent.models_dev.get_model_info", return_value=pdf_info):
        assert decide_pdf_input_mode("openai-codex", "gpt-5", {}, api_mode="codex_responses") == "text"
        assert decide_pdf_input_mode("bedrock", "anthropic.claude-sonnet-4-6", {}, api_mode="bedrock_converse") == "text"


def test_surgical_v5_core_fixes():
    """Cover Roast Tribunal v5.0 core fixes across audio, routing, URL fast-reject, memo, Anthropic, guardrails, and immutability."""
    from types import SimpleNamespace

    from agent.anthropic_message_convert import _convert_content_part_to_anthropic
    from agent.codex_responses_adapter import _input_audio_part
    from agent.gemini_urls import normalize_youtube_url
    from agent.media_input import MediaDigests, _audio_payload, lookup_supports_audio
    from agent.message_sanitization import _rejected_modalities_map
    from agent.model_metadata_token_memo import (
        MemoPins,
        _MSG_TOKENS_CACHE,
        _b64_payload_len,
        message_fingerprint,
        remember_message_tokens,
    )
    from agent.native_media_routing import (
        _is_gemini_multimodal_model,
        _is_native_anthropic_pdf_route,
        decide_audio_input_mode,
        decide_video_input_mode,
    )
    from agent.tool_guardrails import _replay_result_hash, _result_hash
    from agent.turn_api_request import build_request_payload

    # 1. Audio payload parity (input_audio, raw Gemini type=audio, audio_url str & dict)
    assert _audio_payload({"type": "input_audio", "input_audio": {"data": "QUFB", "format": "wav"}}) == ("QUFB", "wav")
    assert _audio_payload({"type": "audio", "mime_type": "audio/x-wav; codecs=pcm", "data": "QUFB"}) == ("QUFB", "wav")
    assert _audio_payload({"type": "audio", "media_type": "audio/m4a", "data": "QUFB"}) == ("QUFB", "mp4")
    assert _audio_payload({"type": "audio", "data": "QUFB"}) == ("QUFB", "mp3")
    assert _audio_payload({"type": "audio_url", "audio_url": "data:audio/ogg;base64,QUFB"}) == ("QUFB", "ogg")
    assert _audio_payload({"type": "audio_url", "audio_url": {"url": "data:audio/flac;base64,QUFB"}}) == ("QUFB", "flac")
    codex_raw = _input_audio_part({"type": "audio", "mime_type": "audio/mpeg", "data": "QUFB"}, role="user")
    assert codex_raw == {"type": "input_audio", "audio_url": "data:audio/mpeg;base64,QUFB"}
    codex_xwav = _input_audio_part({"type": "audio", "media_type": "audio/x-wav", "data": "QUFB"}, role="user")
    assert codex_xwav == {"type": "input_audio", "audio_url": "data:audio/wav;base64,QUFB"}

    # 2. Gemini 2.5+ floor, api_mode gating, cfg-aware Anthropic proxy rejection, media_input fallback
    assert _is_gemini_multimodal_model("gemini-1.0-pro") is False
    assert _is_gemini_multimodal_model("gemini-1.5-flash") is False
    assert _is_gemini_multimodal_model("gemini-1.5-pro-latest") is False
    assert _is_gemini_multimodal_model("gemini-2.0-flash") is False
    assert _is_gemini_multimodal_model("gemini-2.5-flash") is True
    assert _is_gemini_multimodal_model("gemini-3.5-pro") is True
    assert _is_gemini_multimodal_model("gemini-helium") is True
    assert _is_gemini_multimodal_model("gemini-flash-latest") is True
    assert _is_gemini_multimodal_model("gemma-3-27b-it") is False
    assert _is_gemini_multimodal_model("gemini-2.5-flash-tts") is False
    assert _is_gemini_multimodal_model("gemini-embedding-001") is False

    for bad_mode in ("anthropic_messages", "bedrock_converse", "codex_app_server"):
        assert decide_audio_input_mode("gemini", "gemini-3-pro", {}, api_mode=bad_mode) == "text"
        assert decide_video_input_mode("gemini", "gemini-3-pro", {}, api_mode=bad_mode) == "text"

    assert _is_native_anthropic_pdf_route(
        "anthropic", "claude-sonnet-4-6",
        {"providers": {"anthropic": {"base_url": "https://proxy.example.com/v1"}}},
    ) is False
    assert _is_native_anthropic_pdf_route(
        "anthropic", "claude-sonnet-4-6",
        {"model": {"provider": "anthropic", "base_url": "https://proxy.example.com/v1"}},
    ) is False
    assert _is_native_anthropic_pdf_route(
        "anthropic", "claude-sonnet-4-6",
        {"model": {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1"}},
    ) is True
    assert _is_native_anthropic_pdf_route(
        "anthropic", "claude-sonnet-4-6",
        {"custom_providers": [{"name": "anthropic", "base_url": "https://proxy.example.com/v1"}]},
    ) is False
    with patch("agent.models_dev.get_model_info", return_value=None):
        assert lookup_supports_audio("gemini", "gemini-4-helium", {}) is True
        assert lookup_supports_audio("gemini", "gemini-2.0-flash", {}) is None

    # 3. O(1) YouTube URL fast-reject
    assert normalize_youtube_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ&x=" + "a" * 5000) is None
    assert normalize_youtube_url("ftp://www.youtube.com/watch?v=dQw4w9WgXcQ") is None
    assert normalize_youtube_url("not-a-url " * 1000) is None
    assert normalize_youtube_url("https://youtu.be/dQw4w9WgXcQ") == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

    # 4. Zero-copy _b64_payload_len and huge-string token memo fingerprinting (>1 MiB without pinning)
    assert _b64_payload_len({"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64,ABCDEFGH"}}) == 8
    assert _b64_payload_len({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,ABCD"}}) == 4
    big = "A" * (13 * 1024 * 1024)
    pins = MemoPins()
    fp1 = message_fingerprint({"role": "user", "content": big}, pins)
    fp2 = message_fingerprint({"role": "user", "content": big}, MemoPins())
    assert fp1 == fp2
    assert big not in pins
    assert fp1[1][1][1][0] == "sh"
    prev_cache = dict(_MSG_TOKENS_CACHE)
    try:
        remember_message_tokens(fp1, (pins, 100, 1))
        assert fp1 in _MSG_TOKENS_CACHE
    finally:
        _MSG_TOKENS_CACHE.clear()
        _MSG_TOKENS_CACHE.update(prev_cache)

    # 5. vision_message_prep resets _media_digests on empty media and loads config once
    class _CacheAgent(VisionMessagePrepMixin):
        provider = "gemini"
        model = "gemini-3-pro"
        base_url = ""
        requested_provider = "gemini"
        api_mode = "gemini_native"
        _media_digests = MediaDigests()
        _native_video_sent = True
        _anthropic_image_fallback_cache: dict[str, str] = {}

        def _model_supports_vision(self) -> bool:
            return True

    ag_vp = _CacheAgent()
    assert ag_vp._prepare_audio_for_route([{"role": "user", "content": "plain"}]) == [{"role": "user", "content": "plain"}]
    assert ag_vp._native_video_sent is False and ag_vp._media_digests is None
    import traceback
    vp_cfg_calls = 0

    def _spy_cfg_readonly():
        nonlocal vp_cfg_calls
        caller = next(
            f.filename
            for f in reversed(traceback.extract_stack()[:-1])
            if "unittest/mock.py" not in f.filename
        )
        if caller.endswith("vision_message_prep.py"):
            vp_cfg_calls += 1
        return {}

    with patch("hermes_cli.config.load_config_readonly", side_effect=_spy_cfg_readonly):
        ag_vp._prepare_messages_for_non_vision_model([{
            "role": "user",
            "content": [
                {"type": "text", "text": "all"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
                {"type": "audio", "mime_type": "audio/mpeg", "data": _TINY_WAV_B64},
                {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64},
            ],
        }])
    assert vp_cfg_calls == 1

    # 6. Anthropic document boundary validation for raw and pre-shaped source dicts
    raw_pdf = _convert_content_part_to_anthropic({
        "type": "document", "mime_type": "application/pdf; charset=binary", "data": _TINY_PDF_B64, "filename": "x.pdf",
    })
    assert raw_pdf == {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": _TINY_PDF_B64}}
    preshaped_pdf = _convert_content_part_to_anthropic({
        "type": "document",
        "filename": "bad.pdf",
        "source": {"type": "base64", "media_type": "application/pdf; name=a.pdf", "data": _TINY_PDF_B64, "extra": 1},
    })
    assert preshaped_pdf == {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": _TINY_PDF_B64}}
    bad_csv = _convert_content_part_to_anthropic({
        "type": "document", "source": {"type": "base64", "media_type": "text/csv", "data": _TINY_PDF_B64},
    })
    assert bad_csv == {"type": "text", "text": "[document omitted — unsupported by Anthropic]"}

    # 7. Tool guardrails streaming hash for _multimodal dicts
    mm_a = {"_multimodal": True, "id": "1", "content": [{"type": "text", "text": "ok"}, {"type": "document", "data": "QUFB"}]}
    mm_b = {"_multimodal": True, "id": "2", "content": [{"type": "text", "text": "ok"}, {"type": "document", "data": "QUFB"}]}
    with patch("agent.tool_guardrails.json.dumps", side_effect=AssertionError("must not json.dumps")):
        assert _result_hash(mm_a) != _result_hash(mm_b)
        assert _replay_result_hash(mm_a) == _replay_result_hash(mm_b)

    # 8. _rejected_modalities_map is read-only and turn_api_request does not mutate caller api_messages
    bare_agent = SimpleNamespace(provider="openai", model="gpt-5")
    assert _rejected_modalities_map(bare_agent) == {}
    assert not hasattr(bare_agent, "_rejected_media_modalities")

    orig_msgs = [{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "document", "mime_type": "application/pdf", "data": _TINY_PDF_B64}]}]
    rej_agent = SimpleNamespace(
        provider="deepseek", model="deepseek-chat", base_url="", api_mode="chat_completions",
        session_id="s1", platform="cli", tools=[], _ephemeral_max_output_tokens=None,
        _empty_content_retries=0, _is_user_initiated_turn=False, _image_rejecting_models=set(),
        _rejected_media_modalities={("deepseek", "deepseek-chat"): {"document"}},
        _reset_stream_delivery_tracking=lambda: None,
        _reapply_reasoning_echo_for_provider=lambda msgs: None,
        _is_openrouter_url=lambda: False,
        _requested_output_cap_from_api_kwargs=lambda p: None,
    )
    with (
        patch("agent.conversation_loop._redecorate_prompt_cache_for_provider", side_effect=lambda a, m, **kw: (m, kw["moa_prepared"], kw["tools_for_api"])),
        patch("agent.turn_api_request.build_planned_kwargs", side_effect=lambda a, m, t: {"messages": m}),
        patch("agent.turn_api_request.cancel_prompt_cache_warming"),
        patch("agent.turn_api_request.observe_request_tools"),
        patch("agent.prompt_cache_clock.record_attempt_sent"),
        patch("hermes_cli.middleware.apply_llm_request_middleware", side_effect=lambda p, **kw: SimpleNamespace(payload=p, original_payload=p, trace=[])),
    ):
        built = build_request_payload(
            rej_agent, api_messages=orig_msgs, _moa_prepared_request=None, tools_for_api=[],
            system_message=None, api_call_count=1, api_request_id="r1", effective_task_id="t1", turn_id="turn1",
        )
    assert len(orig_msgs[0]["content"]) == 2
    assert len(built.api_messages[0]["content"]) == 1

    # 9. _publish_runtime_main called on Bedrock Converse & Nous welcome recovery
    from agent.turn_recovery import _recover_welcome_tier, recover_before_classification

    bed_agent = SimpleNamespace(
        provider="bedrock", model="claude", api_mode="anthropic_messages",
        _bedrock_converse_fallback_attempted=False, log_prefix="", quiet_mode=True,
        _vprint=lambda *a, **k: None, _native_video_sent=False,
    )
    with patch("agent.turn_context._publish_runtime_main") as mock_pub:
        retried, _ = recover_before_classification(
            bed_agent, RuntimeError("Unexpected event order"), messages=[], api_messages=[], api_kwargs={}, active_system_prompt="",
        )
    assert retried is True and bed_agent.api_mode == "bedrock_converse"
    mock_pub.assert_called_once_with(bed_agent)

    nous_agent = SimpleNamespace(model="nous-old", log_prefix="", quiet_mode=True, _vprint=lambda *a, **k: None)
    retry_state = SimpleNamespace(welcome_model_switch_attempted=False, welcome_route_heal_attempted=False)
    classified = SimpleNamespace(error_context={"welcome_refusal": {"reason": "model_not_free", "alternates": ["nous-free"]}})
    with patch("agent.turn_context._publish_runtime_main") as mock_pub2:
        assert _recover_welcome_tier(nous_agent, classified, retry_state) is True
    assert nous_agent.model == "nous-free"
    mock_pub2.assert_called_once_with(nous_agent)
