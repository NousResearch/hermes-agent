"""Regression tests for #161392: Gemini OpenAI-compat tool-result image rejection."""

from __future__ import annotations

from unittest.mock import patch


def test_accepts_tool_result_images_false_for_gemini_catalog_attachment_override():
    from tools.vision_tools import _accepts_tool_result_images

    cfg = {
        "model": {
            "default": "gemini-4-neon",
            "provider": "gemini",
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
            "api_mode": "chat_completions",
        }
    }
    with patch("agent.image_routing._lookup_supports_vision", return_value=True):
        assert _accepts_tool_result_images("gemini", "gemini-4-neon", cfg) is False


def test_accepts_tool_result_images_false_for_gemini_3_on_openai_compat():
    from tools.vision_tools import _accepts_tool_result_images

    cfg = {"model": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai"}}
    assert _accepts_tool_result_images("gemini", "gemini-3-flash", cfg) is False


def test_accepts_tool_result_images_preserves_native_gemini_3():
    from tools.vision_tools import _accepts_tool_result_images

    assert _accepts_tool_result_images("gemini", "gemini-3-pro", {}) is True


def test_classify_api_error_treats_invalid_content_part_type_as_multimodal_tool_unsupported():
    from agent.error_classifier import FailoverReason, classify_api_error

    err = Exception("Error code: 400 - [{'error': {'code': 400, 'message': 'Invalid content part type: image_url', 'status': 'INVALID_ARGUMENT'}}]")
    classified = classify_api_error(err)
    assert classified.reason == FailoverReason.multimodal_tool_content_unsupported
