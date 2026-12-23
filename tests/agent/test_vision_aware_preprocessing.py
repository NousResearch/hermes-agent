"""Tests for the vision-aware image preprocessing in run_agent.py.

Covers:

* ``_prepare_anthropic_messages_for_api`` — passes image parts through
  unchanged when the active model reports ``supports_vision=True`` (the
  adapter handles them natively), and falls back to text-description
  replacement when the model lacks vision.

* ``_prepare_messages_for_non_vision_model`` — the mirror method for the
  chat.completions / codex_responses paths. Same contract.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from agent.vision_message_prep import VisionMessagePrepMixin
from run_agent import AIAgent


def _make_agent() -> AIAgent:
    """Build a bare-bones AIAgent instance without running __init__.

    Avoids the heavy provider/credential setup for these pure-method tests.
    """
    agent = object.__new__(AIAgent)
    agent.provider = "anthropic"
    agent.model = "claude-sonnet-4"
    agent._anthropic_image_fallback_cache = {}
    return agent


IMG_PARTS_USER_MSG = {
    "role": "user",
    "content": [
        {"type": "text", "text": "What's in this image?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ],
}

PLAIN_USER_MSG = {"role": "user", "content": "hello, no images here"}


# ─── _prepare_anthropic_messages_for_api ─────────────────────────────────────


class TestPrepareAnthropicMessages:

    def test_non_vision_replaces_images_with_text(self):
        agent = _make_agent()
        with patch.object(agent, "_model_supports_vision", return_value=False), \
             patch.object(
                 agent,
                 "_describe_image_for_anthropic_fallback",
                 return_value="[Image description: a cat]",
             ):
            out = agent._prepare_anthropic_messages_for_api([IMG_PARTS_USER_MSG])
        # Content collapsed to a string containing the description + user text.
        content = out[0]["content"]
        assert isinstance(content, str)
        assert "[Image description: a cat]" in content
        assert "What's in this image?" in content
        # No more image parts.
        assert "image_url" not in content


# ─── _prepare_messages_for_non_vision_model ──────────────────────────────────


class TestPrepareMessagesForNonVision:
    def test_no_images_passes_through(self):
        agent = _make_agent()
        msgs = [PLAIN_USER_MSG]
        out = agent._prepare_messages_for_non_vision_model(msgs)
        assert out is msgs

    def test_vision_capable_passes_through(self):
        """For vision-capable models on chat.completions path, provider handles pixels."""
        agent = _make_agent()
        agent.provider = "openrouter"
        agent.model = "anthropic/claude-sonnet-4"
        with patch.object(agent, "_model_supports_vision", return_value=True):
            out = agent._prepare_messages_for_non_vision_model([IMG_PARTS_USER_MSG])
        assert out[0]["content"][1]["type"] == "image_url"

    def test_multiple_messages_with_mixed_content(self):
        agent = _make_agent()
        agent.model = "qwen/qwen3-235b"
        msgs = [
            {"role": "user", "content": "first turn"},
            {"role": "assistant", "content": "ack"},
            IMG_PARTS_USER_MSG,
        ]
        with patch.object(agent, "_model_supports_vision", return_value=False), \
             patch.object(
                 agent,
                 "_describe_image_for_anthropic_fallback",
                 return_value="[Image: thing]",
             ):
            out = agent._prepare_messages_for_non_vision_model(msgs)
        # First two messages unchanged (no images), third stripped.
        assert out[0]["content"] == "first turn"
        assert out[1]["content"] == "ack"
        assert isinstance(out[2]["content"], str)
        assert "[Image: thing]" in out[2]["content"]


# ─── _model_supports_vision ──────────────────────────────────────────────────


class TestModelSupportsVision:
    def test_missing_provider_or_model_returns_false(self):
        agent = _make_agent()
        agent.provider = ""
        agent.model = "claude-sonnet-4"
        assert agent._model_supports_vision() is False
        agent.provider = "anthropic"
        agent.model = ""
        assert agent._model_supports_vision() is False


    def test_none_caps_returns_false(self):
        agent = _make_agent()
        with patch("agent.models_dev.get_model_capabilities", return_value=None):
            assert agent._model_supports_vision() is False


    def test_top_level_model_override_wins(self):
        agent = _make_agent()
        agent.provider = "custom"
        agent.model = "my-llava"
        with patch("hermes_cli.config.load_config", return_value={"model": {"supports_vision": True}}), \
             patch("agent.models_dev.get_model_capabilities", return_value=None):
            assert agent._model_supports_vision() is True

    def test_top_level_model_override_wins_even_when_identity_missing(self):
        """A5: explicit model.supports_vision: true is honored before missing-identity fallback."""
        agent = _make_agent()
        agent.provider = ""
        agent.model = ""
        with patch("hermes_cli.config.load_config", return_value={"model": {"supports_vision": True}}):
            assert agent._model_supports_vision() is True


    def test_named_custom_provider_resolved_via_config_provider(self):
        # Named custom providers get runtime self.provider rewritten to
        # "custom" while the config keeps the original name under
        # model.provider. The override must still resolve.
        agent = _make_agent()
        agent.provider = "custom"
        agent.model = "my-llava"
        cfg = {
            "model": {"provider": "my-vllm", "default": "my-llava"},
            "providers": {"my-vllm": {"models": {"my-llava": {"supports_vision": True}}}},
        }
        with patch("hermes_cli.config.load_config", return_value=cfg), \
             patch("agent.models_dev.get_model_capabilities", return_value=None):
            assert agent._model_supports_vision() is True

    def test_image_input_mode_native_does_not_claim_unknown_model_supports_vision(self):
        """agent.image_input_mode: native skips pre-turn gateway enrichment; it does not make
        an unknown custom model claim vision capability during message prep."""
        agent = _make_agent()
        agent.provider = "custom"
        agent.model = "image-fixture"
        with patch("hermes_cli.config.load_config", return_value={"agent": {"image_input_mode": "native"}}), \
             patch("agent.models_dev.get_model_capabilities", return_value=None):
            assert agent._model_supports_vision() is False

    def test_requested_provider_is_forwarded_for_custom_provider_override(self):
        agent = _make_agent()
        agent.provider = "custom"
        agent.requested_provider = "my-vllm"
        agent.model = "my-llava"
        cfg = {
            "model": {"provider": "openrouter", "default": "something-else"},
            "providers": {"my-vllm": {"models": {"my-llava": {"supports_vision": True}}}},
        }
        with patch("hermes_cli.config.load_config", return_value=cfg), \
             patch("agent.models_dev.get_model_capabilities", return_value=None):
            assert agent._model_supports_vision() is True


# ─── oversized inline images (#132605) ───────────────────────────────────────


_TEST_CAP = 4 * 1024 * 1024


def _oversized_image_msg() -> dict:
    big = "data:image/png;base64," + "A" * (_TEST_CAP + 4)
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": "what is in this screenshot?"},
            {"type": "image_url", "image_url": {"url": big}},
        ],
    }


class TestOversizedDataUrlFallback:
    """Over-cap inline images must not reach the vision tool with an empty source
    (which reports the image as corrupt); the note states the real size reason."""

    @pytest.fixture(autouse=True)
    def _small_cap(self, monkeypatch):
        monkeypatch.setattr(VisionMessagePrepMixin, "_MAX_DATA_URL_BASE64_BYTES", _TEST_CAP)

    def test_oversized_data_url_never_calls_vision_tool(self):
        agent = _make_agent()
        with patch.object(agent, "_model_supports_vision", return_value=False), \
             patch("tools.vision_tools.vision_analyze_tool") as vision_call:
            out = agent._prepare_messages_for_non_vision_model([_oversized_image_msg()])
        vision_call.assert_not_called()
        content = out[0]["content"]
        assert isinstance(content, str)
        assert "over the 3 MiB limit" in content  # 4 MiB of base64 is a 3 MiB file
        assert "not rejected as corrupt" in content
        assert "what is in this screenshot?" in content

    def test_oversized_note_is_cached(self):
        agent = _make_agent()
        with patch.object(agent, "_model_supports_vision", return_value=False), \
             patch("tools.vision_tools.vision_analyze_tool") as vision_call:
            agent._prepare_messages_for_non_vision_model([_oversized_image_msg()])
            agent._prepare_messages_for_non_vision_model([_oversized_image_msg()])
        assert len(agent._anthropic_image_fallback_cache) == 1
        vision_call.assert_not_called()

    def test_small_data_url_still_calls_vision_tool(self):
        agent = _make_agent()

        async def fake_tool(image_url: str, user_prompt: str) -> str:
            import json as _json
            return _json.dumps({"analysis": "a cat on a keyboard"})

        with patch.object(agent, "_model_supports_vision", return_value=False), \
             patch("tools.vision_tools.vision_analyze_tool", fake_tool):
            out = agent._prepare_messages_for_non_vision_model([IMG_PARTS_USER_MSG])
        content = out[0]["content"]
        assert "a cat on a keyboard" in content
        assert "What's in this image?" in content

    def test_malformed_data_url_degrades_instead_of_raising(self):
        """A malformed base64 payload must fail only that image's fallback text,
        not the whole request build (the materialize call used to sit outside
        the try: that turns failures into "Image analysis failed: ...")."""
        agent = _make_agent()
        bad = {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is in this screenshot?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
            ],
        }
        with patch.object(agent, "_model_supports_vision", return_value=False), \
             patch("tools.vision_tools.vision_analyze_tool") as vision_call:
            out = agent._prepare_messages_for_non_vision_model([bad])
        vision_call.assert_not_called()
        content = out[0]["content"]
        assert isinstance(content, str)
        assert "Image analysis failed" in content
        assert "what is in this screenshot?" in content

    def test_local_write_failure_is_retried_not_cached(self):
        """A temporary directory error must neither expose paths nor poison later requests."""
        agent = _make_agent()

        async def fake_tool(image_url: str, user_prompt: str) -> str:
            return '{"analysis": "a cat on a keyboard"}'

        with patch.object(agent, "_model_supports_vision", return_value=False), \
             patch("tools.vision_tools.vision_analyze_tool", fake_tool):
            with patch("agent.vision_message_prep.tempfile.NamedTemporaryFile", side_effect=FileNotFoundError(2, "No usable temporary directory in /private/path")):
                first = agent._prepare_messages_for_non_vision_model([IMG_PARTS_USER_MSG])[0]["content"]
            second = agent._prepare_messages_for_non_vision_model([IMG_PARTS_USER_MSG])[0]["content"]
        assert "Image analysis failed locally" in first and "MiB limit" not in first
        assert "/private/path" not in first
        assert "a cat on a keyboard" in second
