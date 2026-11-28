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
    def test_no_images_passes_through(self):
        agent = _make_agent()
        msgs = [PLAIN_USER_MSG]
        out = agent._prepare_anthropic_messages_for_api(msgs)
        assert out is msgs  # unchanged reference

    def test_vision_capable_passes_images_through(self):
        """The Anthropic adapter handles image_url/input_image natively."""
        agent = _make_agent()
        with patch.object(agent, "_model_supports_vision", return_value=True):
            out = agent._prepare_anthropic_messages_for_api([IMG_PARTS_USER_MSG])
        # Passes through unchanged — image_url parts still present.
        assert out[0]["content"][1]["type"] == "image_url"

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

    def test_non_vision_strips_images(self):
        agent = _make_agent()
        agent.provider = "openrouter"
        agent.model = "qwen/qwen3-235b-a22b"
        with patch.object(agent, "_model_supports_vision", return_value=False), \
             patch.object(
                 agent,
                 "_describe_image_for_anthropic_fallback",
                 return_value="[Image description: a dog]",
             ):
            out = agent._prepare_messages_for_non_vision_model([IMG_PARTS_USER_MSG])
        content = out[0]["content"]
        assert isinstance(content, str)
        assert "[Image description: a dog]" in content
        assert "image_url" not in content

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


class TestModelSwitchVisionScoping:
    """Top-level ``model.supports_vision`` stays scoped to ``model.default`` /
    ``model.provider`` after switching models on the agent (#161016)."""

    def test_top_level_supports_vision_does_not_leak_after_model_switch(self, tmp_path, monkeypatch):
        import hermes_yaml as yaml
        from agent import models_dev

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        (tmp_path / "config.yaml").write_text(
            yaml.safe_dump(
                {
                    "model": {
                        "provider": "custom:my-proxy",
                        "default": "my-vl-model",
                        "supports_vision": True,
                    },
                    "agent": {"image_input_mode": "auto"},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(
            models_dev,
            "_models_dev_cache",
            {
                "openrouter": {
                    "id": "openrouter",
                    "models": {
                        "qwen/qwen3-coder": {
                            "id": "qwen/qwen3-coder",
                            "attachment": False,
                            "modalities": {"input": ["text"], "output": ["text"]},
                        },
                        "anthropic/claude-sonnet-4": {
                            "id": "anthropic/claude-sonnet-4",
                            "attachment": True,
                            "modalities": {"input": ["text", "image"], "output": ["text"]},
                        },
                    },
                }
            },
        )
        monkeypatch.setattr(models_dev, "_models_dev_cache_time", float("inf"))

        agent = _make_agent()
        agent.provider = "custom"
        agent.requested_provider = "custom:my-proxy"
        agent.model = "my-vl-model"
        assert agent._model_supports_vision() is True
        kept = agent._prepare_messages_for_non_vision_model([IMG_PARTS_USER_MSG])
        assert kept[0]["content"][1]["type"] == "image_url"

        # Same provider, switched to text-only model: must NOT inherit top-level supports_vision.
        agent.model = "my-text-only-model"
        assert agent._model_supports_vision() is False
        with patch.object(agent, "_describe_image_for_anthropic_fallback", return_value="[Image: chart]"):
            stripped_same_provider = agent._prepare_messages_for_non_vision_model([IMG_PARTS_USER_MSG])
        assert isinstance(stripped_same_provider[0]["content"], str)
        assert "[Image: chart]" in stripped_same_provider[0]["content"]
        assert "image_url" not in stripped_same_provider[0]["content"]

        # Same model name on a DIFFERENT custom proxy: provider mismatch rejects top-level override.
        agent.provider = "custom"
        agent.requested_provider = "custom:other-proxy"
        agent.model = "my-vl-model"
        assert agent._model_supports_vision() is False

        # Cross-provider switch to a text-only built-in model: must strip images.
        agent.provider = "openrouter"
        agent.requested_provider = ""
        agent.model = "qwen/qwen3-coder"
        assert agent._model_supports_vision() is False
        with patch.object(agent, "_describe_image_for_anthropic_fallback", return_value="[Image: diagram]"):
            stripped_cross_provider = agent._prepare_messages_for_non_vision_model([IMG_PARTS_USER_MSG])
        assert isinstance(stripped_cross_provider[0]["content"], str)
        assert "[Image: diagram]" in stripped_cross_provider[0]["content"]

        # Cross-provider switch to a vision-capable catalog model: keeps native images.
        agent.provider = "openrouter"
        agent.requested_provider = ""
        agent.model = "anthropic/claude-sonnet-4"
        assert agent._model_supports_vision() is True
        kept_vision = agent._prepare_messages_for_non_vision_model([IMG_PARTS_USER_MSG])
        assert kept_vision[0]["content"][1]["type"] == "image_url"
