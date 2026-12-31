"""A model whose name says it sees can sit on a server that does not: the guess must be taken back."""

from unittest.mock import patch

import pytest

from agent import image_routing
from agent.image_routing import decide_image_input_mode
from agent.turn_recovery import recover_before_classification
from agent.vision_message_prep import VisionMessagePrepMixin

MODEL = "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
# llama.cpp tools/server/server-common.cpp, raised as HTTP 500 when no --mmproj file is loaded.
LLAMA_CPP = "image input is not supported - hint: if this is unexpected, you may need to provide the mmproj"


class _Agent(VisionMessagePrepMixin):
    def __init__(self):
        self.provider, self.model, self.requested_provider = "custom", MODEL, ""
        self.api_mode, self.log_prefix, self.base_url = "chat_completions", "", "http://127.0.0.1:9/v1"
        self._image_rejecting_models: set = set()

    def _vprint(self, *_a, **_k):
        pass


def _refuse(agent, status, text):
    error = Exception(text)
    error.status_code = status
    messages = [{"role": "user", "content": [
        {"type": "text", "text": "What color?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]
    return recover_before_classification(
        agent, error, messages=messages, api_messages=messages, api_kwargs={}, active_system_prompt="")[0]


@pytest.mark.parametrize("status,text", [(500, LLAMA_CPP), (400, f"{MODEL} is not a multimodal model")])
@pytest.mark.parametrize("configured", [False, True])
def test_refused_image_retries_and_only_a_name_guess_returns_to_the_text_route(monkeypatch, status, text, configured):
    monkeypatch.setattr(image_routing, "_REFUSED_NAME_GUESSES", set(), raising=False)
    cfg = {"model": {"supports_vision": True}} if configured else {}
    agent = _Agent()
    with patch("agent.models_dev.get_model_capabilities", return_value=None), \
            patch("hermes_cli.config.load_config", return_value=cfg):
        assert decide_image_input_mode("custom", MODEL, cfg) == "native"
        assert _refuse(agent, status, text) is True
        # A guess is taken back, so images are described; an explicit setting stands and they are stripped.
        assert decide_image_input_mode("custom", MODEL, cfg) == ("native" if configured else "text")
        assert bool(agent._image_rejecting_models) is configured
        assert _refuse(agent, 500, "internal error") is False


def test_name_guess_does_not_put_images_in_tool_results():
    from tools.vision_tools import _native_tool_result_images

    with patch("agent.models_dev.get_model_capabilities", return_value=None):
        assert decide_image_input_mode("custom", MODEL, {}) == "native"
        assert _native_tool_result_images("custom", MODEL, {}) is False
        assert _native_tool_result_images("custom", MODEL, {"model": {"supports_vision": True}}) is True
