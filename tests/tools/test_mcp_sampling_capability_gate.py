"""Image-capability gate tests for the MCP-sampling aux path (aux #108349 semantics).

An MCP server's ``sampling/createMessage`` with image parts lands in
``call_llm(task="mcp")`` (tools/mcp/elicitation.py). When the server pins no model, the
request auto-routes onto the main agent model; a KNOWN text-only main model must be
refused at the aux-call gate (``ImageIncapableRouteError`` → the handler's clean ErrorData)
instead of deterministically 400ing against a model that cannot accept images — a passing
happy-path vision test is NOT evidence the failure path works, so these tests drive the REAL
``call_llm`` (lower-level route patches only) and assert the refusal, never a mocked call_llm.
Unknown capability passes through; explicit provider/model pins are user-declared intent and
stay unscreened. The conversation loop is not a task= call and is untouched.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from mcp.types import ErrorData

from tools.mcp.connection import CreateMessageResult
from tools.mcp.elicitation import SamplingHandler

_TEST_PROVIDER = "ollama-cloud"  # concrete auto-resolved provider identity (gate-visible)


def _backend_client(model: str, *, content: str | None = None):
    """The auto-route's 'backend' client: tagged with its effective provider for the gate."""
    client = MagicMock(name="backend")
    client._hermes_aux_effective_provider = _TEST_PROVIDER
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop",
                                 message=SimpleNamespace(content=content or "saw it",
                                                         tool_calls=None))],
        model=model, usage=SimpleNamespace(total_tokens=5))
    return client


def _image_sampling_params():
    """Sampling params whose first message mirrors an MCP ImageContent block."""
    blocks = [
        SimpleNamespace(text="What is in this image?"),
        SimpleNamespace(mime_type="image/png", data="iVBORw0KGgo="),
    ]
    msg = SimpleNamespace(role="user", content=blocks, content_as_list=blocks)
    return SimpleNamespace(messages=[msg], maxTokens=100, modelPreferences=None,
                           temperature=None, stopSequences=None, tools=None, toolChoice=None)


def _text_sampling_params():
    text = SimpleNamespace(text="plain text")
    msg = SimpleNamespace(role="user", content=text, content_as_list=[text])
    return SimpleNamespace(messages=[msg], maxTokens=100, modelPreferences=None,
                           temperature=None, stopSequences=None, tools=None, toolChoice=None)


def _auto_route(backend, model: str):
    """Simulate the auto route: no server-pinned model, aux client = the backend client."""
    return (patch("agent.auxiliary_client._resolve_task_provider_model",
                  return_value=("auto", None, None, None, None)),
            patch("agent.auxiliary_client._get_cached_client", return_value=(backend, model)))


def test_image_sampling_refused_for_known_text_only_main_model():
    """Gate A: image-bearing server sampling + text-only main -> clean refusal, no wire call."""
    backend = _backend_client("deepseek-v4-flash")
    p_route, p_client = _auto_route(backend, "deepseek-v4-flash")
    with p_route, p_client, \
         patch("agent.auxiliary_client._main_model_supports_vision", return_value=False):
        handler = SamplingHandler("vision-server", {})
        result = asyncio.run(handler(None, _image_sampling_params()))

    assert isinstance(result, ErrorData)
    assert "text-only model" in result.message
    assert not backend.chat.completions.create.called  # image never reached the wire
    assert handler.metrics["errors"] == 1 and handler.metrics["requests"] == 0


def test_image_sampling_proceeds_for_capable_main_model():
    """Mirror: a vision-capable main model serves the same image-bearing sampling call."""
    backend = _backend_client("glm-5.3-flash", content="saw it")
    p_route, p_client = _auto_route(backend, "glm-5.3-flash")
    with p_route, p_client, \
         patch("agent.auxiliary_client._main_model_supports_vision", return_value=True):
        handler = SamplingHandler("vision-server", {})
        result = asyncio.run(handler(None, _image_sampling_params()))

    assert isinstance(result, CreateMessageResult)
    assert result.content.text == "saw it"
    assert backend.chat.completions.create.called
    assert handler.metrics["requests"] == 1


def test_text_sampling_unaffected_by_capability_gate():
    """A text-only sampling call passes the gate untouched even on a text-only main model."""
    backend = _backend_client("deepseek-v4-flash", content="hi there")
    p_route, p_client = _auto_route(backend, "deepseek-v4-flash")
    with p_route, p_client, \
         patch("agent.auxiliary_client._main_model_supports_vision",
               side_effect=AssertionError("text-only request must not consult capability")):
        handler = SamplingHandler("text-server", {})
        result = asyncio.run(handler(None, _text_sampling_params()))

    assert isinstance(result, CreateMessageResult)
    assert result.content.text == "hi there"
    assert backend.chat.completions.create.called
    assert handler.metrics["requests"] == 1


def test_explicit_model_pin_is_not_screened():
    """User/server-declared pins (auxiliary.mcp.*, model hints, base_url routes) stay unscreened."""
    backend = _backend_client("my-model", content="pinned ok")
    with patch("agent.auxiliary_client._resolve_task_provider_model",
               return_value=("custom", "my-model", "http://127.0.0.1:9999/v1", "sk-test", None)), \
         patch("agent.auxiliary_client._get_cached_client", return_value=(backend, "my-model")), \
         patch("agent.auxiliary_client._main_model_supports_vision",
               side_effect=AssertionError("must not screen user-declared pins")):
        handler = SamplingHandler("pinned-server", {})
        result = asyncio.run(handler(None, _image_sampling_params()))

    assert isinstance(result, CreateMessageResult)
    assert result.content.text == "pinned ok"


def test_request_carries_image_parts_detector():
    """Pure detector contract: image part types recognized, text-only passes."""
    from agent.auxiliary_client import _request_carries_image_parts

    assert _request_carries_image_parts(
        [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:..."}}]}]) is True
    assert _request_carries_image_parts(
        [{"role": "user", "content": [{"type": "input_image", "image_url": "data:..."}]}]) is True
    assert _request_carries_image_parts(
        [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]) is False
    assert _request_carries_image_parts([{"role": "user", "content": "plain string"}]) is False
    assert _request_carries_image_parts(None) is False
    # A system prompt (string) plus a user message with an image part.
    assert _request_carries_image_parts(
        [{"role": "system", "content": "sys"},
         {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:..."}}]}]) is True