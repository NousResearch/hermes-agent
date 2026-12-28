"""MCP image-capability gate for auxiliary calls (#108349 semantics; upstream residual).

An MCP server sampling call (``call_llm(task="mcp")``, tools/mcp_tool_sampling.py) may carry
image parts and auto-routes onto the main agent model when the server pins no model. A KNOWN
text-only main model must be refused before the wire (``ImageIncapableRouteError``), and the
explicit-provider lane's main-agent-model rung must screen the same way — mirroring the
task="vision" gate upstream shipped in 6368ec6883f. Unknown capability passes through; configured
fallback_chain entries and explicit provider/model pins stay unscreened. The conversation loop is
not a task= call and is untouched.
"""
import logging
from unittest.mock import MagicMock, patch

import pytest

from agent import auxiliary_client as ac

_TEST_PROVIDER = "ollama-cloud"  # concrete auto-resolved provider identity (gate-visible)


def _image_messages():
    return [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]


def _text_messages():
    return [{"role": "user", "content": "what is in this image?"}]


def _backend_client(model: str, *, content="ok", fail: Exception | None = None):
    """The auto-route's 'backend' client: tagged with its effective provider for the gate."""
    client = MagicMock(name="backend")
    client._hermes_aux_effective_provider = _TEST_PROVIDER
    if fail is not None:
        client.chat.completions.create.side_effect = fail
    else:
        client.chat.completions.create.return_value = MagicMock(choices=[
            MagicMock(message=MagicMock(content=content))])
    return client


def _auto_route_patches(backend, model="deepseek-v4-flash", supports_vision: bool = False):
    """Simulate the auto route (server pinned no model): config->(auto, None), client->backend."""
    return (
        patch.object(ac, "_resolve_task_provider_model", return_value=("auto", None, None, None, None)),
        patch.object(ac, "_get_cached_client", return_value=(backend, model)),
        patch.object(ac, "_main_model_supports_vision", return_value=supports_vision),
    )


@pytest.mark.parametrize("supports_vision,expect_refusal", [(False, True), (True, False)])
def test_auto_routed_image_request_screened(supports_vision, expect_refusal):
    """Gate A: auto-routed image-bearing request is refused iff the target is known text-only."""
    backend = _backend_client("deepseek-v4-flash")
    p_route, p_client, p_vision = _auto_route_patches(backend, "deepseek-v4-flash", supports_vision)
    with p_route, p_client, p_vision, \
         patch.object(ac, "resolve_provider_client") as never_build:
        if expect_refusal:
            with pytest.raises(ac.ImageIncapableRouteError, match="text-only model"):
                ac.call_llm(task="mcp", messages=_image_messages(), max_tokens=100)
            never_build.assert_not_called()
        else:
            resp = ac.call_llm(task="mcp", messages=_image_messages(), max_tokens=100)
            assert resp.choices[0].message.content == "ok"


def test_auto_routed_text_request_not_screened():
    """The gate is content-aware: a text-only task=mcp request never consults capability."""
    backend = _backend_client("deepseek-v4-flash")
    p_route, p_client, _ = _auto_route_patches(backend, "deepseek-v4-flash", False)
    with p_route, p_client, \
         patch.object(ac, "_main_model_supports_vision",
                      side_effect=AssertionError("text-only request must not consult capability")):
        resp = ac.call_llm(task="mcp", messages=_text_messages(), max_tokens=100)
    assert resp.choices[0].message.content == "ok"


def test_explicit_provider_pin_not_screened(monkeypatch):
    """auxiliary.mcp.provider/model is user-declared intent: no capability screen."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "key")
    with patch.object(ac, "_resolve_task_provider_model",
                      return_value=("custom", "my-model", "http://127.0.0.1:9/v1", "key", None)), \
         patch.object(ac, "_get_cached_client",
                      return_value=(MagicMock(name="custom"), "my-model")), \
         patch.object(ac, "_main_model_supports_vision",
                      side_effect=AssertionError("must not screen a pinned provider")):
        resp = ac.call_llm(task="mcp", messages=_image_messages(), max_tokens=100)
    assert resp.choices[0].message.content  # returned a response object with content


def test_provider_without_vision_is_refused_whatever_the_catalog_says():
    """_PROVIDERS_WITHOUT_VISION endpoints refuse image-bearing auto routes regardless of model."""
    backend = _backend_client("kimi-coding-cn-model")
    with patch.object(ac, "_resolve_task_provider_model", return_value=("auto", None, None, None, None)), \
         patch.object(ac, "_get_cached_client", return_value=(backend, "kimi-coding-cn-model")), \
         patch.object(ac, "_main_model_supports_vision", return_value=True), \
         patch.object(backend, "_hermes_aux_effective_provider", "kimi-coding-cn"), \
         pytest.raises(ac.ImageIncapableRouteError, match="text-only model"):
        ac.call_llm(task="mcp", messages=_image_messages(), max_tokens=100)


def test_server_model_hint_is_not_screened():
    """A server-pinned model hint (resolved_model kwarg) is declared intent, not the automatic rung."""
    hinted = _backend_client("hinted-model", content="hint ok")
    with patch.object(ac, "_resolve_task_provider_model", return_value=("auto", None, None, None, None)), \
         patch.object(ac, "_get_cached_client", return_value=(hinted, "hinted-model")), \
         patch.object(ac, "_main_model_supports_vision",
                      side_effect=AssertionError("server model hint must not be screened")):
        resp = ac.call_llm(task="mcp", model="hinted-model", messages=_image_messages(), max_tokens=100)
    assert resp.choices[0].message.content == "hint ok"


def test_rung_refusal_for_image_bearing_explicit_provider(monkeypatch, caplog):
    """Gate B: a failed explicit-provider image request must not hand images to a text-only main model."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "key")
    caplog.set_level(logging.INFO, logger="agent.auxiliary_client")
    primary = _backend_client("m1", fail=ConnectionError("conn reset"))

    with patch.object(ac, "_resolve_task_provider_model",
                      return_value=("custom", "m1", "http://127.0.0.1:9/v1", "key", None)), \
         patch.object(ac, "_get_cached_client", return_value=(primary, "m1")), \
         patch.object(ac, "_main_model_supports_vision", return_value=False), \
         patch.object(ac, "_read_main_provider", return_value="zai"), \
         patch.object(ac, "_read_main_model", return_value="glm-5.3"), \
         patch.object(ac, "_try_configured_fallback_chain", return_value=(None, None, "")), \
         patch.object(ac, "resolve_provider_client") as never_build:
        with pytest.raises(ConnectionError, match="conn reset"):
            ac.call_llm(task="mcp", messages=_image_messages(), max_tokens=100)
    never_build.assert_not_called()  # main-agent client must never even be built
    assert any("accepts no image input" in r.getMessage() for r in caplog.records)


def test_rung_passes_image_request_to_capable_main_model(monkeypatch):
    """Mirror: a vision-capable main model still receives the rung (no over-refusal)."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "key")
    primary = _backend_client("m1", fail=ConnectionError("conn reset"))
    fb = MagicMock(name="main-agent-model")
    fb.chat.completions.create.return_value = MagicMock(choices=[
        MagicMock(message=MagicMock(content="served-by-main"))])

    with patch.object(ac, "_resolve_task_provider_model",
                      return_value=("custom", "m1", "http://127.0.0.1:9/v1", "key", None)), \
         patch.object(ac, "_get_cached_client", return_value=(primary, "m1")), \
         patch.object(ac, "_main_model_supports_vision", return_value=True), \
         patch.object(ac, "_read_main_provider", return_value="zai"), \
         patch.object(ac, "_read_main_model", return_value="glm-5.3"), \
         patch.object(ac, "_try_configured_fallback_chain", return_value=(None, None, "")), \
         patch.object(ac, "resolve_provider_client", return_value=(fb, "glm-5.3")):
        resp = ac.call_llm(task="mcp", messages=_image_messages(), max_tokens=100)
    assert resp.choices[0].message.content == "served-by-main"


def test_rung_text_request_reaches_main_model_unscreened(monkeypatch):
    """Rung flag is content-aware: text-only requests on the explicit lane pass through untouched."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "key")
    primary = _backend_client("m1", fail=ConnectionError("conn reset"))
    fb = MagicMock(name="main-agent-model")
    fb.chat.completions.create.return_value = MagicMock(choices=[
        MagicMock(message=MagicMock(content="served-by-main"))])

    with patch.object(ac, "_resolve_task_provider_model",
                      return_value=("custom", "m1", "http://127.0.0.1:9/v1", "key", None)), \
         patch.object(ac, "_get_cached_client", return_value=(primary, "m1")), \
         patch.object(ac, "_main_model_supports_vision",
                      side_effect=AssertionError("text-only request must not consult capability")), \
         patch.object(ac, "_read_main_provider", return_value="zai"), \
         patch.object(ac, "_read_main_model", return_value="glm-5.3"), \
         patch.object(ac, "_try_configured_fallback_chain", return_value=(None, None, "")), \
         patch.object(ac, "resolve_provider_client", return_value=(fb, "glm-5.3")):
        resp = ac.call_llm(task="mcp", messages=_text_messages(), max_tokens=100)
    assert resp.choices[0].message.content == "served-by-main"


def test_other_tasks_unaffected():
    """task="compression" with the exact same inputs stays untouched by the gate (scope check)."""
    backend = _backend_client("deepseek-v4-flash")
    p_route, p_client, p_vision = _auto_route_patches(backend, "deepseek-v4-flash", False)
    with p_route, p_client, p_vision:
        resp = ac.call_llm(task="compression", messages=_image_messages(), max_tokens=100)
    assert resp.choices[0].message.content == "ok"