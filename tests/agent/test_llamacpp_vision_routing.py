"""Regression for #135837: external llama.cpp routers expose per-model vision metadata."""

from unittest.mock import patch

import httpx

from agent.image_routing import decide_image_input_mode
from agent.model_metadata_llamacpp import query_llamacpp_supports_vision


BASE = "http://127.0.0.1:9931/v1"
VISION = "ggml-org/Inkling-2-Mini-GGUF:NVFP4"
TEXT = "local-text"
CFG = {"model": {"provider": "llama-app", "base_url": BASE}}


def _mock_get(handler):
    def get(url, *, headers=None, params=None, **kwargs):
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            return client.get(url, headers=headers, params=params)

    return get


def _row(model, inputs, *, status="unloaded", aliases=()):
    return {
        "id": model,
        "owned_by": "llamacpp",
        "status": {"value": status},
        "aliases": list(aliases),
        "architecture": {"input_modalities": inputs},
    }


def test_router_routes_each_model_without_loading_workers():
    requests = []

    def handler(request):
        requests.append(request)
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [
            _row(TEXT, ["text"], status="loaded"),
            _row(VISION, ["text", "image"]),
        ]})

    with patch("agent.model_metadata_http.get", side_effect=_mock_get(handler)), \
         patch("agent.model_metadata._LOCAL_CTX_PROBE_CACHE", {}), \
         patch("agent.model_metadata._endpoint_blackholed", return_value=False), \
         patch("agent.models_dev.get_model_capabilities", return_value=None), \
         patch("agent.image_routing._should_probe_ollama_vision", return_value=False):
        assert decide_image_input_mode("llama-app", VISION, CFG) == "native"
        # Use a separate client scope for uncached requests; the positive result
        # is reused on the next screenshot for the same endpoint and model.
        assert decide_image_input_mode("llama-app", VISION, CFG) == "native"
        assert len(requests) == 1

    with patch("agent.model_metadata_http.get", side_effect=_mock_get(handler)), \
         patch("agent.model_metadata._LOCAL_CTX_PROBE_CACHE", {}), \
         patch("agent.model_metadata._endpoint_blackholed", return_value=False):
        assert query_llamacpp_supports_vision(TEXT, BASE) is False


def test_props_fallback_is_model_scoped_and_never_autoloads():
    def handler(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": VISION, "owned_by": "llamacpp"}]})
        assert request.url.path == "/props"
        assert request.url.params["model"] == VISION
        assert request.url.params["autoload"] == "false"
        return httpx.Response(200, json={"modalities": {"vision": True}})

    with patch("agent.model_metadata_http.get", side_effect=_mock_get(handler)), \
         patch("agent.model_metadata._LOCAL_CTX_PROBE_CACHE", {}), \
         patch("agent.model_metadata._endpoint_blackholed", return_value=False), \
         patch("agent.model_metadata.detect_local_server_type", return_value="llamacpp"):
        assert query_llamacpp_supports_vision(VISION, BASE) is True


def test_unloaded_vision_model_can_be_resolved_by_alias():
    alias = "inkling-local"

    def handler(request):
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [
            _row(VISION, ["text", "image"], aliases=[alias]),
        ]})

    with patch("agent.model_metadata_http.get", side_effect=_mock_get(handler)), \
         patch("agent.model_metadata._LOCAL_CTX_PROBE_CACHE", {}), \
         patch("agent.model_metadata._endpoint_blackholed", return_value=False):
        assert query_llamacpp_supports_vision(alias, BASE) is True


def test_unloaded_text_only_metadata_is_not_authoritative():
    requests = []

    def handler(request):
        requests.append(request.url.path)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [_row(TEXT, ["text"])]})
        assert request.url.path in ("/props", "/v1/props")
        assert request.url.params["model"] == TEXT
        assert request.url.params["autoload"] == "false"
        return httpx.Response(400, json={"error": {"message": "Model is not loaded"}})

    with patch("agent.model_metadata_http.get", side_effect=_mock_get(handler)), \
         patch("agent.model_metadata._LOCAL_CTX_PROBE_CACHE", {}), \
         patch("agent.model_metadata._endpoint_blackholed", return_value=False), \
         patch("agent.model_metadata.detect_local_server_type", return_value="llamacpp"):
        assert query_llamacpp_supports_vision(TEXT, BASE) is None
        assert requests == ["/v1/models", "/props", "/v1/props"]


def test_offline_vision_probe_does_not_contact_server():
    from agent import model_metadata_http

    with model_metadata_http.offline(), patch("agent.model_metadata_http.get") as get:
        assert query_llamacpp_supports_vision(VISION, BASE) is None
        get.assert_not_called()


def test_vision_cache_is_scoped_to_endpoint_and_credential():
    requests = []

    def handler(request):
        requests.append((request.url.port, request.headers.get("Authorization")))
        return httpx.Response(200, json={"data": [_row(VISION, ["text", "image"])]})

    with patch("agent.model_metadata_http.get", side_effect=_mock_get(handler)), \
         patch("agent.model_metadata._LOCAL_CTX_PROBE_CACHE", {}), \
         patch("agent.model_metadata._endpoint_blackholed", return_value=False):
        assert query_llamacpp_supports_vision(VISION, BASE, "test-key-a") is True
        assert query_llamacpp_supports_vision(VISION, BASE, "test-key-a") is True
        assert query_llamacpp_supports_vision(VISION, BASE, "test-key-b") is True
        assert query_llamacpp_supports_vision(VISION, "http://127.0.0.1:9932/v1", "test-key-a") is True
    assert requests == [(9931, "Bearer test-key-a"), (9931, "Bearer test-key-b"), (9932, "Bearer test-key-a")]
