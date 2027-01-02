"""Tests for _query_local_context_length and the local server fallback in
get_model_context_length.

All tests use synthetic inputs; nothing touches a real provider. The credential-scope regression
serves its synthetic answers from a loopback socket, because the leak only shows over real HTTP.
"""

import http.server
import json
import socket
import threading
from unittest.mock import MagicMock, patch

import pytest



@pytest.fixture(autouse=True)
def _clear_local_ctx_probe_cache(monkeypatch):
    """Reset the in-process local-probe TTL cache around every test.

    _query_local_context_length memoizes probes per (model, base_url) for a
    short TTL to bound the probe rate on hot paths. In tests that mock httpx
    to return different responses for the same (model, base_url), a stale
    cache entry would leak across cases — clear it before and after each test.
    """
    import agent.model_metadata as _mm

    # A previous case's server-type verdict would bypass this case's HTTP mock.
    monkeypatch.setattr(_mm, "_endpoint_probe_path_cache", {})
    _mm._LOCAL_CTX_PROBE_CACHE.clear()
    yield
    _mm._LOCAL_CTX_PROBE_CACHE.clear()



# ---------------------------------------------------------------------------
# _query_local_context_length — unit tests with mocked httpx
# ---------------------------------------------------------------------------

class TestQueryLocalContextLengthOllama:
    """_query_local_context_length with server_type == 'ollama'."""

    def _make_resp(self, status_code, body):
        resp = MagicMock()
        resp.status_code = status_code
        resp.json.return_value = body
        return resp


    def test_ollama_parameters_num_ctx(self):
        """Falls back to num_ctx in parameters string when model_info lacks context_length."""
        from agent.model_metadata import _query_local_context_length

        show_resp = self._make_resp(200, {
            "model_info": {},
            "parameters": "num_ctx 32768\ntemperature 0.7\n"
        })
        models_resp = self._make_resp(404, {})

        client_mock = MagicMock()
        client_mock.__enter__ = lambda s: client_mock
        client_mock.__exit__ = MagicMock(return_value=False)
        client_mock.post.return_value = show_resp
        client_mock.get.return_value = models_resp

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"), \
             patch("httpx.Client", return_value=client_mock):
            result = _query_local_context_length("some-model", "http://localhost:11434/v1")

        assert result == 32768


    def test_ollama_show_404_falls_through(self):
        """When /api/show returns 404, falls through to /v1/models/{model}."""
        from agent.model_metadata import _query_local_context_length

        show_resp = self._make_resp(404, {})
        model_detail_resp = self._make_resp(200, {"max_model_len": 65536})

        client_mock = MagicMock()
        client_mock.__enter__ = lambda s: client_mock
        client_mock.__exit__ = MagicMock(return_value=False)
        client_mock.post.return_value = show_resp
        client_mock.get.return_value = model_detail_resp

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"), \
             patch("httpx.Client", return_value=client_mock):
            result = _query_local_context_length("some-model", "http://localhost:11434/v1")

        assert result == 65536


class TestQueryLocalContextLengthVllm:
    """_query_local_context_length with vLLM-style /v1/models/{model} response."""

    def _make_resp(self, status_code, body):
        resp = MagicMock()
        resp.status_code = status_code
        resp.json.return_value = body
        return resp

    def test_detail_branch_reads_context_window_not_output_cap(self):
        """A payload carrying BOTH a context window and an output cap must
        resolve to the context window.

        An OpenAI-compatible ``/v1/models/{id}`` passthrough (LiteLLM, an
        Anthropic-compat shim, a cloud proxy) returns ``max_input_tokens`` —
        the context window — alongside ``max_tokens``, the max *output*
        tokens.  Reading ``max_tokens`` collapses a 1M-context model to its
        128K output cap and drives premature auto-compaction.

        Contract asserted: when a describe payload contains both classes of
        key, the resolver returns the ``_CONTEXT_LENGTH_KEYS`` value, never
        the ``_MAX_COMPLETION_KEYS`` one.
        """
        from agent.model_metadata import _query_local_context_length

        detail_resp = self._make_resp(200, {
            "type": "model",
            "id": "some-model",
            "max_input_tokens": 1000000,   # context window
            "max_tokens": 128000,          # max OUTPUT tokens — not a window
        })

        client_mock = MagicMock()
        client_mock.__enter__ = lambda s: client_mock
        client_mock.__exit__ = MagicMock(return_value=False)
        client_mock.post.return_value = self._make_resp(404, {})
        client_mock.get.return_value = detail_resp

        with patch("agent.model_metadata.detect_local_server_type", return_value="vllm"), \
             patch("httpx.Client", return_value=client_mock):
            result = _query_local_context_length("some-model", "http://localhost:8000/v1")

        assert result == 1000000, (
            f"must resolve the context window, not the output cap; got {result}"
        )

    def test_list_branch_reads_context_window_not_output_cap(self):
        """Same contract on the sibling ``/v1/models`` LIST branch.

        Both probe branches must share one definition of "context window";
        fixing only the detail branch would leave the identical bug reachable
        whenever the per-model describe endpoint 404s.
        """
        from agent.model_metadata import _query_local_context_length

        detail_miss = self._make_resp(404, {})
        list_resp = self._make_resp(200, {"data": [
            {"id": "some-model", "max_input_tokens": 1000000, "max_tokens": 128000},
        ]})

        client_mock = MagicMock()
        client_mock.__enter__ = lambda s: client_mock
        client_mock.__exit__ = MagicMock(return_value=False)
        client_mock.post.return_value = self._make_resp(404, {})
        # first GET is /v1/models/{model} (miss), second is /v1/models (list)
        client_mock.get.side_effect = [detail_miss, list_resp]

        with patch("agent.model_metadata.detect_local_server_type", return_value="vllm"), \
             patch("httpx.Client", return_value=client_mock):
            result = _query_local_context_length("some-model", "http://localhost:8000/v1")

        assert result == 1000000, (
            f"list branch must resolve the context window, not the output cap; got {result}"
        )

    def test_probe_agrees_with_the_module_key_vocabulary(self):
        """Invariant: the probe's notion of a context window is the module's.

        ``_CONTEXT_LENGTH_KEYS`` / ``_MAX_COMPLETION_KEYS`` are the single
        source of truth for this distinction.  Asserting the relation (rather
        than a frozen key list) keeps the guard correct as the vocabulary
        grows, and fails if a probe branch ever re-hardcodes its own keys.
        """
        from agent import model_metadata as mm

        assert "max_tokens" in mm._MAX_COMPLETION_KEYS
        assert "max_tokens" not in mm._CONTEXT_LENGTH_KEYS
        # No key may be classified as both a window and an output cap.
        assert not (set(mm._CONTEXT_LENGTH_KEYS) & set(mm._MAX_COMPLETION_KEYS))

        # Every context key the module recognises is honoured by the flat
        # reader the probe branches use, and no completion key ever is.
        for key in mm._CONTEXT_LENGTH_KEYS:
            assert mm._extract_flat_context_length({key: 123456}) == 123456, key
        for key in mm._MAX_COMPLETION_KEYS:
            assert mm._extract_flat_context_length({key: 123456}) is None, key


class TestQueryLocalContextLengthModelsList:
    """_query_local_context_length: falls back to /v1/models list."""

    def _make_resp(self, status_code, body):
        resp = MagicMock()
        resp.status_code = status_code
        resp.json.return_value = body
        return resp

    def test_models_list_max_model_len(self):
        """Finds context length for model in /v1/models list."""
        from agent.model_metadata import _query_local_context_length

        list_resp = self._make_resp(200, {
            "data": [
                {"id": "other-model", "max_model_len": 4096},
                {"id": "omnicoder-9b", "max_model_len": 131072},
            ]
        })

        client_mock = MagicMock()
        client_mock.__enter__ = lambda s: client_mock
        client_mock.__exit__ = MagicMock(return_value=False)
        client_mock.post.return_value = self._make_resp(404, {})
        client_mock.get.return_value = list_resp

        with patch("agent.model_metadata.detect_local_server_type", return_value=None), \
             patch("httpx.Client", return_value=client_mock):
            result = _query_local_context_length("omnicoder-9b", "http://localhost:1234")

        assert result == 131072

    def test_models_list_model_not_found_returns_none(self):
        """Returns None when the model is absent from a multi-model /v1/models
        list. (Single-model servers are accepted even when the configured name
        doesn't match the reported id — see the llama.cpp tests below.)"""
        from agent.model_metadata import _query_local_context_length

        list_resp = self._make_resp(200, {
            "data": [
                {"id": "other-model", "max_model_len": 4096},
                {"id": "yet-another-model", "max_model_len": 8192},
            ]
        })

        client_mock = MagicMock()
        client_mock.__enter__ = lambda s: client_mock
        client_mock.__exit__ = MagicMock(return_value=False)
        client_mock.post.return_value = self._make_resp(404, {})
        client_mock.get.return_value = list_resp

        with patch("agent.model_metadata.detect_local_server_type", return_value=None), \
             patch("httpx.Client", return_value=client_mock):
            result = _query_local_context_length("omnicoder-9b", "http://localhost:1234")

        assert result is None

    def test_models_list_llamacpp_meta_n_ctx_sole_model(self):
        """llama.cpp nests the runtime context under meta.n_ctx and serves a
        single model whose id (a GGUF path) doesn't match the configured name.

        The sole model should be accepted and meta.n_ctx read, instead of
        returning None and falling back to a family default (e.g. qwen=131072).
        """
        from agent.model_metadata import _query_local_context_length

        list_resp = self._make_resp(200, {
            "data": [
                {
                    "id": "/app/models/qwen3.6-35b.gguf",
                    "meta": {"n_ctx": 256000, "n_ctx_train": 262144},
                }
            ]
        })

        def side_effect(url, **kwargs):
            # Unrecognised server (None): the detail probe is skipped, so /v1/models
            # is the first and only GET (#25848).
            return list_resp  # /v1/models

        client_mock = MagicMock()
        client_mock.__enter__ = lambda s: client_mock
        client_mock.__exit__ = MagicMock(return_value=False)
        client_mock.post.return_value = self._make_resp(404, {})
        client_mock.get.side_effect = side_effect

        with patch("agent.model_metadata.detect_local_server_type", return_value=None), \
             patch("httpx.Client", return_value=client_mock):
            result = _query_local_context_length("qwen3.6-35b", "http://localhost:8080")

        assert result == 256000

class TestContextLengthFromModelPayload:
    """Anthropic / Anthropic-proxy model objects expose max_input_tokens
    (context window) and max_tokens (max OUTPUT). The local probe must not
    treat max_tokens as the context window."""


    def test_returns_none_for_empty_payload(self):
        from agent.model_metadata import _context_length_from_model_payload

        assert _context_length_from_model_payload({}) is None
        assert _context_length_from_model_payload(None) is None  # type: ignore[arg-type]


class TestQueryLocalContextLengthLmStudio:
    """_query_local_context_length with LM Studio native /api/v1/models response."""

    def _make_resp(self, status_code, body):
        resp = MagicMock()
        resp.status_code = status_code
        resp.json.return_value = body
        return resp

    def _make_client(self, native_resp, detail_resp, list_resp):
        """Build a mock httpx.Client with sequenced GET responses."""
        client_mock = MagicMock()
        client_mock.__enter__ = lambda s: client_mock
        client_mock.__exit__ = MagicMock(return_value=False)
        client_mock.post.return_value = self._make_resp(404, {})

        responses = [native_resp, detail_resp, list_resp]
        call_idx = [0]

        def get_side_effect(url, **kwargs):
            idx = call_idx[0]
            call_idx[0] += 1
            if idx < len(responses):
                return responses[idx]
            return self._make_resp(404, {})

        client_mock.get.side_effect = get_side_effect
        return client_mock

    def test_lmstudio_exact_key_match(self):
        """Resolves loaded ctx when key matches exactly."""
        from agent.model_metadata import _query_local_context_length

        native_resp = self._make_resp(200, {
            "models": [
                {"key": "nvidia/nvidia-nemotron-super-49b-v1",
                 "id": "nvidia/nvidia-nemotron-super-49b-v1",
                 "max_context_length": 1_048_576,
                 "loaded_instances": [{"config": {"context_length": 131072}}]},
            ]
        })
        client_mock = self._make_client(
            native_resp,
            self._make_resp(404, {}),
            self._make_resp(404, {}),
        )

        with patch("agent.model_metadata.detect_local_server_type", return_value="lm-studio"), \
             patch("httpx.Client", return_value=client_mock):
            result = _query_local_context_length(
                "nvidia/nvidia-nemotron-super-49b-v1", "http://192.168.1.22:1234/v1"
            )

        assert result == 131072





    def test_lmstudio_native_api_base_url_is_not_doubled(self):
        from agent.model_metadata import _query_local_context_length

        native_resp = self._make_resp(200, {
            "models": [
                {
                    "key": "publisher/model-a",
                    "id": "publisher/model-a",
                    "loaded_instances": [{"config": {"context_length": 32768}}],
                },
            ]
        })
        client_mock = self._make_client(
            native_resp,
            self._make_resp(404, {}),
            self._make_resp(404, {}),
        )

        with patch("agent.model_metadata.detect_local_server_type", return_value="lm-studio"), \
             patch("httpx.Client", return_value=client_mock):
            result = _query_local_context_length("publisher/model-a", "http://localhost:1234/api/v1")

        assert result == 32768
        assert client_mock.get.call_args_list[0].args[0] == "http://localhost:1234/api/v1/models"


class TestDetectLocalServerTypeAuth:
    def test_passes_bearer_token_to_probe_requests(self):
        from agent.model_metadata import detect_local_server_type

        resp = MagicMock()
        resp.status_code = 200

        client_mock = MagicMock()
        client_mock.__enter__ = lambda s: client_mock
        client_mock.__exit__ = MagicMock(return_value=False)
        client_mock.get.return_value = resp

        with patch("httpx.Client", return_value=client_mock) as mock_client:
            result = detect_local_server_type("http://localhost:1234/v1", api_key="lm-token")

        assert result == "lm-studio"
        assert mock_client.call_args.kwargs["headers"] == {
            "Authorization": "Bearer lm-token"
        }

    def test_native_api_base_url_is_not_doubled(self):
        from agent.model_metadata import detect_local_server_type

        resp = MagicMock()
        resp.status_code = 200

        client_mock = MagicMock()
        client_mock.__enter__ = lambda s: client_mock
        client_mock.__exit__ = MagicMock(return_value=False)
        client_mock.get.return_value = resp

        result = None
        with patch("httpx.Client", return_value=client_mock):
            result = detect_local_server_type("http://localhost:1234/api/v1")

        assert result == "lm-studio"
        assert client_mock.get.call_args_list[0].args[0] == "http://localhost:1234/api/v1/models"


class TestDetectLocalServerTypeHost:

    def test_non_localhost_urls_unchanged(self):
        """Non-localhost URLs should not be modified."""
        from agent.model_metadata import detect_local_server_type

        client_mock = MagicMock()
        client_mock.__enter__ = lambda s: client_mock
        client_mock.__exit__ = MagicMock(return_value=False)
        resp = MagicMock()
        resp.status_code = 404
        client_mock.get.return_value = resp

        with patch("httpx.Client", return_value=client_mock):
            detect_local_server_type("http://192.168.1.100:8080")

        for call in client_mock.get.call_args_list:
            url = call[0][0]
            assert "192.168.1.100" in url



class TestFetchEndpointModelMetadataLmStudio:
    """fetch_endpoint_model_metadata should use LM Studio's native models endpoint."""

    def _make_resp(self, body):
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = body
        return resp

    def test_uses_native_models_endpoint_only(self):
        from agent.model_metadata import fetch_endpoint_model_metadata

        native_resp = self._make_resp(
            {
                "models": [
                    {
                        "key": "lmstudio-community/Qwen3.5-27B-GGUF/Qwen3.5-27B-Q8_0.gguf",
                        "id": "lmstudio-community/Qwen3.5-27B-GGUF/Qwen3.5-27B-Q8_0.gguf",
                        "max_context_length": 1_048_576,
                        "loaded_instances": [
                            {"config": {"context_length": 131072}}
                        ],
                    }
                ]
            }
        )

        with patch("agent.model_metadata.detect_local_server_type", return_value="lm-studio"), \
             patch("agent.model_metadata_http.get", return_value=native_resp) as mock_get:
            result = fetch_endpoint_model_metadata(
                "http://localhost:1234/v1",
                api_key="lm-token",
                force_refresh=True,
            )

        assert mock_get.call_count == 1
        assert mock_get.call_args[0][0] == "http://localhost:1234/api/v1/models"
        assert mock_get.call_args.kwargs["headers"] == {
            "Authorization": "Bearer lm-token"
        }
        assert result["lmstudio-community/Qwen3.5-27B-GGUF/Qwen3.5-27B-Q8_0.gguf"]["context_length"] == 131072
        assert result["Qwen3.5-27B-GGUF/Qwen3.5-27B-Q8_0.gguf"]["context_length"] == 131072

    def test_native_api_base_url_is_not_doubled(self):
        from agent.model_metadata import fetch_endpoint_model_metadata

        native_resp = self._make_resp(
            {
                "models": [
                    {
                        "key": "publisher/model-a",
                        "id": "publisher/model-a",
                        "loaded_instances": [
                            {"config": {"context_length": 65536}}
                        ],
                    }
                ]
            }
        )

        with patch("agent.model_metadata.detect_local_server_type", return_value="lm-studio"), \
             patch("agent.model_metadata_http.get", return_value=native_resp) as mock_get:
            result = fetch_endpoint_model_metadata(
                "http://localhost:1234/api/v1",
                force_refresh=True,
            )

        assert mock_get.call_args[0][0] == "http://localhost:1234/api/v1/models"
        assert result["publisher/model-a"]["context_length"] == 65536


class TestQueryLocalContextLengthNetworkError:
    """_query_local_context_length handles network failures gracefully."""

    def test_connection_error_returns_none(self):
        """Returns None when the server is unreachable."""
        from agent.model_metadata import _query_local_context_length

        client_mock = MagicMock()
        client_mock.__enter__ = lambda s: client_mock
        client_mock.__exit__ = MagicMock(return_value=False)
        client_mock.post.side_effect = Exception("Connection refused")
        client_mock.get.side_effect = Exception("Connection refused")

        with patch("agent.model_metadata.detect_local_server_type", return_value=None), \
             patch("httpx.Client", return_value=client_mock):
            result = _query_local_context_length("omnicoder-9b", "http://localhost:11434/v1")

        assert result is None


class TestQueryLocalContextLengthUnrecognisedServer:
    """_query_local_context_length skips admin-gated probe for unrecognised servers."""

    def _make_resp(self, status_code, body):
        resp = MagicMock()
        resp.status_code = status_code
        resp.json.return_value = body
        return resp

    def test_unrecognised_server_skips_single_model_probe(self):
        """When server_type is None, /v1/models/{model} is not probed.

        LiteLLM proxies gate GET /v1/models/{model} behind admin auth and log
        an ERROR even though the 401 falls through.  The function should skip
        this probe entirely and go straight to the /v1/models list endpoint.
        """
        from agent.model_metadata import _query_local_context_length

        list_resp = self._make_resp(200, {
            "data": [
                {"id": "my-model", "context_length": 32768},
            ]
        })

        client_mock = MagicMock()
        client_mock.__enter__ = lambda s: client_mock
        client_mock.__exit__ = MagicMock(return_value=False)
        client_mock.post.return_value = self._make_resp(404, {})
        client_mock.get.return_value = list_resp

        with patch("agent.model_metadata.detect_local_server_type", return_value=None), \
             patch("httpx.Client", return_value=client_mock):
            result = _query_local_context_length("my-model", "http://litellm-proxy:4000/v1")

        assert result == 32768
        # Verify only the /v1/models list was called, not /v1/models/{model}
        get_urls = [call.args[0] for call in client_mock.get.call_args_list]
        assert not any("/v1/models/my-model" in url for url in get_urls), \
            f"Should not probe /v1/models/{{model}} for unrecognised server, but got: {get_urls}"

    def test_known_server_type_probes_single_model(self):
        """When server_type is known, /v1/models/{model} IS probed."""
        from agent.model_metadata import _query_local_context_length

        detail_resp = self._make_resp(200, {"max_model_len": 65536})

        client_mock = MagicMock()
        client_mock.__enter__ = lambda s: client_mock
        client_mock.__exit__ = MagicMock(return_value=False)
        client_mock.post.return_value = self._make_resp(404, {})
        client_mock.get.return_value = detail_resp

        with patch("agent.model_metadata.detect_local_server_type", return_value="vllm"), \
             patch("httpx.Client", return_value=client_mock):
            result = _query_local_context_length("my-model", "http://vllm-server:8000/v1")

        assert result == 65536
        get_urls = [call.args[0] for call in client_mock.get.call_args_list]
        assert any("/v1/models/my-model" in url for url in get_urls), \
            f"Should probe /v1/models/{{model}} for vllm server, but got: {get_urls}"


# ---------------------------------------------------------------------------
# get_model_context_length — integration-style tests with mocked helpers
# ---------------------------------------------------------------------------

class TestGetModelContextLengthLocalFallback:
    """get_model_context_length uses local server query before falling back to 2M."""



    def test_local_endpoint_stale_cache_reconciled_from_live_probe(self):
        """Stale disk cache must yield to a live local max_model_len probe."""
        from agent.model_metadata import get_model_context_length

        model = "NousResearch/Hermes-3-Llama-3.1-70B"
        base = "http://192.168.1.50:8000/v1"

        with patch("agent.model_metadata.get_cached_context_length", return_value=131072), \
             patch("agent.model_metadata.fetch_endpoint_model_metadata", return_value={}), \
             patch("agent.model_metadata.fetch_model_metadata", return_value={}), \
             patch("agent.model_metadata._query_ollama_api_show", return_value=None), \
             patch("agent.model_metadata._is_custom_endpoint", return_value=False), \
             patch("agent.model_metadata.is_local_endpoint", return_value=True), \
             patch("agent.model_metadata._query_local_context_length", return_value=32768), \
             patch("agent.model_metadata._invalidate_cached_context_length") as mock_invalidate, \
             patch("agent.model_metadata.save_context_length") as mock_save:
            result = get_model_context_length(model, base, provider="custom")

        assert result == 32768
        mock_invalidate.assert_called_once_with(model, base, api_key="")
        mock_save.assert_not_called()



    def test_cached_result_skips_local_query(self):
        """Cached context length is returned without querying the local server."""
        from agent.model_metadata import get_model_context_length

        with patch("agent.model_metadata.get_cached_context_length", return_value=65536), \
             patch("agent.model_metadata.is_local_endpoint", return_value=False), \
             patch("agent.model_metadata._query_local_context_length") as mock_query:
            result = get_model_context_length(
                "omnicoder-9b", "https://api.example.com/v1"
            )

        assert result == 65536
        mock_query.assert_not_called()



class TestLocalContextProbeTTLCache:
    """The in-process TTL cache collapses back-to-back probes for the same
    (model, base_url) into one network round-trip (bounds probe rate on hot
    paths like banner + /model switch + compressor update within one startup),
    while a different key still probes."""

    def _make_resp(self, status_code, body):
        resp = MagicMock()
        resp.status_code = status_code
        resp.json.return_value = body
        return resp

    def test_second_call_within_ttl_does_not_reprobe(self):
        from agent.model_metadata import _query_local_context_length

        show_resp = self._make_resp(200, {"model_info": {"llama.context_length": 32768}})
        models_resp = self._make_resp(404, {})
        client_mock = MagicMock()
        client_mock.__enter__ = lambda s: client_mock
        client_mock.__exit__ = MagicMock(return_value=False)
        client_mock.post.return_value = show_resp
        client_mock.get.return_value = models_resp

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama") as detect, \
             patch("httpx.Client", return_value=client_mock):
            first = _query_local_context_length("m", "http://localhost:11434/v1")
            second = _query_local_context_length("m", "http://localhost:11434/v1")

        assert first == 32768
        assert second == 32768
        # Only the first call hits the network; the second is served from cache.
        assert detect.call_count == 1

    def test_different_key_still_probes(self):
        from agent.model_metadata import _query_local_context_length

        show_resp = self._make_resp(200, {"model_info": {"llama.context_length": 32768}})
        models_resp = self._make_resp(404, {})
        client_mock = MagicMock()
        client_mock.__enter__ = lambda s: client_mock
        client_mock.__exit__ = MagicMock(return_value=False)
        client_mock.post.return_value = show_resp
        client_mock.get.return_value = models_resp

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama") as detect, \
             patch("httpx.Client", return_value=client_mock):
            _query_local_context_length("m1", "http://localhost:11434/v1")
            _query_local_context_length("m2", "http://localhost:11434/v1")

        assert detect.call_count == 2

    def test_a_second_credential_still_probes_while_keyless_stays_shared(self, monkeypatch):
        """The memo is per (model, URL) *and* credential: one credential's answer must never be
        served to another, while keyless probes keep sharing one entry as before."""
        import agent.model_metadata as mm

        probed = []

        def fake_uncached(model, base_url, api_key=""):
            probed.append(api_key)
            return 262_144

        monkeypatch.setattr(mm, "_query_local_context_length_uncached", fake_uncached)
        url = "http://localhost:11434/v1"
        assert mm._query_local_context_length("m", url) == 262_144
        assert mm._query_local_context_length("m", url) == 262_144
        assert mm._query_local_context_length("m", url, api_key="first-credential") == 262_144
        assert mm._query_local_context_length("m", url, api_key="second-credential") == 262_144

        assert probed == ["", "first-credential", "second-credential"]

    def test_the_ollama_api_show_probe_is_scoped_by_credential_too(self, monkeypatch):
        """The sibling ``/api/show`` memo has the same hole: one credential's GGUF answer must not
        be reused for another on the same endpoint."""
        import agent.model_metadata as mm

        probed = []
        monkeypatch.setattr(mm, "_query_ollama_api_show_uncached",
                            lambda model, base_url, api_key="": probed.append(api_key) or 262_144)
        url = "http://localhost:11434/v1"
        assert mm._query_ollama_api_show("m", url, api_key="first-credential") == 262_144
        assert mm._query_ollama_api_show("m", url, api_key="second-credential") == 262_144

        assert probed == ["first-credential", "second-credential"]

    def test_none_result_not_cached(self):
        """A failed probe (None) must NOT be memoized — a retry within the TTL
        window must re-probe so a server that comes up mid-startup is caught."""
        from agent.model_metadata import _query_local_context_length

        # First probe: server unreachable -> detect returns None, all queries miss -> None.
        fail_resp = self._make_resp(404, {})
        client_mock = MagicMock()
        client_mock.__enter__ = lambda s: client_mock
        client_mock.__exit__ = MagicMock(return_value=False)
        client_mock.post.return_value = fail_resp
        client_mock.get.return_value = fail_resp

        with patch("agent.model_metadata.detect_local_server_type", return_value=None) as detect, \
             patch("httpx.Client", return_value=client_mock):
            first = _query_local_context_length("m", "http://localhost:11434/v1")
            # Retry within TTL must re-probe (None was not cached).
            second = _query_local_context_length("m", "http://localhost:11434/v1")

        assert first is None
        assert second is None
        assert detect.call_count == 2, "None result was wrongly cached; retry did not re-probe"


class TestQueryLocalContextLengthMaxTokensNotContext:
    """Regression: `max_tokens` (an output-completion cap) must NOT be treated
    as a context length.

    OpenAI-compatible gateways (e.g. TokenHub serving DeepSeek V4 Flash)
    advertise a real context window via `context_size` / `max_input_tokens`
    while also carrying a smaller `max_tokens` output cap. The probe used to
    fall through to `max_tokens`, mis-detecting a 1M-window model as 393K.
    """

    def _make_resp(self, status_code, body):
        resp = MagicMock()
        resp.status_code = status_code
        resp.json.return_value = body
        return resp



    def test_models_list_max_tokens_only_falls_back(self):
        """A model that ONLY exposes `max_tokens` (no real context key) still
        resolves — max_tokens is preserved as an explicit last-resort fallback
        because some servers report nothing else. It must only ever win when
        no genuine context-window key is present."""
        from agent.model_metadata import _query_local_context_length

        list_resp = self._make_resp(200, {
            "data": [
                {
                    "id": "mystery-model",
                    "max_tokens": 393216,
                }
            ]
        })

        def side_effect(url, **kwargs):
            # Unrecognised server (None): the detail probe is skipped, so /v1/models
            # is the first and only GET (#25848).
            return list_resp  # /v1/models

        client_mock = MagicMock()
        client_mock.__enter__ = lambda s: client_mock
        client_mock.__exit__ = MagicMock(return_value=False)
        client_mock.post.return_value = self._make_resp(404, {})
        client_mock.get.side_effect = side_effect

        with patch("agent.model_metadata.detect_local_server_type", return_value=None), \
             patch("httpx.Client", return_value=client_mock):
            result = _query_local_context_length("mystery-model", "http://127.0.0.1:8080/v1")

        assert result == 393216, (
            "max_tokens-only servers must still resolve via the last-resort fallback"
        )


class TestReconcileSelfHealsPoisonedCache:
    """Cache self-heal: once the probe stops misreading max_tokens, a cache
    entry poisoned by the old probe (issue #93412: 1M endpoint cached as
    393216) must be rewritten UPWARD by _reconcile_local_cached_context_length
    on the next live probe."""

    def _make_resp(self, status_code, body):
        resp = MagicMock()
        resp.status_code = status_code
        resp.json.return_value = body
        return resp

    def test_poisoned_cache_heals_end_to_end_from_probe_payload(self):
        """Full path: live endpoint serves the issue's payload
        (context_size 1048576 + max_tokens 393216); reconcile must overwrite
        the poisoned 393216 cache entry with 1048576."""
        from agent.model_metadata import _reconcile_local_cached_context_length

        list_resp = self._make_resp(200, {
            "data": [
                {
                    "id": "deepseek-v4-flash",
                    "context_size": 1048576,
                    "max_tokens": 393216,
                }
            ]
        })

        def side_effect(url, **kwargs):
            # Unrecognised server (None): the detail probe is skipped, so /v1/models
            # is the first and only GET (#25848).
            return list_resp  # /v1/models

        client_mock = MagicMock()
        client_mock.__enter__ = lambda s: client_mock
        client_mock.__exit__ = MagicMock(return_value=False)
        client_mock.post.return_value = self._make_resp(404, {})
        client_mock.get.side_effect = side_effect

        with patch("agent.model_metadata.detect_local_server_type", return_value=None), \
             patch("httpx.Client", return_value=client_mock), \
             patch("agent.model_metadata._invalidate_cached_context_length") as mock_invalidate, \
             patch("agent.model_metadata.save_context_length") as mock_save:
            result = _reconcile_local_cached_context_length(
                "deepseek-v4-flash", "http://127.0.0.1:8080/v1", 393216
            )

        assert result == 1048576
        mock_invalidate.assert_called_once()
        mock_save.assert_called_once_with(
            "deepseek-v4-flash", "http://127.0.0.1:8080/v1", 1048576, api_key=""
        )


class TestDetectLocalServerTypeSkipsHostedProviders:
    """Hosted provider hosts must never receive the Ollama/LM Studio/llama.cpp/vLLM discovery waterfall
    (#61421: /api/tags, /v1/props, /version 404s on api.openai.com polluted egress logs)."""

    @pytest.mark.parametrize(
        "base_url, expect_requests",
        [
            ("https://api.openai.com/v1", 0),
            ("https://api.openai.com./v1", 0),  # trailing-dot FQDN must not bypass the guard
            ("https://api.anthropic.com", 0),
            ("http://127.0.0.1:11434/v1", 5),  # control: local endpoints still get the full waterfall
            ("http://my-box:8080/v1", 5),  # unqualified LAN hostname is local by definition
        ],
    )
    def test_public_hosts_get_no_probe_local_hosts_do(self, base_url, expect_requests):
        import agent.model_metadata as mm

        calls = []

        class _Resp:
            status_code = 404
            text = ""

            def json(self):
                return {}

        class _Client:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def get(self, url):
                calls.append(url)
                return _Resp()

        mm._endpoint_probe_path_cache.clear()
        with patch("httpx.Client", _Client), patch.object(mm, "_endpoint_blackholed", return_value=False), \
                patch.object(mm, "_local_probe_disk_get", return_value=None), patch.object(mm, "_local_probe_disk_put"):
            assert mm.detect_local_server_type(base_url) is None
        # Probe-count is an implementation detail; the contract is none vs some.
        assert bool(calls) == bool(expect_requests)


# ---------------------------------------------------------------------------
# End-to-end: two credentials, one loopback gateway (#181569)
# ---------------------------------------------------------------------------

CONTEXT_GATEWAY_MODEL = "synthetic-local-30b"
_CONTEXT_GATEWAY_WINDOWS = {"ctx-large": 262_144, "ctx-small": 65_536, "ctx-a": 131_072, "ctx-b": 65_536, "ctx-c": 32_768}
# Routes a test has broken: every request they authenticate is refused, so their probe cannot answer.
_CONTEXT_GATEWAY_FAILING: set[str] = set()


@pytest.fixture()
def context_gateway(request, monkeypatch):
    """Loopback provider whose `/v1/models` list omits the window and whose model-detail endpoint
    answers it per route — the bearer credential, or the `X-Route` header a profile configures —
    the shape that leaked one credential's window to another."""
    requests: list[tuple[str, str]] = []
    bind, host = getattr(request, "param", ("127.0.0.1", "127.0.0.1"))
    monkeypatch.setenv("NO_PROXY", "localhost,127.0.0.1,::1")

    class IPv6Only(http.server.ThreadingHTTPServer):
        address_family = socket.AF_INET6

        def server_bind(self):
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            super().server_bind()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _json(self, status, body):
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.headers["Host"] != f"{host}:{self.server.server_port}":
                return self._json(400, {"error": "wrong authority"})
            credential = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
            route = self.headers.get("X-Route", "") or credential
            window = _CONTEXT_GATEWAY_WINDOWS.get(route)
            requests.append((self.path, route))
            if route in _CONTEXT_GATEWAY_FAILING:
                return self._json(503, {"error": "overloaded"})
            if window is None:
                return self._json(401, {"error": "unauthorized"})
            if self.path == "/version":  # detects as vLLM, which is what unlocks the detail probe
                return self._json(200, {"version": "synthetic-vllm-compatible"})
            if self.path == "/v1/models":
                return self._json(200, {"object": "list", "data": [{"id": CONTEXT_GATEWAY_MODEL, "object": "model"}]})
            if self.path == f"/v1/models/{CONTEXT_GATEWAY_MODEL}":
                return self._json(200, {"id": CONTEXT_GATEWAY_MODEL, "object": "model", "max_model_len": window})
            return self._json(404, {"error": "not found"})

    if bind == "::1":
        try:
            server = IPv6Only((bind, 0), Handler)
        except OSError as exc:
            pytest.skip(f"IPv6 loopback unavailable: {exc}")
    else:
        server = http.server.ThreadingHTTPServer((bind, 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _CONTEXT_GATEWAY_FAILING.clear()
    try:
        yield f"http://{host}:{server.server_port}/v1", requests
    finally:
        _CONTEXT_GATEWAY_FAILING.clear()
        server.shutdown()
        server.server_close()


class TestContextWindowIsPerCredential:
    @pytest.mark.parametrize("context_gateway", [
        ("127.0.0.1", "127.0.0.1"), ("127.0.0.1", "localhost"),
        ("::1", "[::1]"), ("::1", "localhost"),
    ], indirect=True, ids=["v4", "v4-localhost", "v6", "v6-localhost"])
    @pytest.mark.parametrize("first_credential,second_credential",
                             [("ctx-large", "ctx-small"), ("ctx-small", "ctx-large")])
    def test_second_credential_probes_and_resolves_its_own_window(
            self, context_gateway, first_credential, second_credential):
        """Both call orders: the second credential must get the window its own key is served,
        which means the probe reaches the server instead of answering from the first one's memo."""
        from agent.model_metadata import get_model_context_length

        base_url, requests = context_gateway
        first = get_model_context_length(CONTEXT_GATEWAY_MODEL, base_url=base_url, api_key=first_credential,
                                         provider="custom", custom_providers=[])
        assert first == _CONTEXT_GATEWAY_WINDOWS[first_credential]
        assert ("/v1/models", first_credential) in requests
        assert ("/version", first_credential) in requests

        requests.clear()
        second = get_model_context_length(CONTEXT_GATEWAY_MODEL, base_url=base_url, api_key=second_credential,
                                          provider="custom", custom_providers=[])

        assert second == _CONTEXT_GATEWAY_WINDOWS[second_credential]
        assert (f"/v1/models/{CONTEXT_GATEWAY_MODEL}", second_credential) in requests


def _save_profile(base_url: str, route: str, api_key: str = "", headers: dict | None = None) -> None:
    """Point the active profile at the gateway, routed by its configured credential or headers."""
    from hermes_cli.config import save_config

    model_cfg: dict[str, object] = {"provider": "custom", "base_url": base_url, "api_key": api_key, "default": CONTEXT_GATEWAY_MODEL}
    if headers:
        model_cfg["default_headers"] = headers
    save_config({"model": model_cfg})


def _resolve_keyless(base_url: str) -> int:
    """Resolve as a caller that drops the key: the profile's own credential/headers must decide."""
    from agent.model_metadata import get_model_context_length

    return get_model_context_length(CONTEXT_GATEWAY_MODEL, base_url=base_url, api_key="", provider="custom", custom_providers=[])


class TestConfiguredProfileScopesTheProbeMemo:
    """A caller with no explicit key is authenticated by its profile, so the probe memo must follow
    that profile's configured credential and headers — not the bare URL (#181569)."""

    @pytest.mark.parametrize("first_route,second_route", [("ctx-large", "ctx-small"), ("ctx-small", "ctx-large")])
    def test_configured_api_key_switch_probes_the_second_profile(self, context_gateway, first_route, second_route):
        base_url, requests = context_gateway
        _save_profile(base_url, first_route, api_key=first_route)
        assert _resolve_keyless(base_url) == _CONTEXT_GATEWAY_WINDOWS[first_route]

        _save_profile(base_url, second_route, api_key=second_route)
        requests.clear()
        assert _resolve_keyless(base_url) == _CONTEXT_GATEWAY_WINDOWS[second_route]
        assert (f"/v1/models/{CONTEXT_GATEWAY_MODEL}", second_route) in requests

    @pytest.mark.parametrize("first_route,second_route", [("ctx-large", "ctx-small"), ("ctx-small", "ctx-large")])
    def test_configured_headers_switch_probes_the_second_profile(self, context_gateway, first_route, second_route):
        base_url, requests = context_gateway
        _save_profile(base_url, first_route, headers={"X-Route": first_route})
        assert _resolve_keyless(base_url) == _CONTEXT_GATEWAY_WINDOWS[first_route]

        _save_profile(base_url, second_route, headers={"X-Route": second_route})
        requests.clear()
        assert _resolve_keyless(base_url) == _CONTEXT_GATEWAY_WINDOWS[second_route]
        assert (f"/v1/models/{CONTEXT_GATEWAY_MODEL}", second_route) in requests


class TestDiskCacheRowIsPerCredential:
    """Step 1 reconciles the persisted row against the live probe, so scoping only the in-process
    memo still let one credential's resolution overwrite the other's saved window (and evict the
    other's fresh probe on the way), re-probing a value already known (#181569)."""

    @pytest.mark.parametrize("context_gateway", [
        ("127.0.0.1", "127.0.0.1"), ("::1", "localhost"),
    ], indirect=True, ids=["v4", "v6-localhost"])
    @pytest.mark.parametrize("small_route", ["ctx-b", "ctx-c"])  # a saved row, and a sub-minimum one
    def test_alternating_credentials_probe_once_each_and_keep_their_own_rows(self, context_gateway, small_route):
        import agent.model_metadata as mm

        base_url, requests = context_gateway
        detail_path = f"/v1/models/{CONTEXT_GATEWAY_MODEL}"

        def resolve(route: str) -> int:
            return mm.get_model_context_length(CONTEXT_GATEWAY_MODEL, base_url=base_url, api_key=route,
                                               provider="custom", custom_providers=[])

        assert resolve("ctx-a") == 131_072
        assert resolve(small_route) == _CONTEXT_GATEWAY_WINDOWS[small_route]
        assert [path for path, _route in requests].count(detail_path) == 2

        # Alternating again must answer both from their own rows + probes: no re-ask, no clobber.
        assert resolve("ctx-a") == 131_072
        assert resolve(small_route) == _CONTEXT_GATEWAY_WINDOWS[small_route]
        assert [path for path, _route in requests].count(detail_path) == 2

        assert mm.get_cached_context_length(CONTEXT_GATEWAY_MODEL, base_url, api_key="ctx-a") == 131_072
        if "localhost" in base_url:
            for literal in ("127.0.0.1", "[::1]"):
                assert mm.get_cached_context_length(CONTEXT_GATEWAY_MODEL, base_url.replace("localhost", literal), api_key="ctx-a") is None
        saved_other = mm.get_cached_context_length(CONTEXT_GATEWAY_MODEL, base_url, api_key=small_route)
        assert saved_other == (_CONTEXT_GATEWAY_WINDOWS[small_route] if small_route == "ctx-b" else None)

        # A's own row is its fallback when its server stops answering the probe (TTL expired).
        mm._LOCAL_CTX_PROBE_CACHE.clear()
        _CONTEXT_GATEWAY_FAILING.add("ctx-a")
        assert resolve("ctx-a") == 131_072
