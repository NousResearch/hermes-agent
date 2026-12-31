"""Tests for Ollama num_ctx context length detection and injection.

Covers:
  agent/model_metadata.py — query_ollama_num_ctx()
  run_agent.py — _ollama_num_ctx detection + extra_body injection
"""

from unittest.mock import patch, MagicMock

import pytest


from agent.model_metadata import query_ollama_num_ctx, query_ollama_supports_vision


# ═══════════════════════════════════════════════════════════════════════
# Level 1: query_ollama_num_ctx — Ollama API interaction
# ═══════════════════════════════════════════════════════════════════════


def _mock_httpx_client(show_response_data, status_code=200):
    """Create a mock httpx.Client context manager that returns given /api/show data."""
    mock_resp = MagicMock(status_code=status_code)
    mock_resp.json.return_value = show_response_data
    mock_client = MagicMock()
    mock_client.post.return_value = mock_resp
    mock_ctx = MagicMock()
    mock_ctx.__enter__ = MagicMock(return_value=mock_client)
    mock_ctx.__exit__ = MagicMock(return_value=False)
    return mock_ctx, mock_client


class TestQueryOllamaNumCtx:
    """Test the Ollama /api/show context length query."""

    def test_returns_context_from_model_info(self):
        """Should extract context_length from GGUF model_info metadata."""
        show_data = {
            "model_info": {"llama.context_length": 131072},
            "parameters": "",
        }
        mock_ctx, _ = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            # httpx is imported inside the function — patch the module import
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_num_ctx("llama3.1:8b", "http://localhost:11434/v1")

        assert result == 131072

    def test_prefers_explicit_num_ctx_from_modelfile(self):
        """If the Modelfile sets num_ctx explicitly, that should take priority."""
        show_data = {
            "model_info": {"llama.context_length": 131072},
            "parameters": "num_ctx 32768\ntemperature 0.7",
        }
        mock_ctx, _ = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_num_ctx("custom-model", "http://localhost:11434")

        assert result == 32768

    def test_parses_scientific_notation_num_ctx(self):
        """Ollama formats num_ctx >= 1e6 in scientific notation (e.g. 1.048576e+06)."""
        show_data = {
            "model_info": {"qwen4exp.context_length": 2097152},
            "parameters": "num_ctx 1.048576e+06\ntemperature 1",
        }
        mock_ctx, _ = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_num_ctx("qwen4:1m", "http://localhost:11434/v1")

        assert result == 1048576

    def test_prefers_serving_context_length_over_gguf_max(self):
        """When no Modelfile num_ctx is set, Ollama 0.40+ serving_context_length reflects OLLAMA_CONTEXT_LENGTH."""
        show_data = {
            "model_info": {"qwen4exp.context_length": 1048576},
            "parameters": "temperature 1",
            "serving_context_length": 412000,
        }
        mock_ctx, _ = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_num_ctx("qwen4:latest", "http://localhost:11434/v1")

        assert result == 412000

    def test_modelfile_num_ctx_beats_serving_context_length(self):
        """Explicit Modelfile parameters.num_ctx still takes precedence over serving_context_length."""
        show_data = {
            "model_info": {"qwen4exp.context_length": 1048576},
            "parameters": "num_ctx 262144\ntemperature 1",
            "serving_context_length": 412000,
        }
        mock_ctx, _ = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_num_ctx("qwen4:256k", "http://localhost:11434/v1")

        assert result == 262144

    def test_hosted_gguf_first_ignores_serving_context_length_and_invalid_num_ctx(self):
        """Hosted Ollama (gguf_first=True) keeps GGUF max, and non-finite/fractional num_ctx is ignored."""
        from agent.model_metadata import _ollama_show_context

        assert _ollama_show_context(
            {
                "model_info": {"qwen4exp.context_length": 1048576},
                "parameters": "num_ctx inf\nnum_ctx 123.5\n",
                "serving_context_length": 412000,
            },
            gguf_first=True,
        ) == 1048576
        assert _ollama_show_context(
            {
                "model_info": {"qwen4exp.context_length": 1048576},
                "parameters": "num_ctx nan\nnum_ctx -4096\nnum_ctx 123.5\n",
                "serving_context_length": 412000,
            },
            gguf_first=False,
        ) == 412000




    def test_strips_provider_prefix(self):
        """Should strip 'local:' prefix from model name before querying."""
        show_data = {
            "model_info": {"qwen2.context_length": 32768},
            "parameters": "",
        }
        mock_ctx, mock_client = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_num_ctx("local:qwen2.5:7b", "http://localhost:11434/v1")

        # Verify the post was called with stripped name (no "local:" prefix)
        call_args = mock_client.post.call_args
        assert call_args.kwargs["json"]["name"] == "qwen2.5:7b"
        assert result == 32768




class TestQueryOllamaSupportsVision:
    """Test Ollama /api/show vision capability detection."""

    def test_returns_true_when_capabilities_include_vision(self):
        show_data = {"capabilities": ["completion", "vision"]}
        mock_ctx, _ = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_supports_vision("gemma4:e2b", "http://localhost:11434/v1")

        assert result is True


    def test_falls_back_to_model_info_vision_block_count(self):
        show_data = {"model_info": {"gemma3.vision.block_count": 27}}
        mock_ctx, _ = _mock_httpx_client(show_data)

        with patch("agent.model_metadata.detect_local_server_type", return_value="ollama"):
            import httpx
            with patch.object(httpx, "Client", return_value=mock_ctx):
                result = query_ollama_supports_vision("llava", "http://localhost:11434")

        assert result is True

    def test_returns_none_for_non_ollama_server(self):
        with patch("agent.model_metadata.detect_local_server_type", return_value="vllm"):
            result = query_ollama_supports_vision("llava", "http://localhost:8000/v1")
        assert result is None


# ═══════════════════════════════════════════════════════════════════════
# Level 3: init-order — compressor window must clamp to effective num_ctx
# (#57275 residual claim 3 / #60103 init-order half)
# ═══════════════════════════════════════════════════════════════════════


def _build_agent(cfg, probed_ctx, base_url="http://localhost:11434/v1"):
    import agent.compaction.context_compressor as cc_mod
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("hermes_cli.config.load_config", return_value=cfg),
        patch("hermes_cli.config.load_config_readonly", return_value=cfg),
        patch(
            "agent.model_metadata.get_model_context_length",
            return_value=probed_ctx,
        ),
        patch.object(
            cc_mod, "get_model_context_length", return_value=probed_ctx,
        ),
    ):
        from run_agent import AIAgent
        return AIAgent(
            model="gemma3:27b",
            api_key="ollama",
            base_url=base_url,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
        )


class TestCompressorClampsToNumCtx:
    """A config setting ONLY model.ollama_num_ctx (no model.context_length)
    must not leave the compressor targeting the probed model window while
    requests run at the smaller served num_ctx."""

    def test_num_ctx_only_config_clamps_compressor_window(self):
        agent = _build_agent(
            {"agent": {}, "model": {"ollama_num_ctx": 65536}}, probed_ctx=262144
        )
        assert agent._ollama_num_ctx == 65536
        # The compressor must target the served window, not the probed 256K —
        # otherwise its trigger sits far above what the server accepts and
        # compaction never fires (#57275 claim 3).
        assert agent.context_compressor.context_length == 65536
        assert agent.context_compressor.threshold_tokens < 65536

    def test_larger_num_ctx_does_not_inflate_compressor_window(self):
        agent = _build_agent(
            {"agent": {}, "model": {"ollama_num_ctx": 131072}}, probed_ctx=65536
        )
        # num_ctx above the resolved window must not RAISE the compressor
        # window: the clamp is one-directional.
        assert agent.context_compressor.context_length == 65536


class TestServedNumCtxSatisfiesTheFloor:
    """#100437: the 64K floor judges the window a local Ollama server actually serves. A Modelfile
    or model.ollama_num_ctx at 64K+ is usable even when the GGUF metadata advertises 40K, so
    construction must succeed; the compressor still targets the smaller probed window."""

    def test_explicit_num_ctx_above_the_floor_admits_a_small_metadata_window(self):
        agent = _build_agent({"agent": {}, "model": {"ollama_num_ctx": 65536}}, probed_ctx=40960)
        assert agent._ollama_num_ctx == 65536
        assert agent.context_compressor.context_length == 40960  # one-directional clamp unchanged

    def test_served_window_counts_only_for_a_local_endpoint(self):
        """Only a local server honours num_ctx; a stale override must not admit a hosted 40K model."""
        with pytest.raises(ValueError, match="below the minimum"):
            _build_agent({"agent": {}, "model": {"ollama_num_ctx": 65536}}, probed_ctx=40960,
                         base_url="https://openrouter.ai/api/v1")


class TestFloorRefusalNamesTheLocalServerHonestly:
    """#87075: a local OpenAI-compatible server without /api/show (llama.cpp, vLLM) that serves a
    sub-64K window must get server-agnostic guidance — raise the server's context or set
    model.ollama_num_ctx — while a hosted route keeps the model.context_length advice."""

    def test_local_refusal_names_server_flag_and_num_ctx_key(self):
        with pytest.raises(ValueError) as exc:
            _build_agent({"agent": {}, "model": {}}, probed_ctx=32768, base_url="http://127.0.0.1:8422/v1")
        msg = str(exc.value)
        assert "model.ollama_num_ctx" in msg

    def test_hosted_refusal_keeps_context_length_advice(self):
        with pytest.raises(ValueError, match="model.context_length") as exc:
            _build_agent({"agent": {}, "model": {}}, probed_ctx=32768, base_url="https://openrouter.ai/api/v1")
        assert "ollama_num_ctx" not in str(exc.value)
