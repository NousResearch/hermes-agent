"""switch_model must re-derive Ollama num_ctx for the destination runtime.

num_ctx describes the served window of the LOCAL server a runtime talks to. A value derived
from the old local runtime must not ride onto a hosted destination — it would arm the pre-turn
context gate against a hosted model that has no served window and kill the turn before any API
call. Companion invariant: a failed switch restores the pre-swap value via the snapshot.
"""

from unittest.mock import MagicMock, patch

import pytest

from run_agent import AIAgent


def _make_local_ollama_agent(num_ctx):
    """Agent on a local Ollama endpoint with a served num_ctx window."""
    agent = AIAgent.__new__(AIAgent)
    agent.model = "qwen3.5:9b"
    agent.provider = "ollama"
    agent.base_url = "http://127.0.0.1:11434/v1"
    agent.api_key = "ollama"
    agent.api_mode = "chat_completions"
    agent.client = MagicMock(name="OriginalOllamaClient")
    agent._client_kwargs = {"api_key": "ollama", "base_url": "http://127.0.0.1:11434/v1"}
    agent.quiet_mode = True
    agent._config_context_length = None
    agent._ollama_num_ctx = num_ctx
    agent._primary_runtime = {}
    return agent


@patch("agent.model_metadata.get_model_context_length", return_value=131_072)
def test_switch_to_hosted_runtime_clears_stale_ollama_num_ctx(mock_ctx_len):
    """A num_ctx derived from the old local runtime must not survive a switch to a hosted
    endpoint: on the hosted runtime there is no served window to honour it with."""
    agent = _make_local_ollama_agent(num_ctx=4096)

    agent.switch_model(
        "new-model", "openrouter", api_key="sk-new", base_url="https://openrouter.ai/api/v1"
    )

    assert agent._ollama_num_ctx is None


@patch("agent.model_metadata.get_model_context_length", return_value=131_072)
def test_switch_between_local_runtimes_keeps_num_ctx(mock_ctx_len):
    """Local → local switch: the destination honours num_ctx the same way, keep it."""
    agent = _make_local_ollama_agent(num_ctx=4096)

    agent.switch_model(
        "qwen3.5:32b", "ollama", api_key="ollama", base_url="http://127.0.0.1:11434/v1"
    )

    assert agent._ollama_num_ctx == 4096


def test_failed_switch_restores_num_ctx():
    """A switch that fails mid-swap rolls the pre-swap num_ctx back (snapshot symmetry)."""
    agent = _make_local_ollama_agent(num_ctx=4096)

    def boom(*_a, **_kw):
        raise RuntimeError("simulated client build failure")

    agent._create_openai_client = boom

    with patch("hermes_cli.timeouts.get_provider_request_timeout", return_value=None):
        with pytest.raises(RuntimeError, match="simulated client build failure"):
            agent.switch_model(
                "new-model", "openrouter", api_key="sk-new", base_url="https://openrouter.ai/api/v1"
            )

    assert agent._ollama_num_ctx == 4096
    assert agent.provider == "ollama"
    assert agent.base_url == "http://127.0.0.1:11434/v1"
