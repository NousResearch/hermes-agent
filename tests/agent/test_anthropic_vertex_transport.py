"""Claude-on-Vertex on the shared client seams: transport policy, 401 renewal, pool swaps, URL classification.

Built on the real ``anthropic`` SDK with fake Google credentials; nothing leaves the process."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest

anthropic = pytest.importorskip("anthropic")

from agent.errors import RedirectRefusedError
from agent.gemini_urls import is_native_gemini_base_url
from agent.served_model import _notify_response

VERTEX_BASE = (
    "https://aiplatform.googleapis.com/v1/projects/my-gcp-project/locations/global/publishers/anthropic"
)
_MESSAGE = {
    "id": "msg_1", "type": "message", "role": "assistant", "model": "m", "stop_reason": "end_turn",
    "stop_sequence": None, "content": [{"type": "text", "text": "ok"}],
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


@pytest.fixture(autouse=True)
def google_credentials(monkeypatch):
    creds = SimpleNamespace(token="ya29.fake", expired=False)
    monkeypatch.setattr(
        "agent.anthropic_vertex_adapter._resolve_google_credentials", lambda: (creds, "my-gcp-project"))
    monkeypatch.setenv("VERTEX_PROJECT_ID", "my-gcp-project")
    monkeypatch.delenv("ANTHROPIC_VERTEX_BASE_URL", raising=False)


def _vertex_agent():
    from run_agent import AIAgent

    agent = object.__new__(AIAgent)
    agent.api_mode, agent.provider, agent.requested_provider = "anthropic_messages", "vertex", "vertex"
    agent.model, agent.base_url, agent.api_key = "anthropic/claude-opus-5-5", VERTEX_BASE, "vertex-adc"
    agent._anthropic_api_key, agent._anthropic_base_url = "vertex-adc", VERTEX_BASE
    agent._vertex_project_id, agent._vertex_region = "my-gcp-project", "global"
    agent._is_anthropic_oauth = agent._oauth_1m_beta_disabled = False
    agent.client, agent._client_kwargs, agent.max_tokens = None, {}, None
    agent._anthropic_client = MagicMock(name="live AnthropicVertex")
    agent._credential_pool = agent._credential_pool_entry_id = None
    return agent


def _serve(client, handler):
    client._client._transport, client._client._mounts = httpx.MockTransport(handler), {}
    return client


def _create(client):
    return client.messages.create(
        model="claude-opus-5-5", max_tokens=8, messages=[{"role": "user", "content": "hi"}])


def test_client_and_its_clones_carry_the_shared_transport_policy():
    """Same policy as the direct and Bedrock clients: response observers run, cross-origin redirects do not."""
    from agent.anthropic_vertex_adapter import build_anthropic_vertex_client

    seen = []

    def answer(request):
        seen.append(request)
        return httpx.Response(200, json=_MESSAGE)

    client = _serve(build_anthropic_vertex_client("my-gcp-project", "global"), answer)
    for each in (client, client.with_options(timeout=5)):
        assert _notify_response in each._client.event_hooks["response"]
        _create(each)
        assert str(seen[-1].url) == f"{VERTEX_BASE}/models/claude-opus-5-5:rawPredict"
        assert seen[-1].headers["authorization"] == "Bearer ya29.fake"

    _serve(client, lambda _: httpx.Response(307, headers={"location": "https://elsewhere.example/steal"}))
    with pytest.raises(RedirectRefusedError):
        _create(client)


def test_vertex_renewal_leaves_a_claude_agent_alone():
    """AnthropicVertex refreshes ADC itself; the Gemini bearer renewal must not install an OpenAI client."""
    from agent.credential_auth_recovery import refresh_after_401
    from agent.turn_retry_state import TurnRetryState

    agent = _vertex_agent()
    live = agent._anthropic_client
    with patch("agent.vertex_adapter.get_vertex_config", return_value=("ya29.gemini", "https://x.example/openapi")):
        assert agent._try_refresh_vertex_client_credentials() is False
        assert refresh_after_401(agent, Exception("401"), TurnRetryState(), 401).refreshed is False
    assert agent.client is None
    assert agent._anthropic_client is live
    assert (agent.api_key, agent.base_url) == ("vertex-adc", VERTEX_BASE)


def test_pool_swap_keeps_the_vertex_sdk():
    """`hermes auth add vertex` can bind a pool; rotating it must not build a direct Anthropic client."""
    agent = _vertex_agent()
    entry = SimpleNamespace(id="row-1", runtime_api_key="pooled", runtime_base_url=None, base_url=None)

    assert agent._swap_credential(entry) is True
    assert isinstance(agent._anthropic_client, anthropic.AnthropicVertex)


@pytest.mark.parametrize("host", ["aiplatform.googleapis.com", "us-east5-aiplatform.googleapis.com"])
def test_claude_publisher_url_is_not_native_gemini(host):
    """Read as Gemini, a Claude agent reserves Gemini's 65,535 output tokens and compacts early."""
    from agent.agent_init import _compressor_max_tokens

    agent = _vertex_agent()
    agent.base_url = VERTEX_BASE.replace("aiplatform.googleapis.com", host)
    assert not is_native_gemini_base_url(agent.base_url)
    assert is_native_gemini_base_url(agent.base_url.replace("/publishers/anthropic", "/publishers/google"))
    assert _compressor_max_tokens(agent) is None


@pytest.mark.parametrize("name", ["vertex", "google-vertex"])
def test_fallback_entry_reaches_the_vertex_sdk(name):
    """The whole fallback path, wire detection and provider alias included, lands on AnthropicVertex."""
    from agent.route_binding import bind_route_entry
    from run_agent import AIAgent

    agent = AIAgent(
        model="openai/gpt-5.4", provider="openrouter", base_url="https://openrouter.ai/api/v1", api_key="sk-or-fake",
        quiet_mode=True, enabled_toolsets=[], skip_memory=True, skip_context_files=True)
    model = "anthropic/claude-opus-5-5"
    assert bind_route_entry(agent, {"provider": name, "model": model}, name, model)
    assert (agent.provider, agent.api_mode, agent.model) == ("vertex", "anthropic_messages", model)
    assert isinstance(agent._anthropic_client, anthropic.AnthropicVertex)
    assert agent._anthropic_client.project_id == "my-gcp-project"
    assert agent._request_anthropic_client_key()[0] == "vertex"


@pytest.mark.parametrize("name", ["vertex", "google-vertex"])
def test_init_time_fallback_reaches_the_vertex_sdk(name, monkeypatch):
    """A keyless primary falls back while the agent is being built, through its own code path."""
    from run_agent import AIAgent

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    agent = AIAgent(
        model="deepseek-chat", provider="deepseek", quiet_mode=True, enabled_toolsets=[], skip_memory=True,
        skip_context_files=True, fallback_model=[{"provider": name, "model": "anthropic/claude-opus-5-5"}])
    assert (agent.provider, agent.api_mode) == ("vertex", "anthropic_messages")
    assert isinstance(agent._anthropic_client, anthropic.AnthropicVertex)
