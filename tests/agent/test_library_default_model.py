"""The model selected by a direct AIAgent call must reach the first request (#177804)."""

from run_agent import AIAgent
from tests.fakes.fake_llm_provider import MODEL_ID, FakeLLMServer, Text, write_hermes_home


def _agent(url, provider="custom", **kwargs):
    return AIAgent(provider=provider, base_url=url, api_key="sk-fake-e2e", quiet_mode=True,
                   skip_context_files=True, skip_memory=True, skip_background_review=True,
                   enabled_toolsets=["memory"], **kwargs)


def test_library_resolves_the_configured_model_before_the_first_request(tmp_path, monkeypatch):
    with FakeLLMServer([Text("ok")]) as server:
        home = write_hermes_home(tmp_path / ".hermes", server.base_url)
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _agent(server.base_url)
        agent.run_conversation("Hello")
        assert [request["model"] for request in server.main_requests()] == [MODEL_ID]
        assert agent.model == MODEL_ID


def test_library_respects_the_explicit_model_and_route(tmp_path, monkeypatch):
    with FakeLLMServer([]) as server:
        home = write_hermes_home(tmp_path / ".hermes", server.base_url)
        monkeypatch.setenv("HERMES_HOME", str(home))
        assert _agent(server.base_url, model="user-picked").model == "user-picked"
        assert _agent(server.base_url + "/other").model == ""
        assert _agent(server.base_url, provider="openrouter").model == ""
