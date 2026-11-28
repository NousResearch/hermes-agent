"""A pinned cron job must WALK its declared chain on a provider error, not just be handed one.

``cron.scheduler._resolve_cron_agent_setup`` hands ``_job_fallback_chain`` to
``AIAgent(fallback_model=...)`` (tests/cron/test_cron_pinned_job_fallback.py proves that half).
This file proves the other half: one real ``run_conversation`` turn on the agent the scheduler
actually builds switches to the chain entry and COMPLETES there, with the same loud
``Fallback activated: <from> → <to> (<provider>)`` line a chat logs.

The provider error is injected through ``_interruptible_api_call`` (the seam
tests/agent/test_fallback_429_after_timeout.py uses), so no real 429/404 is involved and nothing
is billed. A no-chain job is covered too: the walk used to return False with no line anywhere,
which is what made "cron never fails over" undiagnosable.
"""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from cron import scheduler
from cron.scheduler import _fallback_chain_summary
# Imported at module scope, like tests/agent/test_fallback_429_after_timeout.py: importing
# run_agent pulls agent.process_bootstrap -> hermes_bootstrap, which reads the install manifest
# beside this checkout. Collection runs before the per-test home I/O guard, so the import is
# legal here and illegal inside the test body on a checkout that lives in ~/.hermes.
from run_agent import AIAgent

_CONFIG = (
    "model:\n"
    "  default: gpt-5.6-sol\n"
    "  provider: openai-codex\n"
    "fallback_providers:\n"
    "  - provider: deepseek\n"
    "    model: deepseek-chat\n"
)
_CONFIG_WITH_CRON = _CONFIG + (
    "cron:\n"
    "  fallback_providers:\n"
    "    - provider: openrouter\n"
    "      model: z-ai/glm-5.2\n"
)
_CRON_CHAIN = [{"provider": "openrouter", "model": "z-ai/glm-5.2"}]

_PRIMARY = ("ollama-cloud", "gemma4:31b")


class _RateLimited(Exception):
    """The 429-equivalent the classifier already handles (name + status_code are what it reads)."""
    status_code = 429

    def __init__(self):
        super().__init__("Error code: 429 - rate limit reached for this team plan")
        self.response = SimpleNamespace(headers={})
        self.body = {"error": {"message": "rate limit reached for this team plan"}}


def _route_entry_client(client):
    """The swap's client builder, faked: a real swap would resolve provider credentials."""
    from agent.route_binding import RouteEntryClient

    def build(entry, provider, model, **_kwargs):
        client.base_url = "https://openrouter.ai/api/v1"
        return RouteEntryClient(client, model, True, "chat_completions")

    return build


def _mock_response(content: str):
    msg = SimpleNamespace(content=content, tool_calls=None)
    choice = SimpleNamespace(message=msg, finish_reason="stop")
    return SimpleNamespace(choices=[choice], model="fallback/model", usage=None)


def _build_cron_agent(tmp_path, config):
    """The agent cron.scheduler builds for a pinned job, end to end (no gateway, no network)."""
    (tmp_path / "config.yaml").write_text(config, encoding="utf-8")
    job = {
        "id": "zz-walk-job", "name": "zz-walk-job",
        "prompt": "Reply PROBE_OK", "provider": _PRIMARY[0], "model": _PRIMARY[1],
        "no_agent": False, "deliver": "local",
    }
    runtime = {"api_key": "primary-key", "base_url": "https://ollama.example/v1",
               "provider": _PRIMARY[0], "api_mode": "chat_completions"}
    fallback_client = MagicMock()
    fallback_client.api_key = "fb-key"
    fallback_client.base_url = "https://openrouter.ai/api/v1"
    fallback_client._custom_headers = None
    fallback_client.default_headers = None

    with patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler._get_hermes_home", return_value=tmp_path), \
         patch("hermes_cli.env_loader.load_hermes_dotenv"), \
         patch("hermes_cli.env_loader.reset_secret_source_cache"), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider", return_value=runtime), \
         patch("tools.mcp_tool_discovery.discover_mcp_tools", return_value=[]), \
         patch("model_tools.get_tool_definitions", return_value=[]), \
         patch("model_tools.check_toolset_requirements", return_value={}), \
         patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()), \
         patch("agent.route_binding.resolve_route_entry_client",
               side_effect=_route_entry_client(fallback_client)), \
         patch("agent.model_metadata.get_model_context_length", return_value=200000), \
         patch("agent.agent_runtime_helpers.time.sleep"):
        jc = scheduler._load_cron_job_config(job, job["id"], job["name"])
        setup = scheduler._resolve_cron_agent_setup(job, job["id"], job["name"], jc)
        assert setup.blocked is None, setup.blocked
        agent = scheduler._construct_cron_agent(
            AIAgent, job, jc.cfg, setup, workdir=None, session_id="zz_walk_session",
            session_db=None, persistence=None)
    return agent, setup, fallback_client


@pytest.mark.parametrize("config", [_CONFIG_WITH_CRON, _CONFIG + "cron:\n  fallback_providers: []\n"])
def test_construction_hands_the_declared_cron_chain_to_the_agent(tmp_path, config):
    """The one difference from an unpinned job: this chain, not the global one."""
    agent, setup, _client = _build_cron_agent(tmp_path, config)
    expected = _CRON_CHAIN if config is _CONFIG_WITH_CRON else None
    assert setup.fallback_model == expected
    assert agent._fallback_chain == (expected or [])


def test_pinned_cron_job_walks_its_chain_and_completes_on_a_429(tmp_path, caplog):
    """The regression: 429 on the pinned primary lands on the chain entry and finishes there."""
    caplog.set_level(logging.INFO)
    agent, _setup, fallback_client = _build_cron_agent(tmp_path, _CONFIG_WITH_CRON)
    assert agent._fallback_chain == _CRON_CHAIN
    agent._api_max_retries = 1
    calls = []

    def fake_api_call(api_kwargs):
        calls.append((agent.provider, agent.model))
        if agent.provider == _PRIMARY[0]:
            raise _RateLimited()
        return _mock_response("PROBE_OK")

    with patch("agent.turn_api_call._should_stream", return_value=False), \
         patch("agent.route_binding.resolve_route_entry_client",
               side_effect=_route_entry_client(fallback_client)), \
         patch.object(agent, "_interruptible_api_call", side_effect=fake_api_call), \
         patch.object(agent, "_persist_session"), \
         patch.object(agent, "_save_trajectory"), \
         patch.object(agent, "_cleanup_task_resources"), \
         patch("agent.turn_recovery.interruptible_backoff_sleep", lambda *a, **k: None):
        result = agent.run_conversation("Reply PROBE_OK")

    assert result["completed"] is True, result
    assert result["final_response"] == "PROBE_OK"
    # The turn moved off the pinned primary and finished on the declared entry.
    assert (agent.provider, agent.model) == ("openrouter", "z-ai/glm-5.2")
    assert agent._fallback_activated is True
    assert calls[0] == _PRIMARY
    assert calls[-1] == ("openrouter", "z-ai/glm-5.2")
    # Same loud line a chat logs — this is what was missing from the cron run log.
    assert f"Fallback activated: {_PRIMARY[1]} → z-ai/glm-5.2 (openrouter)" in caplog.text


def test_no_chain_job_logs_why_it_cannot_fail_over(tmp_path, caplog):
    """No declared chain: the run still fails, but the decision is now in the log."""
    caplog.set_level(logging.INFO)
    agent, setup, fallback_client = _build_cron_agent(tmp_path, _CONFIG)  # global chain only; pinned job
    assert setup.fallback_model is None
    agent._api_max_retries = 1

    def fake_api_call(api_kwargs):
        raise _RateLimited()

    with patch("agent.turn_api_call._should_stream", return_value=False), \
         patch("agent.route_binding.resolve_route_entry_client",
               side_effect=_route_entry_client(fallback_client)), \
         patch.object(agent, "_interruptible_api_call", side_effect=fake_api_call), \
         patch.object(agent, "_persist_session"), \
         patch.object(agent, "_save_trajectory"), \
         patch.object(agent, "_cleanup_task_resources"), \
         patch("agent.turn_recovery.interruptible_backoff_sleep", lambda *a, **k: None):
        result = agent.run_conversation("Reply PROBE_OK")

    assert result["failed"] is True
    assert "has no fallback chain to walk" in caplog.text
    assert "Fallback activated" not in caplog.text


def test_chain_summary_names_entries_and_the_pinned_gap():
    job = {"id": "j", "provider": _PRIMARY[0], "model": _PRIMARY[1]}
    assert _fallback_chain_summary(job, _CRON_CHAIN) == "z-ai/glm-5.2 (openrouter)"
    assert "pinned" in _fallback_chain_summary(job, None)
    assert "cron.fallback_providers" in _fallback_chain_summary(job, None)
    assert _fallback_chain_summary({}, None) == "none configured"
