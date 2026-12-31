"""An unusable live model selection leaves the working runtime intact."""

import contextlib
from unittest.mock import MagicMock, patch

import pytest

from persistence.workers.vocabulary import PROACTIVE_PRUNE_REARM_MODEL_CONFIG_KEY
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session
from tests.agent.test_switch_model_context import _make_agent_with_compressor


@pytest.mark.parametrize("main_context,aux_context", [(32768, None), (131072, 32768)])
def test_live_switch_rejects_small_context_without_mutation(main_context, aux_context):
    agent = _make_agent_with_compressor(config_context_length=131072)
    agent.compression_enabled = True
    agent._aux_compression_context_length_config = None
    agent._custom_providers = []
    agent._create_openai_client = MagicMock(return_value=MagicMock())
    old_client = agent.client
    old_compressor = agent.context_compressor
    old_context = old_compressor.context_length
    old_runtime = agent._primary_runtime
    old_compressor._refill_watch.tripped = True
    aux_client = MagicMock(base_url="https://aux.example/v1", api_key="dummy-test-key")
    aux_model = "auxiliary-model" if aux_context else "new-model"
    contexts = [main_context, aux_context] if aux_context else [main_context]
    with (
        patch("hermes_cli.config.load_config", return_value={}),
        patch("hermes_cli.config.load_config_readonly", return_value={}),
        patch("agent.model_metadata.get_model_context_length", side_effect=contexts),
        patch("agent.auxiliary_client.get_text_auxiliary_client", return_value=(aux_client, aux_model)),
    ):
        with pytest.raises(ValueError, match="below the minimum 64,000"):
            agent.switch_model("new-model", "openrouter", api_key="dummy-new-key",
                               base_url="https://openrouter.ai/api/v1")
    assert agent.model == "primary-model"
    assert agent.client is old_client
    assert agent.context_compressor is old_compressor
    assert old_compressor.model == "primary-model"
    assert old_compressor.context_length == old_context
    assert old_compressor._refill_watch.tripped
    assert agent._primary_runtime is old_runtime


def test_live_switch_records_the_probed_compression_route():
    """A successful switch latches the probe with its route, as revalidation does, so the next request
    does not mistake the fresh ceiling for one left by another summariser."""
    agent = _make_agent_with_compressor(config_context_length=131072)
    agent.compression_enabled = True
    agent._aux_compression_context_length_config = None
    agent._custom_providers = []
    agent._create_openai_client = MagicMock(return_value=MagicMock())
    agent._compression_feasibility_route = ("stale",)
    aux_client = MagicMock(base_url="https://aux.example/v1", api_key="dummy-test-key")
    route = ("auto", "", "", "")
    with (
        patch("hermes_cli.config.load_config", return_value={}),
        patch("hermes_cli.config.load_config_readonly", return_value={}),
        patch("agent.model_metadata.get_model_context_length", return_value=131072),
        patch("agent.auxiliary_client.get_text_auxiliary_client", return_value=(aux_client, "new-model")),
        patch("agent.compaction._feasibility.compression_route_identity", return_value=route),
    ):
        agent.switch_model("new-model", "openrouter", api_key="dummy-new-key",
                           base_url="https://openrouter.ai/api/v1")
    assert agent.model == "new-model"
    assert agent._compression_feasibility_checked is True
    assert agent._compression_feasibility_route == route


@contextlib.contextmanager
def _switch_environment(contexts, *, num_ctx=None, aux_model="new-model", aux_url="https://openrouter.ai/api/v1"):
    aux_client = MagicMock(base_url=aux_url, api_key="dummy-test-key")
    with (
        patch("hermes_cli.config.load_config", return_value={}),
        patch("hermes_cli.config.load_config_readonly", return_value={}),
        patch("agent.model_metadata.get_model_context_length", side_effect=lambda model, **_kw: contexts[model]),
        patch("agent.agent_init_ollama.query_ollama_num_ctx", side_effect=lambda *_a, **_kw: num_ctx),
        patch("agent.auxiliary_client.get_text_auxiliary_client", return_value=(aux_client, aux_model)),
    ):
        yield


def _switchable_agent():
    agent = _make_agent_with_compressor(config_context_length=131072)
    agent.compression_enabled = True
    agent._aux_compression_context_length_config = None
    agent._custom_providers = []
    agent._create_openai_client = MagicMock(return_value=MagicMock())
    agent._emit_warning = MagicMock()
    return agent


def _durable_state(store, session_id):
    """The rows as a restarted process reads them, through a fresh compressor."""
    fresh = _make_agent_with_compressor(config_context_length=131072).context_compressor
    fresh.bind_session_state(store, session_id, persistence=store)
    cooldown = fresh.get_active_compression_failure_cooldown()
    return (fresh._ineffective_compression_count, fresh._fallback_compression_streak,
            fresh._consecutive_overload_aborts, fresh._proactive_prune_rearm_tokens,
            cooldown and cooldown["error"])


def test_rejected_switch_keeps_the_persisted_compression_state(tmp_path):
    """update_model() zeroes these in the session row, so a rejection must come before it runs."""
    store = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(store, "s1", "cli")
        agent = _switchable_agent()
        compressor = agent.context_compressor
        compressor.bind_session_state(store, "s1", persistence=store)
        compressor._record_ineffective_compression_verdict(2)
        compressor._fallback_compression_streak = 3
        compressor._persist_fallback_compression_streak()
        compressor._consecutive_overload_aborts = 1
        compressor._persist_consecutive_overload_aborts()
        compressor._record_compression_failure_cooldown(600, "summariser down")
        compressor._durable_write("patch_session_model_config", "test", {PROACTIVE_PRUNE_REARM_MODEL_CONFIG_KEY: 90000})
        before = _durable_state(store, "s1")
        assert before == (2, 3, 1, 90000, "summariser down")
        contexts = {"new-model": 32768, "good-model": 131072}
        with _switch_environment(contexts), pytest.raises(ValueError, match="below the minimum 64,000"):
            agent.switch_model("new-model", "openrouter", api_key="k", base_url="https://openrouter.ai/api/v1")
        assert _durable_state(store, "s1") == before
        assert compressor._config_context_length == agent._config_context_length == 131072
        with _switch_environment(contexts, aux_model="good-model"):
            agent.switch_model("good-model", "openrouter", api_key="k", base_url="https://openrouter.ai/api/v1")
        assert _durable_state(store, "s1") == (0, 0, 0, 0, None)  # an accepted switch still resets them
    finally:
        store.close()


@pytest.mark.parametrize("advertised,served,window", [(131072, 65536, 65536), (131072, 32768, None), (40960, 65536, 40960)])
def test_local_switch_is_judged_by_the_window_the_destination_serves(advertised, served, window):
    """The outgoing model's num_ctx neither admits the next local model nor stays on its requests."""
    url = "http://127.0.0.1:11434/v1"
    agent = _switchable_agent()
    agent._ollama_num_ctx = 131072
    with _switch_environment({"new-model": advertised}, num_ctx=served, aux_url=url):
        if window is None:
            with pytest.raises(ValueError, match="32,768"):
                agent.switch_model("new-model", "custom", api_key="k", base_url=url)
            assert (agent.model, agent._ollama_num_ctx) == ("primary-model", 131072)
            return
        agent.switch_model("new-model", "custom", api_key="k", base_url=url)
    assert agent._ollama_num_ctx == served
    assert agent.context_compressor.context_length == window


def test_switch_away_from_a_local_server_drops_its_num_ctx():
    agent = _switchable_agent()
    agent._ollama_num_ctx = 65536
    with _switch_environment({"new-model": 131072}):
        agent.switch_model("new-model", "openrouter", api_key="k", base_url="https://openrouter.ai/api/v1")
    assert agent._ollama_num_ctx is None


def test_accepted_switch_reports_the_clamp_once_through_the_warning_path():
    agent = _switchable_agent()
    with _switch_environment({"new-model": 400000, "small-aux": 80000}, aux_model="small-aux",
                             aux_url="https://aux.example/v1"):
        agent.switch_model("new-model", "openrouter", api_key="k", base_url="https://openrouter.ai/api/v1")
    assert agent.context_compressor.threshold_tokens == 80000
    agent._emit_warning.assert_called_once()
    assert "Auto-lowered" in agent._emit_warning.call_args.args[0]
    assert agent._compression_warning == agent._emit_warning.call_args.args[0]
