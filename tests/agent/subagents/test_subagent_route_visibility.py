"""Live route visibility for delegated children: display route is separate from continuation route."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


@pytest.fixture(autouse=True)
def _restore_active_subagents():
    from agent.subagents.registry import _active_subagents, _active_subagents_lock

    with _active_subagents_lock:
        saved = dict(_active_subagents)
    yield
    with _active_subagents_lock:
        _active_subagents.clear()
        _active_subagents.update(saved)


def _register(record):
    from agent.subagents.registry import _active_subagents, _active_subagents_lock

    with _active_subagents_lock:
        _active_subagents[record["subagent_id"]] = record
    return record


def _relay_parent():
    callback = MagicMock()
    parent = SimpleNamespace(_delegate_spinner=None, tool_progress_callback=callback)
    return parent, callback


def test_relay_route_change_updates_live_route_but_not_continuation_route():
    from agent.subagents.progress import _build_child_progress_callback
    from agent.subagents.registry import _resume_spec, subagent_live_model

    parent, callback = _relay_parent()
    route = SimpleNamespace(creds={"provider": "primary-provider", "model": "primary-model"})
    route_request = {"provider": "primary-provider", "model": "primary-model"}
    child = SimpleNamespace(_delegate_resume={"route": route, "request": route_request}, session_id="child-session")
    record = _register({
        "subagent_id": "sa-route", "goal": "check logs", "status": "running", "agent": child,
        "model": "primary-model", "live_model": "primary-model",
    })
    relay = _build_child_progress_callback(
        0, "check logs", parent, subagent_id="sa-route", model="primary-model", provider="primary-provider",
    )

    # A fallback before the child has emitted any token still reaches the row immediately.
    relay.on_route_change("fallback-model", "fallback-provider")

    assert callback.call_args_list[-1].args[0] == "subagent.progress"
    assert callback.call_args_list[-1].kwargs["model"] == "fallback-model"
    preview = callback.call_args_list[-1].args[2]
    assert "fallback-model" in preview and "fallback-provider" in preview
    assert relay.model == "fallback-model" and relay.provider == "fallback-provider"
    assert subagent_live_model(record) == "fallback-model"
    assert record["live_provider"] == "fallback-provider"

    # Continuation still rebuilds the original coherent model/provider pair.
    spec = _resume_spec(record)
    assert spec["model"] == "primary-model"
    assert spec["route"].creds == {"provider": "primary-provider", "model": "primary-model"}
    assert spec["request"] == route_request


def test_wired_route_callback_updates_no_relay_registry_display_only():
    from agent.subagents.registry import _resume_spec, subagent_live_model
    from agent.subagents.spawn import _wire_child_route_callback

    route = SimpleNamespace(creds={"provider": "primary-provider", "model": "primary-model"})
    child = SimpleNamespace(_delegate_resume={"route": route}, session_id="child-session")
    record = _register({
        "subagent_id": "sa-no-relay", "goal": "work", "status": "running", "agent": child,
        "model": "primary-model",
    })
    _wire_child_route_callback(child, None, "sa-no-relay")

    child.route_change_callback(model="fallback-model", provider="fallback-provider")
    assert record["model"] == "primary-model"
    assert subagent_live_model(record) == "fallback-model"
    assert record["live_provider"] == "fallback-provider"
    assert _resume_spec(record)["model"] == "primary-model"

    child.route_change_callback(model="primary-model", provider="primary-provider")
    assert subagent_live_model(record) == "primary-model"
    assert record["model"] == "primary-model"


def _route_agent():
    from agent.route_binding import RouteEntryClient

    agent = MagicMock()
    agent.model = "primary-model"
    agent.provider = "primary-provider"
    agent.base_url = "https://primary.example/v1"
    agent.api_mode = "chat_completions"
    agent.context_compressor = MagicMock()
    agent._fallback_activated = True
    agent._fallback_index = 0
    agent._rate_limit_backoff_count = 0
    agent._anthropic_prompt_cache_policy = MagicMock(return_value=(False, False))
    agent._ensure_lmstudio_runtime_loaded = MagicMock()
    fallback_client = MagicMock()
    fallback_client.base_url = "https://fallback.example/v1"
    route = RouteEntryClient(fallback_client, "fallback-model", True, "chat_completions", None)
    return agent, route


def _bind(agent, route):
    from agent.route_binding import bind_route_entry

    entry = {"model": "fallback-model", "provider": "fallback-provider"}
    patches = (
        patch("agent.route_binding.resolve_route_entry_client", return_value=route),
        patch("agent.client_lifecycle._swap_fallback_clients"),
        patch("agent.agent_runtime_helpers.sync_credential_pool_entry_id"),
        patch("agent.chat_completion_helpers._update_fallback_context_compressor"),
        patch("agent.chat_completion_helpers._reresolve_fallback_reasoning_config"),
        patch("agent.chat_completion_helpers._rescope_fallback_extra_body"),
        patch("agent.chat_completion_helpers._rebind_fallback_credential_pool"),
    )
    with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6]:
        return bind_route_entry(agent, entry, entry["provider"], entry["model"])


def _restore(agent):
    from agent.route_binding import reinstall_primary_runtime

    with (
        patch("agent.route_binding.reinstall_runtime_snapshot"),
        patch("agent.agent_runtime_helpers._rebind_primary_credential_pool"),
        patch("agent.route_verdicts.restore_primary_route_verdicts"),
    ):
        reinstall_primary_runtime(agent, {}, "primary-provider", "primary-model", None, None)


def test_fallback_and_primary_restore_notify_the_live_route_callback():
    agent, route = _route_agent()
    observed = []
    agent.route_change_callback = lambda *, model=None, provider=None: observed.append((model, provider))

    assert _bind(agent, route) == ("primary-model", "primary-provider")
    assert observed == [("fallback-model", "fallback-provider")]
    assert (agent.model, agent.provider) == ("fallback-model", "fallback-provider")

    agent.model, agent.provider = "primary-model", "primary-provider"
    _restore(agent)
    assert observed[-1] == ("primary-model", "primary-provider")
    assert (agent.model, agent.provider) == ("primary-model", "primary-provider")


def test_route_change_callback_failure_is_fail_open(caplog):
    agent, route = _route_agent()

    def raising(*, model=None, provider=None):
        raise RuntimeError("observer secret must not be logged")

    agent.route_change_callback = raising

    with caplog.at_level("WARNING"):
        assert _bind(agent, route) == ("primary-model", "primary-provider")
        agent.model, agent.provider = "primary-model", "primary-provider"
        _restore(agent)

    warnings = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert warnings.count("Route change callback failed") == 2
    assert all("observer secret" not in warning for warning in warnings)


def test_subagent_list_projection_uses_live_model_without_rewriting_record():
    from gateway.session_ancillary import subagent_row

    record = {
        "subagent_id": "sa-row", "goal": "work", "status": "running",
        "model": "primary-model", "live_model": "fallback-model",
    }
    row = subagent_row(record)
    assert row["model"] == "fallback-model"
    assert record["model"] == "primary-model"
