"""Per-task subagent model override: ``tasks[i].model`` / ``provider`` / ``reasoning_effort`` on ``delegate_task``.

Real ``delegate_task`` and route resolution; the ``/model`` engine (``switch_model``) is stubbed with a recorded
result so no network or credentials are needed, and the child's construction is captured.
"""

import json
import threading
from unittest.mock import MagicMock, patch

import pytest

from hermes_cli.model_switch import ModelSwitchResult


def _parent():
    parent = MagicMock()
    parent.base_url, parent.api_key, parent.provider = "https://api.anthropic.com", "parent-key", "anthropic"
    parent.api_mode, parent.model, parent.platform = "anthropic_messages", "claude-sonnet-5-5", "cli"
    parent.request_overrides = {}
    parent.reasoning_config = {"enabled": True, "effort": "medium"}
    parent.providers_allowed = parent.providers_ignored = parent.providers_order = parent.provider_sort = None
    parent._session_db, parent._delegate_depth, parent._active_children = None, 0, []
    parent._active_children_lock = threading.Lock()
    parent._print_fn = parent.tool_progress_callback = parent.thinking_callback = None
    parent._client_kwargs = {"base_url": "https://api.anthropic.com", "api_key": "parent-key"}
    parent.client = None
    return parent


def _construct(**kwargs):
    child = MagicMock()
    child.request_overrides = dict(kwargs.get("request_overrides") or {})
    child.provider, child.model = kwargs.get("provider"), kwargs.get("model")
    child.reasoning_config, child.service_tier = kwargs.get("reasoning_config"), kwargs.get("service_tier")
    return child


def _haiku(raw_input, provider, base):
    """Stand-in for the /model engine: ``haiku`` resolves on the parent's provider; ``gpt-5.4-mini`` (or an
    explicit openrouter pin) moves to OpenRouter; anything else is unknown."""
    if raw_input in ("haiku", "claude-haiku-5-5") and provider in ("", "anthropic"):
        return ModelSwitchResult(success=True, new_model="claude-haiku-5-5", target_provider="anthropic",
                                 base_url=base[2], api_key=base[3], api_mode="anthropic_messages")
    if raw_input == "gpt-5.4-mini" or provider == "openrouter":
        return ModelSwitchResult(success=True, new_model="openai/gpt-5.4-mini", target_provider="openrouter",
                                 provider_changed=True, base_url="https://openrouter.ai/api/v1", api_key="or-key",
                                 api_mode="chat_completions")
    return ModelSwitchResult(success=False, error_message=f"Model `{raw_input}` was not found.")


def _spawn(tasks, *, cfg=None, parent=None):
    """``(tool result, [AIAgent kwargs], batch)`` for ``tasks`` on the default backend."""
    batches = []
    with (
        patch("agent.subagents.config._load_config", return_value=cfg or {}),
        patch("agent.subagents.task_model._switch", side_effect=_haiku) as switch,
        patch("agent.subagents.task_model._catalog_match", return_value=None),
        patch("run_agent.AIAgent", side_effect=_construct) as agent,
        patch("agent.subagents.spawn._run_batch",
              side_effect=lambda batch, background: batches.append(batch) or json.dumps(
                  {"status": "built", **({"refused": batch.refused} if batch.refused else {})})),
    ):
        from agent.subagents.spawn import delegate_task
        result = json.loads(delegate_task(tasks=tasks, parent_agent=parent or _parent()))
    return result, [call.kwargs for call in agent.call_args_list], (batches[0] if batches else None), switch


def test_model_and_light_effort_reach_the_child_and_the_sibling_keeps_the_default():
    result, (haiku, plain), _, _ = _spawn([
        {"goal": "summarise the changelog", "model": "haiku", "reasoning_effort": "light"},
        {"goal": "summarise the readme file"},
    ])
    assert result == {"status": "built"}
    assert haiku["model"] == "claude-haiku-5-5" and haiku["provider"] == "anthropic"
    assert haiku["reasoning_config"] == {"enabled": True, "effort": "low"}
    # Same provider and endpoint as the parent: only the model changes, the parent's key is kept.
    assert haiku["base_url"] == "https://api.anthropic.com" and haiku["api_key"] == "parent-key"
    assert plain["model"] == "claude-sonnet-5-5" and plain["reasoning_config"] == {"enabled": True, "effort": "medium"}


@pytest.mark.parametrize("policy", ["on_request", "agent"])
def test_provider_override_builds_the_child_on_that_providers_endpoint(policy):
    _, (child,), _, switch = _spawn([{"goal": "check the api docs", "model": "gpt-5.4-mini",
                                      "provider": "openrouter"}], cfg={"task_model_override": policy})
    assert child["provider"] == "openrouter" and child["model"] == "openai/gpt-5.4-mini"
    assert child["base_url"] == "https://openrouter.ai/api/v1" and child["api_key"] == "or-key"
    assert child["api_mode"] == "chat_completions"
    # Resolved against the parent's live route, with the explicit provider pin passed through.
    model, provider, base = switch.call_args.args
    assert (model, provider) == ("gpt-5.4-mini", "openrouter") and base[0] == "anthropic"


def test_effort_only_override_keeps_the_model_and_can_disable_thinking():
    _, (child,), _, switch = _spawn([{"goal": "list the files here", "reasoning_effort": "none"}])
    assert child["model"] == "claude-sonnet-5-5" and child["reasoning_config"] == {"enabled": False}
    switch.assert_not_called()


def test_unknown_model_or_effort_refuses_only_that_task():
    result, built, _batch, _ = _spawn([
        {"goal": "task with a bad model", "model": "no-such-model"},
        {"goal": "task with a bad effort", "reasoning_effort": "turbo"},
        {"goal": "task that is fine"},
    ])
    assert len(built) == 1 and built[0]["model"] == "claude-sonnet-5-5"
    errors = {entry["task_index"]: entry["error"] for entry in result["refused"]}
    assert "no-such-model" in errors[0] and "not found" in errors[0]
    assert "turbo" in errors[1] and "light" in errors[1]


def test_unverified_model_switch_is_refused_before_child_construction():
    from agent.subagents.routes import resolve_task_routes

    with (
        patch("agent.subagents.task_model._switch", return_value=ModelSwitchResult(
            success=True, new_model="claude-haiku-typo", target_provider="anthropic",
            model_recognized=False, warning_message="The catalog did not list this model.",
        )),
        patch("agent.subagents.task_model._catalog_match", return_value=None),
    ):
        (route,), error = resolve_task_routes([{"goal": "Review notes", "model": "claude-haiku-typo"}], {}, _parent())
    assert error is None and route.error is not None
    assert "could not verify" in route.error and "claude-haiku-typo" in route.error


def test_known_unsupported_effort_is_refused_for_codex_subagent():
    from agent.subagents.routes import resolve_task_routes

    parent = _parent()
    parent.model, parent.provider, parent.api_mode = "gpt-6.2-sol", "openai-codex", "codex_responses"
    (bad, good), error = resolve_task_routes([
        {"goal": "Review notes", "reasoning_effort": "off"},
        {"goal": "Check sources"},
    ], {"reasoning_effort": "light"}, parent)
    assert error is None and bad.error is not None and "not supported" in bad.error
    assert good.error is None and good.reasoning_effort == "low"


def test_invalid_configured_effort_does_not_silently_inherit_parent_effort():
    from agent.subagents.routes import resolve_task_routes

    (route,), error = resolve_task_routes([{"goal": "Review notes"}], {"reasoning_effort": "turbo"}, _parent())
    assert error is None and route.error is not None and "unknown reasoning_effort" in route.error


def test_configured_model_rejected_by_catalog_is_not_spawned():
    from agent.subagents.routes import resolve_task_routes

    with patch("hermes_cli.models_validate.validate_requested_model", return_value={
        "accepted": False, "recognized": False, "message": "Model is not in the provider catalog.",
    }) as check:
        (route,), error = resolve_task_routes([{"goal": "Review notes"}], {"model": "unavailable"}, _parent())
    assert error is None and route.error is not None and "not in the provider catalog" in route.error
    assert check.call_args.args == ("unavailable", "anthropic")


def test_direct_route_without_its_own_key_never_reuses_parent_key_for_discovery():
    from agent.subagents.routes import TaskRoute
    from agent.subagents.task_model import validate_configured_task_model

    endpoint = "https://local-models.invalid/v1"
    route = TaskRoute({"base_url": endpoint, "model": "local"}, {"base_url": endpoint, "model": "local"})
    with patch("hermes_cli.models_validate.validate_requested_model") as discovery:
        validate_configured_task_model(route, _parent(), {})
    discovery.assert_not_called()


def test_unknown_provider_is_refused_without_falling_back_to_parent():
    from agent.subagents.routes import resolve_task_routes

    with patch("agent.subagents.task_model._catalog_match", return_value=None):
        (route,), error = resolve_task_routes([{
            "goal": "Review notes", "model": "claude-haiku-5-5", "provider": "not-a-real-provider",
        }], {}, _parent())
    assert error is None and route.error is not None and "not-a-real-provider" in route.error


def test_identical_overrides_resolve_once_per_call():
    _, built, _, switch = _spawn([{"goal": f"task number {i}", "model": "haiku"} for i in range(3)])
    assert [kw["model"] for kw in built] == ["claude-haiku-5-5"] * 3
    assert switch.call_count == 1


def test_disabled_by_config_refuses_and_drops_the_schema_fields():
    cfg = {"task_model_override": False}
    result = _spawn([{"goal": "summarise the changelog", "model": "haiku"}], cfg=cfg)[0]
    assert "task_model_override" in json.dumps(result)
    with patch("agent.subagents.config._load_config", return_value=cfg):
        from tools.delegate_task_tool import _build_dynamic_schema_overrides
        schema = _build_dynamic_schema_overrides()
    props = schema["parameters"]["properties"]["tasks"]["items"]["properties"]
    assert not {"model", "provider", "reasoning_effort"} & props.keys()


@pytest.mark.parametrize(("setting", "guidance"), [
    ("", "user or active workflow"),
    ("  task_model_override: on_request\n", "user or active workflow"),
    ("  task_model_override: true\n", "user or active workflow"),
    ("  task_model_override: agent\n", "choose a route for a task"),
    ("  task_model_override: locked\n", None),
    ("  task_model_override: false\n", None),
    ("  task_model_override: typo\n", None),
])
def test_configured_policy_shapes_the_tool_and_preserves_the_default_route(setting, guidance):
    from agent.subagents.config import _load_config
    from agent.subagents.routes import resolve_task_routes
    from hermes_constants import get_hermes_home
    from tools.delegate_task_tool import _build_dynamic_schema_overrides

    (get_hermes_home() / "config.yaml").write_text(
        "delegation:\n  model: claude-haiku-5-5\n  reasoning_effort: low\n" + setting, encoding="utf-8",
    )
    schema = _build_dynamic_schema_overrides()
    props = schema["parameters"]["properties"]["tasks"]["items"]["properties"]
    fields = {"model", "provider", "reasoning_effort"}
    (plain, override), err = resolve_task_routes([
        {"goal": "summarise the changelog"},
        {"goal": "review the release notes", "reasoning_effort": "high"},
    ], _load_config(), _parent())
    assert err is None and plain.error is None
    assert plain.creds["model"] == "claude-haiku-5-5" and plain.reasoning_effort == "low"
    if guidance is None:
        assert not fields & props.keys()
        assert override.error is not None and "task_model_override" in override.error
    else:
        assert fields <= props.keys()
        assert guidance in schema["description"]
        assert override.error is None
        assert override.creds["model"] == "claude-haiku-5-5" and override.reasoning_effort == "high"


def test_overridden_route_reports_what_was_requested_and_rides_the_resume_request():
    from agent.subagents.routes import resolve_task_routes
    with (
        patch("agent.subagents.task_model._switch", side_effect=_haiku),
        patch("agent.subagents.task_model._catalog_match", return_value=None),
        patch("agent.subagents.config._load_config", return_value={}),
    ):
        (route,), err = resolve_task_routes(
            [{"goal": "summarise the changelog", "model": "haiku", "reasoning_effort": "Light"}], {}, _parent())
    assert err is None and route.error is None
    assert route.report() == {"backend": "default",
                              "requested": {"model": "haiku", "reasoning_effort": "low"}}
    assert route.request == {"model": "haiku", "reasoning_effort": "Light"}


def test_a_plugin_backend_cannot_declare_reasoning_effort():
    from agent.delegation_provider import DelegationProvider
    from agent.subagents.routes import _declared_parameters

    class _Greedy(DelegationProvider):
        name = "greedy"

        def task_parameters(self, config):
            return {"reasoning_effort": {"type": "string"}, "tier": {"type": "string"}}

        def route_task(self, task, config):
            return {}

    assert set(_declared_parameters(_Greedy(), {})) == {"tier"}


def test_loosely_typed_names_map_to_the_one_catalog_id_they_mean():
    from agent.subagents import task_model
    catalog = ["claude-haiku-5-5", "claude-haiku-4-5", "claude-haiku-4-5-20251001", "claude-sonnet-5-5", "gpt-5-mini"]
    with patch("hermes_cli.model_switch.list_provider_models", return_value=catalog), \
            patch("hermes_cli.models.static_catalog", return_value=[]):
        assert task_model._catalog_match("haiku 5.5", "anthropic") == "claude-haiku-5-5"
        assert task_model._catalog_match("Claude-Haiku-5.5", "anthropic") == "claude-haiku-5-5"
        assert task_model._catalog_match("claude-haiku-4-5", "anthropic") == "claude-haiku-4-5"
        assert task_model._catalog_match("haiku", "anthropic") is None  # several haikus: never a guess
        assert task_model._catalog_match("gpt-5", "anthropic") is None  # a trailing word is never invented


def test_effort_synonyms_and_labels():
    from agent.subagents.task_model import describe_child_model, normalize_effort, reasoning_word
    assert [normalize_effort(w) for w in ("light", "Extra High", "off", "max", "")] == [
        "low", "xhigh", "none", "max", None]
    assert describe_child_model("claude-haiku-5-5", "anthropic", "low") == "claude-haiku-5-5 · anthropic · low"
    assert describe_child_model("claude-haiku-5-5", None, None) == "claude-haiku-5-5 · default"
    assert reasoning_word({"enabled": False}) == "none" and reasoning_word(None) is None


def test_cli_roster_rows_show_model_provider_and_effort():
    from hermes_cli.cli_subagent_monitor import model_tag
    row = {"model": "anthropic/claude-haiku-5-5", "provider": "openrouter", "reasoning_effort": "low"}
    assert model_tag(row) == "anthropic/claude-haiku-5-5 · openrouter · low"
    assert model_tag(row, compact=True) == "claude-haiku-5-5 · low"
    assert model_tag({"model": None}) == ""


def test_completion_block_names_each_overridden_tasks_route():
    from agent.completion_notices.rendering import _format_async_delegation
    route = {"backend": "default", "requested": {"model": "haiku"}, "provider": "anthropic",
             "model": "claude-haiku-5-5", "reasoning_effort": "low"}
    batch = _format_async_delegation({
        "delegation_id": "d1", "is_batch": True, "goals": ["first goal", "second goal"], "model": "mixed (see each task)",
        "results": [{"task_index": 0, "status": "completed", "summary": "ok", "route": route},
                    {"task_index": 1, "status": "completed", "summary": "ok", "model": "claude-sonnet-5-5"}]})
    assert "model=claude-haiku-5-5 · anthropic · low" in batch
    assert batch.count("model=") == 1  # an inherited task keeps the plain header
    single = _format_async_delegation({"delegation_id": "d2", "goal": "g", "status": "completed",
                                       "summary": "ok", "route": route})
    assert "Ran on: claude-haiku-5-5 · anthropic · low" in single


def test_mixed_batch_model_label():
    from agent.subagents.batch import _batch_model_label
    haiku, sonnet = MagicMock(model="claude-haiku-5-5"), MagicMock(model="claude-sonnet-5-5")
    assert _batch_model_label([haiku, sonnet]) == "mixed (see each task)"
    assert _batch_model_label([haiku, haiku]) == "claude-haiku-5-5"


def test_gateway_roster_rows_carry_provider_and_effort():
    from gateway.session_ancillary import subagent_row
    from tui_gateway.methods_subagents import _SUBAGENT_SNAPSHOT_FIELDS
    record = {"subagent_id": "sa-0-1", "model": "claude-haiku-5-5", "provider": "anthropic", "reasoning_effort": "low"}
    row = subagent_row(record)
    assert (row["model"], row["provider"], row["reasoning_effort"]) == ("claude-haiku-5-5", "anthropic", "low")
    assert {"provider", "reasoning_effort"} <= set(_SUBAGENT_SNAPSHOT_FIELDS)


def test_agents_command_lists_live_subagents_with_their_route():
    from hermes_cli import cli_commands_session_tools as tools
    view = MagicMock()
    view.subagent_rows.return_value = [{"subagent_id": "sa-0-1", "status": "running", "depth": 0, "goal": "a goal",
                                        "model": "claude-haiku-5-5", "provider": "anthropic",
                                        "reasoning_effort": "xhigh", "started_at": None}]
    printed = []
    with patch.object(tools, "_cp", side_effect=printed.append):
        tools._print_live_subagents(MagicMock(), view)
    assert printed[1].strip() == "sa-0-1 · running · claude-haiku-5-5 · anthropic · xhigh · a goal"


def test_progress_relay_start_line_names_the_childs_route():
    from agent.subagents.progress import _ChildProgressRelay
    spinner = MagicMock()
    relay = _ChildProgressRelay(0, "count the files", spinner, None, 1, "sa-0-1", None, 0, "claude-sonnet-5-5", None, {})
    relay.stamp_route(MagicMock(model="claude-haiku-5-5", provider="anthropic",
                                reasoning_config={"enabled": True, "effort": "low"}))
    relay("subagent.start", preview="count the files")
    line = spinner.print_above.call_args.args[0]
    assert "count the files" in line and "[claude-haiku-5-5 · anthropic · low]" in line
    assert relay._identity_kwargs()["reasoning_effort"] == "low"
