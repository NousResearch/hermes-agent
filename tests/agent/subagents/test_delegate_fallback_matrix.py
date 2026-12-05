"""Pin x delegation.fallback_providers decision table for child agents (#80450, #65038)."""

import json
from unittest.mock import MagicMock, patch

import pytest

from agent.subagents.spawn import _build_child_agent
from agent.subagents.config import _resolve_child_fallback_chain
from tools.registry import registry
from tests.tools.test_delegate import _make_mock_parent

PARENT_CHAIN = [
    {"provider": "openrouter", "model": "gpt-4o-mini", "api_key": "sk-or-parent"}
]
DECLARED_CHAIN = [
    {"provider": "deepseek", "model": "deepseek-chat", "api_key": "sk-ds-child"}
]


def _parent(chain=None):
    parent = _make_mock_parent(depth=0)
    parent._fallback_chain = chain
    return parent



# (pinned, declared fallback_providers, expected) — the six cells plus the malformed edges.
@pytest.mark.parametrize(
    ("pinned", "declared", "expected"),
    [
        (True, "absent", None),                 # #80450: a pinned child fails loudly, never reroutes
        (True, None, None),
        (True, [], None),
        (True, DECLARED_CHAIN, DECLARED_CHAIN),
        (False, "absent", PARENT_CHAIN),        # historical default preserved
        (False, None, PARENT_CHAIN),
        (False, [], None),                      # explicit [] disables fallback
        (False, DECLARED_CHAIN, DECLARED_CHAIN),  # #65038: delegation.fallback_providers reaches the child
        (True, "not-a-list", None),
        (False, "not-a-list", PARENT_CHAIN),
        (True, [{"provider": "deepseek"}], None),
        (False, [{"provider": "deepseek"}], PARENT_CHAIN),
        (False, [{"provider": "deepseek", "model": "x"}, {"provider": "deepseek"}],
         [{"provider": "deepseek", "model": "x"}]),  # a valid route survives a malformed neighbour
    ],
)
def test_child_fallback_chain_matrix(pinned, declared, expected):
    cfg = {} if declared == "absent" else {"fallback_providers": declared}
    assert _resolve_child_fallback_chain(_parent(list(PARENT_CHAIN)), cfg, pinned=pinned) == expected


def _spawn_kwargs(parent, cfg, **overrides):
    model = overrides.pop("model", None)
    with patch("agent.subagents.config._load_config", return_value=cfg), patch("run_agent.AIAgent") as MockAgent:
        MockAgent.return_value = MagicMock()
        _build_child_agent(task_index=0, goal="matrix wiring", context=None, toolsets=None, model=model,
                           max_iterations=10, parent_agent=parent, task_count=1, **overrides)
    return MockAgent.call_args[1]


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, PARENT_CHAIN),                                                    # unpinned inherits
        ({"model": "deepseek-chat"}, None),                                    # model-only pin (#80450 model arm)
        ({"override_provider": "minimax", "override_base_url": "https://api.minimax.example/v1",
          "override_api_key": "sk-mm"}, None),                                 # provider pin
    ],
)
def test_pin_is_derived_from_provider_base_url_or_model(overrides, expected):
    assert _spawn_kwargs(_parent(list(PARENT_CHAIN)), {}, **overrides)["fallback_model"] == expected


def test_declared_chain_flows_through_real_profile_config_loader(
    tmp_path, monkeypatch
):
    """The public key must survive DEFAULT_CONFIG/profile loading without
    patching ``_load_config`` and reach the child constructor."""
    import hermes_yaml as yaml

    from hermes_constants import (
        reset_hermes_home_override,
        set_hermes_home_override,
    )

    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG", raising=False)
    token = set_hermes_home_override(tmp_path)
    try:
        (tmp_path / "config.yaml").write_text(
            yaml.safe_dump(
                {"delegation": {"fallback_providers": list(DECLARED_CHAIN)}}
            ),
            encoding="utf-8",
        )
        with patch("run_agent.AIAgent") as mock_agent:
            mock_agent.return_value = MagicMock()
            _build_child_agent(
                task_index=0,
                goal="real config loader",
                context=None,
                toolsets=None,
                model=None,
                max_iterations=10,
                parent_agent=_parent(list(PARENT_CHAIN)),
                task_count=1,
            )
    finally:
        reset_hermes_home_override(token)

    child_kwargs = mock_agent.call_args.kwargs
    assert child_kwargs["fallback_model"] == DECLARED_CHAIN


def test_explicit_empty_chain_survives_real_profile_config_loader(tmp_path, monkeypatch):
    """An explicit [] remains an authoritative disable after config loading."""
    import hermes_yaml as yaml

    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG", raising=False)
    token = set_hermes_home_override(tmp_path)
    try:
        (tmp_path / "config.yaml").write_text(
            yaml.safe_dump({"delegation": {"fallback_providers": []}}),
            encoding="utf-8",
        )
        with patch("run_agent.AIAgent") as mock_agent:
            mock_agent.return_value = MagicMock()
            _build_child_agent(
                task_index=0,
                goal="explicit disable",
                context=None,
                toolsets=None,
                model=None,
                max_iterations=10,
                parent_agent=_parent(list(PARENT_CHAIN)),
                task_count=1,
            )
    finally:
        reset_hermes_home_override(token)

    assert mock_agent.call_args.kwargs["fallback_model"] is None


def test_pinned_review_does_not_borrow_general_worker_chain(tmp_path, monkeypatch):
    """The public /review route owns its fallback policy as well as its model."""
    import hermes_yaml as yaml

    from agent.review_engine import start_review
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    monkeypatch.delenv("HERMES_IGNORE_USER_CONFIG", raising=False)
    (tmp_path / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "delegation": {
                    "fallback_providers": [
                        {"provider": "deepseek", "model": "worker-fallback"}
                    ]
                },
                "auxiliary": {
                    "review": {
                        "provider": "custom",
                        "model": "review-model",
                        "base_url": "http://127.0.0.1:18479/v1",
                        "api_key": "test-only",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    parent = _parent(list(PARENT_CHAIN))
    parent.session_id = "review-80479-parent"
    captured = {}

    class ReachedConstructor(RuntimeError):
        pass

    def capture(**kwargs):
        captured.update(kwargs)
        raise ReachedConstructor()

    token = set_hermes_home_override(tmp_path)
    try:
        with patch("run_agent.AIAgent", side_effect=capture):
            with pytest.raises(ReachedConstructor):
                start_review(
                    parent,
                    [{"role": "user", "content": "Check the last result"}],
                )
    finally:
        reset_hermes_home_override(token)

    assert captured["model"] == "review-model"
    assert captured["base_url"] == "http://127.0.0.1:18479/v1"
    assert captured["fallback_model"] is None


def test_declared_child_chain_activates_on_primary_failure():
    """The selected chain is accepted by the real fallback activation rail."""
    from agent.error_classifier import FailoverReason
    from run_agent import AIAgent

    chain = _resolve_child_fallback_chain(
        _parent(list(PARENT_CHAIN)),
        {"fallback_providers": list(DECLARED_CHAIN)},
        pinned=True,
    )
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        child = AIAgent(
            api_key="primary-test-key",
            base_url="https://primary.example/v1",
            model="primary-model",
            provider="custom",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            fallback_model=chain,
        )
    fallback_client = MagicMock()
    fallback_client.base_url = "https://fallback.example/v1"
    fallback_client.api_key = "fallback-test-key"
    with (
        patch(
            "agent.auxiliary_client.resolve_provider_client",
            return_value=(fallback_client, "deepseek-chat"),
        ),
        patch(
            "hermes_cli.model_normalize.normalize_model_for_provider",
            side_effect=lambda model, _provider: model,
        ),
    ):
        assert child._try_activate_fallback(FailoverReason.rate_limit) is True

    assert child.model == "deepseek-chat"
    assert child.provider == "deepseek"




def test_dispatch_uses_first_resolvable_delegation_fallback():
    """A quota-walled primary must fail over to the route's own chain instead of refusing the spawn."""
    from hermes_cli.auth import AuthError

    fallback_url = "https://fallback.example/v1"
    cfg = {
        "provider": "nous",
        "model": "primary-model",
        "max_spawn_depth": 2,
        "fallback_providers": [
            {"provider": "anthropic", "model": "unavailable-model"},
            {"provider": "backup", "model": "backup-model", "base_url": fallback_url},
        ],
    }

    def resolve(requested, **kwargs):
        if requested == "nous":
            raise AuthError("quota exhausted", provider=requested, code="insufficient_credits")
        if requested == "anthropic":
            raise AuthError("no API key", provider=requested, code="missing_api_key")
        assert kwargs["explicit_base_url"] == fallback_url
        return {"provider": "custom", "base_url": fallback_url, "api_key": "test-key",
                "api_mode": "chat_completions"}

    # Nested delegation runs synchronously through the registry.
    parent = _parent(list(PARENT_CHAIN))
    parent._delegate_depth = 1
    with (
        patch("agent.subagents.config._load_config", return_value=cfg),
        patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=resolve) as mock_resolve,
        patch("run_agent.AIAgent") as mock_agent,
    ):
        mock_agent.return_value.run_conversation.return_value = {
            "final_response": "done", "completed": True, "api_calls": 1,
        }
        response = registry.dispatch(
            "delegate_task", {"tasks": [{"goal": "Use the backup route"}]}, parent_agent=parent,
        )

    result = json.loads(response) if isinstance(response, str) else response
    assert "error" not in result, result
    assert result["results"][0]["status"] == "completed"
    assert [(c.kwargs["requested"], c.kwargs["target_model"]) for c in mock_resolve.call_args_list] == [
        ("nous", "primary-model"), ("anthropic", "unavailable-model"), ("backup", "backup-model"),
    ]
    child = mock_agent.call_args.kwargs
    assert (child["provider"], child["model"], child["base_url"], child["api_key"]) == (
        "backup", "backup-model", fallback_url, "test-key",
    )


def test_exhausted_chain_names_each_route_without_blaming_config():
    """When the primary and every fallback fail credential resolution, the refusal names each tried route and
    its reason instead of telling the operator to fix a configuration that is fine (quota is transient)."""
    from hermes_cli.auth import AuthError
    from agent.subagents.config import _resolve_delegation_credentials

    cfg = {"provider": "nous", "model": "primary-model",
           "fallback_providers": [{"provider": "anthropic", "model": "claude-x"}]}

    def resolve(requested, **kwargs):
        raise AuthError(f"{requested} quota exhausted", provider=requested)

    with patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=resolve):
        with pytest.raises(ValueError) as exc_info:
            _resolve_delegation_credentials(cfg, _parent())
    message = str(exc_info.value)
    assert "nous quota exhausted" in message
    assert "anthropic/claude-x: anthropic quota exhausted" in message
    assert "Check that the provider is configured" not in message


if __name__ == "__main__":
    unittest.main()
