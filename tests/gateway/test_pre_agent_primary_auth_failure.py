"""The primary provider's failed login, found while resolving a gateway turn's route, belongs to that turn.

Drives the production path (``_resolve_session_agent_runtime`` bound to the runner, then
``TurnRunner.run_sync``), as ``test_pre_agent_fallback_notice`` does: another chat resolving its own
route on another thread must not erase or replace this turn's failure, and a later step that swaps
the turn onto a different provider (``/model --once``, an API caller's provider) drops it.
"""
import threading
import types
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from gateway.session import Platform, SessionSource
from gateway.turn_context import TurnContext
from hermes_cli.auth import AuthError
from tests.gateway.test_pre_agent_fallback_notice import _RecordingAgent, _runner_with_real_runtime_resolution

_FALLBACK = {"provider": "anthropic", "model": "claude-sonnet-5", "api_key": "backup-key", "base_url": "u"}


def _primary_auth_fails(**kw):
    if kw.get("requested") is None:  # the primary, resolved from config.yaml
        raise AuthError("No access token found for Nous Portal", provider="nous")
    return dict(_FALLBACK)


def _ctx(agent_cls=None):
    return TurnContext(
        source=SessionSource(platform=Platform.LOCAL, chat_id="c", user_id="u"),
        message="hi", history=[], session_id="sid", session_key="test-session-key", user_config={},
        AIAgent=agent_cls or _RecordingAgent, resolve_display_setting=lambda *_a: False, _run_still_current=lambda: True,
        _hooks_ref=SimpleNamespace(loaded_hooks=False),
    )


def _run(runner, ctx, *extra):
    from gateway.run_turn_runner import TurnRunner

    patches = [
        patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=_primary_auth_fails),
        patch("hermes_cli.runtime_provider._get_model_config", return_value={"provider": "nous", "default": "hermes-5"}),
        patch("gateway.run._load_gateway_config",
              return_value={"fallback_providers": [{"provider": "anthropic", "model": "claude-sonnet-5"}]}),
        patch("gateway.run._resolve_gateway_model", return_value="hermes-5"),
        patch("gateway.run._get_channel_override", return_value=None),
        patch("gateway.run._credential_pool_for_provider", return_value=None),
        *extra,
    ]
    for p in patches:
        p.start()
    try:
        TurnRunner(runner, ctx).run_sync()
    finally:
        for p in reversed(patches):
            p.stop()
    return ctx.agent_holder[0]


def test_another_chats_resolution_on_another_thread_keeps_this_turns_primary_failure():
    runner = _runner_with_real_runtime_resolution()
    override = {"model": "gpt-5", "provider": "openrouter", "api_key": "k2", "base_url": "u2"}
    # The other chat has a /model override: its resolution takes the fast path, which clears any stash.
    runner._peek_session_state.side_effect = lambda *a, **k: (
        SimpleNamespace(conversation=SimpleNamespace(model_override=override))
        if threading.current_thread().name == "other-chat" else None)
    from gateway import run_turn_prepare

    real_channel = run_turn_prepare._resolve_channel_runtime

    def other_chat_resolves_meanwhile(*args, **kwargs):
        other = threading.Thread(target=runner._resolve_session_agent_runtime, name="other-chat",
                                 kwargs={"session_key": "other-key"})
        other.start()
        other.join(10)
        return real_channel(*args, **kwargs)

    agent = _run(runner, _ctx(), patch.object(run_turn_prepare, "_resolve_channel_runtime",
                                              side_effect=other_chat_resolves_meanwhile))
    failure = agent._primary_auth_failure
    assert failure is not None and failure.provider == "nous"
    # The other chat's fast path cleared a runner-wide notice mid-resolution: this turn's fallback is its own.
    assert agent._pre_agent_fallback and agent._pre_agent_primary_route == {"provider": "nous", "model": "hermes-5"}


def test_another_chat_resolving_while_this_turns_agent_builds_keeps_this_turns_primary_route():
    """Chat B resolves (and falls back for) another primary while chat A's agent is being built: A's session
    must keep A's primary route, not save B's for its next resume."""
    runner = _runner_with_real_runtime_resolution()
    runner._serving_channel_config = lambda _source: object()
    source = SessionSource(platform=Platform.LOCAL, chat_id="other", user_id="u")

    def channel(*_a, **_k):  # only the other chat's channel pins a (provider-less) model
        return SimpleNamespace(model="other-model", provider=None) if threading.current_thread().name == "other-chat" else None

    class _SlowBuild(_RecordingAgent):
        def __init__(self, **kwargs):
            other = threading.Thread(target=runner._resolve_session_agent_runtime, name="other-chat",
                                     kwargs={"source": source, "session_key": "other-key"})
            other.start()
            other.join(10)
            super().__init__(**kwargs)

    agent = _run(runner, _ctx(_SlowBuild), patch("gateway.run._get_channel_override", side_effect=channel))
    assert agent._pre_agent_fallback and agent._pre_agent_primary_route == {"provider": "nous", "model": "hermes-5"}
    assert "nous/hermes-5" in agent._pending_fallback_notice


@pytest.mark.parametrize("via", ["channel", "session"])
def test_a_provider_less_override_that_fell_back_runs_the_fallback_entrys_model(via):
    """The default provider is benched for a provider-less channel or ``/model`` model: the turn sends the
    fallback entry's model to the fallback's endpoint, never the override's model on the backup's credentials."""
    from gateway.run_agent_cache import GatewayAgentCacheMixin

    runner, extra = _runner_with_real_runtime_resolution(), []
    if via == "channel":
        runner._serving_channel_config = lambda _source: object()
        extra = [patch("gateway.run._get_channel_override", return_value=SimpleNamespace(model="hermes-x", provider=None))]
    else:
        state = SimpleNamespace(conversation=SimpleNamespace(model_override={"model": "hermes-x"}))
        runner._peek_session_state.return_value = runner._session_state.return_value = state
        for name in ("_session_model_override", "_apply_session_model_override"):
            setattr(runner, name, types.MethodType(getattr(GatewayAgentCacheMixin, name), runner))
    agent = _run(runner, _ctx(_AgentWithRoute), *extra)
    assert (agent.model, agent.provider, agent.base_url) == ("claude-sonnet-5", "anthropic", "u")
    assert agent._pre_agent_fallback and agent._pre_agent_primary_route == {"provider": "nous", "model": "hermes-x"}
    assert "nous/hermes-x" in agent._pending_fallback_notice


def test_a_route_replaced_after_resolution_drops_the_primary_failure():
    """``/model --once`` moves this turn to another provider: the backup the failure names is not the
    route that runs, so a failure of that route must not tell the user to sign in to Nous."""
    runner = _runner_with_real_runtime_resolution()

    def once_to_openrouter(_turn, _policy, model, runtime_kwargs):
        return "gpt-5", {**runtime_kwargs, "provider": "openrouter", "base_url": "https://openrouter.test/v1"}

    agent = _run(runner, _ctx(_AgentWithProvider),
                 patch("gateway.session_cli_turn.one_turn_route", side_effect=once_to_openrouter))
    assert agent.provider == "openrouter"
    assert agent._primary_auth_failure is None
    assert not agent._pre_agent_fallback and agent._pre_agent_primary_route is None
    assert not getattr(agent, "_pending_fallback_notice", None)


def test_the_fallback_route_that_runs_keeps_the_primary_failure():
    agent = _run(_runner_with_real_runtime_resolution(), _ctx(_AgentWithProvider))
    assert agent.provider == "anthropic"
    assert agent._primary_auth_failure is not None and agent._primary_auth_failure.backup == "anthropic"


class _AgentWithProvider(_RecordingAgent):
    """The real AIAgent keeps the provider it was built with on ``.provider``."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.provider = kwargs.get("provider")


class _AgentWithRoute(_RecordingAgent):
    """The real AIAgent keeps the provider and endpoint it was built with."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.provider = kwargs.get("provider")
        self.base_url = kwargs.get("base_url")


def test_a_route_swapped_to_another_endpoint_of_the_same_provider_drops_the_primary_failure():
    """``/model --once`` keeps the backup's provider slug (``anthropic``) but moves the turn to another
    endpoint: that endpoint is not the backup the failure names, so its failure is its own."""
    runner = _runner_with_real_runtime_resolution()

    def once_to_another_endpoint(_turn, _policy, model, runtime_kwargs):
        return model, {**runtime_kwargs, "base_url": "https://other-gateway.test/v1", "api_key": "k2"}

    agent = _run(runner, _ctx(_AgentWithRoute),
                 patch("gateway.session_cli_turn.one_turn_route", side_effect=once_to_another_endpoint))
    assert (agent.provider, agent.base_url) == ("anthropic", "https://other-gateway.test/v1")
    assert agent._primary_auth_failure is None


def test_the_backup_endpoint_that_runs_keeps_the_primary_failure():
    agent = _run(_runner_with_real_runtime_resolution(), _ctx(_AgentWithRoute))
    assert (agent.provider, agent.base_url) == ("anthropic", "u")
    assert agent._primary_auth_failure is not None


def test_a_different_account_on_the_backup_endpoint_does_not_inherit_the_primary_login_failure():
    """An explicit route can replace the backup API key without changing provider or URL.

    A rejection from that different account must name its own credentials, not a previously
    expired primary login. API model routes can supply an explicit key at the same endpoint.
    """
    runner = _runner_with_real_runtime_resolution()

    def once_to_another_account(_turn, _policy, model, runtime_kwargs):
        assert runtime_kwargs["api_key"] == "backup-key"
        return model, {**runtime_kwargs, "api_key": "another-account-key"}

    agent = _run(runner, _ctx(_AgentWithRoute),
                 patch("gateway.session_cli_turn.one_turn_route", side_effect=once_to_another_account))
    assert (agent.provider, agent.base_url) == ("anthropic", "u")
    assert agent._primary_auth_failure is None
    from agent.primary_auth_fallback import lead_failed_turn_with_primary_auth

    visible = {"failed": True, "final_response": "Backup API key rejected", "failure_reason": "auth"}
    lead_failed_turn_with_primary_auth(agent, visible)
    assert visible["final_response"] == "Backup API key rejected"
    assert "primary_auth_failure" not in visible


def test_a_route_moved_to_another_url_of_the_backups_provider_drops_the_primary_failure():
    """``/model --once`` keeps the backup's provider and key but sends to another endpoint: that endpoint's
    refusals are its own. The turn compares the route it resolved with the one it runs, field by field."""
    runner = _runner_with_real_runtime_resolution()

    def once_to_another_url(_turn, _policy, model, runtime_kwargs):
        return model, {**runtime_kwargs, "base_url": "https://other-gateway.test/v1"}

    agent = _run(runner, _ctx(_AgentWithRoute),
                 patch("gateway.session_cli_turn.one_turn_route", side_effect=once_to_another_url))
    assert (agent.provider, agent.base_url) == ("anthropic", "https://other-gateway.test/v1")
    assert agent._primary_auth_failure is None


def test_a_channel_override_to_another_provider_drops_the_primary_failure():
    """A channel's own provider (``channel_overrides``) replaces the route resolution fell back to, before the
    turn runner sees it: a refusal there is that provider's own, not the primary's lapsed login."""
    runner = _runner_with_real_runtime_resolution()
    runner._serving_channel_config = lambda _source: object()
    channel = SimpleNamespace(model="gpt-5", provider="openrouter")
    agent = _run(runner, _ctx(_AgentWithRoute),
                 patch("gateway.run._get_channel_override", return_value=channel),
                 patch("gateway.run._resolve_runtime_agent_kwargs_for_provider",
                       return_value={"provider": "openrouter", "api_key": "k2", "base_url": "u2"}))
    assert agent.provider == "openrouter"
    assert agent._primary_auth_failure is None
    assert not agent._pre_agent_fallback and agent._pre_agent_primary_route is None
    assert not getattr(agent, "_pending_fallback_notice", None)


@pytest.mark.parametrize("via", ["channel", "once", "api"])
def test_an_explicit_route_that_matches_the_backup_exactly_is_not_a_fallback(via):
    """A channel's own provider, ``/model --once`` or an API request that selects the backup's very route is the
    user's selection: no fallback notice, and the session must not persist the global primary in its place."""
    from contextlib import ExitStack

    runner = _runner_with_real_runtime_resolution()
    with ExitStack() as stack:
        extra = []
        if via == "channel":
            runner._serving_channel_config = lambda _source: object()
            extra = [patch("gateway.run._get_channel_override",
                           return_value=SimpleNamespace(model=_FALLBACK["model"], provider="anthropic")),
                     patch("gateway.run._resolve_runtime_agent_kwargs_for_provider", return_value=dict(_FALLBACK))]
        elif via == "once":
            extra = [patch("gateway.session_cli_turn.cli_turn", return_value={"model_override": {"model": "claude-sonnet-5"}}),
                     patch("gateway.session_cli_turn.one_turn_runtime", side_effect=lambda _o, model, rt, _c: (model, rt))]
        else:
            from gateway.session_api_turn import api_execution
            adapter = SimpleNamespace(_model_routes={}, _select_agent_runtime=lambda _rt, model, **_k: (model, None, None, None))
            stack.callback(api_execution.reset, api_execution.set(
                {"adapter": adapter, "history": None, "content": "hi", "relay_metadata": None,
                 "settings": {"requested_model": "claude-sonnet-5", "requested_provider": "anthropic"}}))
        agent = _run(runner, _ctx(_AgentWithRoute), *extra)
    assert (agent.model, agent.provider, agent.base_url) == ("claude-sonnet-5", "anthropic", "u")
    assert not agent._pre_agent_fallback and agent._pre_agent_primary_route is None
    assert not getattr(agent, "_pending_fallback_notice", None)


def test_a_session_model_outranks_a_channel_provider_that_resolves_to_the_backups_account():
    """Resolution fell back for the provider-less ``/model``; the channel's own provider then selects a route on
    the backup's very account. That is the channel's route, so the session's ``/model`` still names the model."""
    from gateway.run_agent_cache import GatewayAgentCacheMixin

    runner = _runner_with_real_runtime_resolution()
    runner._serving_channel_config = lambda _source: object()
    state = SimpleNamespace(conversation=SimpleNamespace(model_override={"model": "session-model"}))
    runner._peek_session_state.return_value = runner._session_state.return_value = state
    for name in ("_session_model_override", "_apply_session_model_override"):
        setattr(runner, name, types.MethodType(getattr(GatewayAgentCacheMixin, name), runner))
    agent = _run(runner, _ctx(_AgentWithRoute),
                 patch("gateway.run._get_channel_override", return_value=SimpleNamespace(model="channel-model", provider="anthropic")),
                 patch("gateway.run._resolve_runtime_agent_kwargs_for_provider", return_value=dict(_FALLBACK)))
    assert (agent.model, agent.provider) == ("session-model", "anthropic")
    assert not agent._pre_agent_fallback and agent._pre_agent_primary_route is None
