"""A launch-policy session frozen before its owner configured ``fallback_providers`` still walks the
chain its agent gets when the primary fails credential resolution (quota 429, cooled-down pool),
instead of failing the turn before any API call (#171321)."""
import json
from types import SimpleNamespace

import pytest

from hermes_cli.auth import AuthError

PRIMARY = {"default": "gpt-6.3-astra-900k", "provider": "openai-codex"}
FALLBACK = {"provider": "nous", "model": "openai/gpt-6.3-astra"}
FALLBACK_RUNTIME = {"provider": "nous", "api_key": "fb-key", "base_url": "https://inference-api.nousresearch.com/v1",
                    "api_mode": "chat_completions", "requested_provider": "nous"}


class _Policy:
    """The attributes ``_resolve_policy_agent_runtime`` and ``_fallback_chain`` read off a stored policy."""

    def __init__(self, snapshot_chain=(), *, effective_chain=None, safe_mode=False, ignore_user_config=False):
        snapshot = {"model": dict(PRIMARY), "fallback_providers": list(snapshot_chain)}
        self.config_json, self.request_json = json.dumps(snapshot), json.dumps({})
        chain = list(snapshot_chain) if effective_chain is None else effective_chain
        self._effective = {"model": dict(PRIMARY), "fallback_providers": chain}
        self.safe_mode, self.ignore_user_config = safe_mode, ignore_user_config or safe_mode
        self.followed_sections = ()

    def effective(self, authority=None, **_kw):
        return self._effective, PRIMARY["default"]

    def config(self, authority=None, **_kw):
        return self._effective


@pytest.fixture
def resolve(monkeypatch):
    """The production resolver, with the primary quota-blocked and the owner's profile listing FALLBACK."""
    from hermes_cli import runtime_provider

    def fake_resolve(requested=None, **_kw):
        if requested == "openai-codex":
            raise AuthError("Codex provider quota exhausted (429); retry after 7404s.")
        # The walk stays inside route_runtime's frozen scope: a frozen key never rides to another host.
        assert runtime_provider._FROZEN_RUNTIME_CONFIG.get() is not None
        return dict(FALLBACK_RUNTIME)

    monkeypatch.setattr(runtime_provider, "resolve_runtime_provider", fake_resolve)
    runner = SimpleNamespace(_refresh_fallback_model=lambda: [dict(FALLBACK)])
    monkeypatch.setattr("gateway.session_authorities.active_authority", lambda _r: SimpleNamespace(runner=runner))
    monkeypatch.setattr("gateway.session_policy.route_launch_key", lambda *_a, **_kw: None)
    from agent.primary_auth_fallback import set_pending_fallback
    from gateway.run_turn_prepare import _resolve_policy_agent_runtime
    set_pending_fallback(None)
    return lambda policy: _resolve_policy_agent_runtime(runner, policy)


def test_session_frozen_without_a_chain_walks_the_owners_current_chain(resolve):
    from agent.primary_auth_fallback import take_pending_fallback

    model, kwargs = resolve(_Policy())

    assert (model, kwargs["provider"], kwargs["base_url"]) == (
        FALLBACK["model"], "nous", FALLBACK_RUNTIME["base_url"])
    notice, primary_route = take_pending_fallback()
    assert "openai-codex/gpt-6.3-astra-900k" in notice
    assert primary_route == {"provider": "openai-codex", "model": PRIMARY["default"]}


@pytest.mark.parametrize("policy", [
    _Policy(safe_mode=True),
    _Policy(ignore_user_config=True),
    # The receipt froze FALLBACK; its rotated secret made recovery drop it, so it stays dropped.
    _Policy([FALLBACK], effective_chain=[]),
], ids=["safe-mode", "ignore-user-config", "dropped-by-secret-recovery"])
def test_profile_chain_never_reaches_a_bypass_or_a_dropped_entry(resolve, policy):
    with pytest.raises(AuthError, match="quota exhausted"):
        resolve(policy)
