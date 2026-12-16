"""A launch-policy session whose snapshot declares no fallback chain must still walk the owning
profile's CURRENT ``fallback_providers`` when its primary route fails credential resolution.

A local desktop chat freezes its policy at creation: ``config_json`` carries ``fallback_providers: []``
and only ``/model`` rewrites the ``model`` section, so a session created before the owner configured a
fallback keeps an empty chain forever. ``resolve_runtime_with_fallback`` then re-raises the primary's
``AuthError`` and ``run_turn_runner`` fails the turn before any agent exists (0 API calls). The
managed-worker path already prefers the owner's per-turn chain (``worker_route``); the in-process
policy turn did not.
"""
import json
from types import SimpleNamespace

import pytest

from hermes_cli.auth import AuthError


NOUS_ENTRY = {"provider": "nous", "model": "openai/gpt-6.3-astra"}
NOUS_RUNTIME = {
    "provider": "nous",
    "api_key": "test-key",
    "base_url": "https://inference-api.nousresearch.com/v1",
    "api_mode": "chat_completions",
    "command": None,
    "args": [],
    "credential_pool": None,
    "request_overrides": {},
    "capabilities": {},
    "requested_provider": "nous",
}
QUOTA_ERROR = "Codex provider quota exhausted (429); retry after 7404s. Credentials are still valid."


class _Policy:
    """Only the attributes ``_resolve_policy_agent_runtime`` reads off a stored policy."""

    def __init__(self, frozen, model, *, snapshot=None):
        self._frozen, self._model = frozen, model
        self.request_json = json.dumps({})
        # What the receipt froze, before secret recovery may drop entries from the effective config.
        self.config_json = json.dumps(snapshot if snapshot is not None else frozen)

    def effective(self, authority=None, **_kw):
        return self._frozen, self._model


def _frozen(chain):
    return {
        "model": {"default": "gpt-6.3-astra-900k", "provider": "openai-codex"},
        "fallback_providers": chain,
    }


@pytest.fixture
def policy_turn(monkeypatch):
    """Bind the production resolver with the Codex primary in its quota-blocked 429 state."""
    from hermes_cli import runtime_provider

    def fake_resolve(requested=None, target_model=None, **_kw):
        if (requested or "").strip().lower() == "openai-codex":
            raise AuthError(QUOTA_ERROR)
        return dict(NOUS_RUNTIME)

    monkeypatch.setattr(runtime_provider, "resolve_runtime_provider", fake_resolve)
    monkeypatch.setattr("gateway.session_authorities.active_authority", lambda _runner: SimpleNamespace())
    monkeypatch.setattr("gateway.session_policy.route_launch_key", lambda *_a, **_kw: None)
    from agent.primary_auth_fallback import set_pending_fallback

    set_pending_fallback(None)
    return SimpleNamespace()


def _resolve(policy, **kwargs):
    from gateway.run_turn_prepare import _resolve_policy_agent_runtime

    return _resolve_policy_agent_runtime(SimpleNamespace(), policy, **kwargs)


def test_snapshot_without_chain_walks_the_profile_chain(policy_turn, monkeypatch):
    from agent.primary_auth_fallback import take_pending_fallback

    monkeypatch.setattr("gateway.session_policy.profile_fallback_chain", lambda _authority: [NOUS_ENTRY])
    policy = _Policy(_frozen([]), "gpt-6.3-astra-900k")

    model, kwargs = _resolve(policy)

    assert model == "openai/gpt-6.3-astra"
    assert kwargs["provider"] == "nous"
    assert kwargs["base_url"] == NOUS_RUNTIME["base_url"]
    pending = take_pending_fallback()
    assert pending, "the pre-agent fallback notice must reach the turn's one-shot slot"
    notice, primary_route = pending
    assert "openai-codex/gpt-6.3-astra-900k" in notice
    assert "nous/openai/gpt-6.3-astra" in notice
    assert primary_route == {"provider": "openai-codex", "model": "gpt-6.3-astra-900k"}


def test_snapshot_chain_wins_over_the_profile_chain(policy_turn, monkeypatch):
    def _unexpected(_authority):
        raise AssertionError("a snapshot that declares its own chain must not read the profile chain")

    monkeypatch.setattr("gateway.session_policy.profile_fallback_chain", _unexpected)
    policy = _Policy(_frozen([NOUS_ENTRY]), "gpt-6.3-astra-900k")

    model, kwargs = _resolve(policy)

    assert model == "openai/gpt-6.3-astra"
    assert kwargs["provider"] == "nous"


def test_empty_profile_chain_still_raises(policy_turn, monkeypatch):
    monkeypatch.setattr("gateway.session_policy.profile_fallback_chain", lambda _authority: [])
    policy = _Policy(_frozen([]), "gpt-6.3-astra-900k")

    with pytest.raises(AuthError, match="Codex provider quota exhausted"):
        _resolve(policy)


def test_route_control_lookup_never_falls_back(policy_turn, monkeypatch):
    monkeypatch.setattr("gateway.session_policy.profile_fallback_chain", lambda _authority: [NOUS_ENTRY])
    policy = _Policy(_frozen([]), "gpt-6.3-astra-900k")

    with pytest.raises(AuthError, match="Codex provider quota exhausted"):
        _resolve(policy, fallback=False)


def test_snapshot_entry_dropped_by_secret_recovery_is_not_resurrected(policy_turn, monkeypatch):
    """The profile chain still lists the fallback whose rotated key the policy dropped: it must stay dropped."""
    monkeypatch.setattr("gateway.session_policy.profile_fallback_chain", lambda _authority: [NOUS_ENTRY])
    # The receipt froze a fallback; secret recovery removed it from the effective config.
    policy = _Policy(_frozen([]), "gpt-6.3-astra-900k", snapshot=_frozen([NOUS_ENTRY]))

    with pytest.raises(AuthError, match="Codex provider quota exhausted"):
        _resolve(policy)
