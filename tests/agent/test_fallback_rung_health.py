"""Rung health memory: a recently dead fallback rung is not walked into first again.

The chain is ordered, so without memory a rung that just 429'd is retried first on the next
turn. These tests pin the TTL map (skip, expiry, success clears, auth until config change)
and the visible notice that names the answering model and the skipped ones.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent import fallback_rung_health as health
from agent.error_classifier import FailoverReason
from hermes_cli.fallback_config import apply_fallback_chain_to_agent
from run_agent import AIAgent

_PRIMARY_URL = "http://127.0.0.1:9101/v1"
_RUNG_A_URL = "http://127.0.0.1:9102/v1"
_RUNG_B_URL = "http://127.0.0.1:9103/v1"


def _holder():
    """Stand-in for an agent: the outcome map is a plain attribute."""
    return SimpleNamespace()


def _agent(fallback):
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.context_compressor.get_model_context_length", return_value=200_000),
    ):
        agent = AIAgent(
            api_key="***", provider="custom", base_url=_PRIMARY_URL, model="primary-model",
            quiet_mode=True, skip_context_files=True, skip_memory=True, fallback_model=fallback,
        )
    agent.client = MagicMock()
    return agent


def _fallback_client(base_url):
    client = MagicMock()
    client.api_key, client.base_url = "***", base_url
    return client


_CHAIN = [
    {"provider": "subq", "model": "dead-model", "base_url": _RUNG_A_URL},
    {"provider": "mercury", "model": "live-model", "base_url": _RUNG_B_URL},
]


# ── the TTL map ──────────────────────────────────────────────────────────────

def test_ttl_expiry_readmits_the_rung(monkeypatch):
    holder = _holder()
    health.record_rung_failure(holder, "subq", "m", "rate_limit", now=100.0)
    monkeypatch.setattr(health, "monotonic_now", lambda: 100.0 + health.RATE_LIMIT_TTL_S - 1)
    assert health.rung_skip_reason(holder, "subq", "m") is not None
    monkeypatch.setattr(health, "monotonic_now", lambda: 100.0 + health.RATE_LIMIT_TTL_S + 1)
    assert health.rung_skip_reason(holder, "subq", "m") is None


def test_server_failure_has_the_shorter_ttl(monkeypatch):
    holder = _holder()
    health.record_rung_failure(holder, "mercury", "m", "server", now=0.0)
    monkeypatch.setattr(health, "monotonic_now", lambda: health.TRANSIENT_TTL_S + 1)
    assert health.rung_skip_reason(holder, "mercury", "m") is None


def test_success_clears_the_rung():
    holder = _holder()
    health.record_rung_failure(holder, "subq", "m", "server")
    assert health.record_rung_success(holder, "subq", "m") is True
    assert health.rung_skip_reason(holder, "subq", "m") is None
    assert health.record_rung_success(holder, "subq", "m") is False


def test_auth_failure_stays_out_until_config_changes(monkeypatch):
    holder = _holder()
    health.record_rung_failure(holder, "subq", "m", "auth", now=0.0)
    monkeypatch.setattr(health, "monotonic_now", lambda: 10**9)
    reason = health.rung_skip_reason(holder, "subq", "m")
    assert reason is not None and "config change" in reason
    health.clear_auth_failures(holder)
    assert health.rung_skip_reason(holder, "subq", "m") is None


def test_unclassified_reason_benches_nothing():
    # A context overflow or a rejected payload says nothing about the route's health.
    holder = _holder()
    assert health.failure_class_for_reason(FailoverReason.context_overflow) is None
    health.record_rung_failure(
        holder, "subq", "m", health.failure_class_for_reason(FailoverReason.context_overflow)
    )
    assert health.rung_skip_reason(holder, "subq", "m") is None


def test_chain_edit_readmits_auth_benched_rungs():
    agent = _agent([{"provider": "subq", "model": "dead-model"}])
    health.record_rung_failure(agent, "subq", "dead-model", "auth")
    apply_fallback_chain_to_agent(agent, _CHAIN)
    assert health.rung_skip_reason(agent, "subq", "dead-model") is None


# ── the walk and its notice ─────────────────────────────────────────────────

def test_429_rung_is_skipped_and_named_in_the_notice():
    agent = _agent(_CHAIN)
    health.record_rung_failure(agent, "subq", "dead-model", "rate_limit")
    notices = []
    with (
        patch("agent.auxiliary_client.resolve_provider_client",
              return_value=(_fallback_client(_RUNG_B_URL), "live-model")),
        patch("agent.fallback_notice.announce_fallback_switch",
              side_effect=lambda *a, **k: notices.append(a[-1])),
    ):
        assert agent._try_activate_fallback(reason=FailoverReason.rate_limit) is True
    assert (agent.provider, agent.model) == ("mercury", "live-model")
    assert len(notices) == 1
    assert "using live-model via mercury" in notices[0]
    assert "Skipped: dead-model via subq (rate-limited" in notices[0]


def test_expired_rung_is_tried_again(monkeypatch):
    agent = _agent(_CHAIN)
    health.record_rung_failure(agent, "subq", "dead-model", "rate_limit", now=100.0)
    monkeypatch.setattr(health, "monotonic_now", lambda: 100.0 + health.RATE_LIMIT_TTL_S + 1)
    with (
        patch("agent.auxiliary_client.resolve_provider_client",
              return_value=(_fallback_client(_RUNG_A_URL), "dead-model")),
        patch("agent.fallback_notice.announce_fallback_switch"),
    ):
        assert agent._try_activate_fallback(reason=FailoverReason.server_error) is True
    assert (agent.provider, agent.model) == ("subq", "dead-model")


def test_a_failed_rung_is_remembered_for_the_next_walk():
    agent = _agent([{"provider": "subq", "model": "dead-model", "base_url": _RUNG_A_URL}])
    with (
        patch("agent.auxiliary_client.resolve_provider_client",
              return_value=(_fallback_client(_RUNG_A_URL), "dead-model")),
        patch("agent.fallback_notice.announce_fallback_switch"),
    ):
        assert agent._try_activate_fallback(reason=FailoverReason.server_error) is True
        # dead-model now 429s: the next walk benches it instead of opening on it again.
        assert agent._try_activate_fallback(reason=FailoverReason.rate_limit) is False
    assert "rate-limited" in (health.rung_skip_reason(agent, "subq", "dead-model") or "")


def test_init_walk_skips_a_benched_rung():
    agent = SimpleNamespace(
        provider="openrouter", model="primary", base_url=None, api_key=None,
        _fallback_activated=False, quiet_mode=True,
    )
    health.record_rung_failure(agent, "deepseek", "d1", "rate_limit")
    with patch("agent.auxiliary_client.resolve_provider_client",
               return_value=(_fallback_client("http://127.0.0.1:9999/v1"), "d2")):
        from agent.agent_init_fallback import walk_init_fallback_chain
        pick = walk_init_fallback_chain(
            agent, [{"provider": "deepseek", "model": "d1"}, {"provider": "kimi", "model": "d2"}]
        )
    assert pick.index == 1
    assert (agent.provider, agent.model) == ("kimi", "d2")
