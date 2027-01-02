"""Reset-aware primary restore — stay on fallback until the primary's
rate-limit window actually resets.

``restore_primary_runtime`` retries the primary at the top of every turn
once the 60s ``_rate_limited_until`` cooldown clears.  For transient 429s
that is correct, but subscription-window limits (Claude Pro/Max 5-hour
windows, ChatGPT weekly caps) report reset times hours or days away.  The
credential pool already knows that timestamp (``last_error_reset_at``),
and until it elapses every restore attempt is a guaranteed failure that
invalidates the prompt cache twice per turn (primary → fail → fallback).

The gate must FAIL OPEN: no pool, no reset info, or any error in the gate
falls through to the existing per-turn retry, so recovery can never happen
later than it does today.
"""

import time
from dataclasses import replace
from hermes_time import deadline_clock
from unittest.mock import MagicMock, patch

from run_agent import AIAgent
from agent.credential_pool import (
    STATUS_DEAD,
    STATUS_EXHAUSTED,
    STATUS_OK,
    CredentialPool,
    PooledCredential,
)


# =============================================================================
# Helpers
# =============================================================================

def _entry(
    provider="openrouter",
    id="cred-1",
    status=STATUS_OK,
    reset_at=None,
    status_at=None,
    error_code=None,
):
    return PooledCredential(
        provider=provider,
        id=id,
        label=f"label-{id}",
        auth_type="api_key",
        priority=1,
        source="manual",
        access_token="sk-test-1234567890",
        last_status=status,
        last_status_at=status_at,
        last_error_code=error_code,
        last_error_reset_at=reset_at,
    )


class _FakePool:
    """Minimal stand-in for CredentialPool in agent-level tests."""

    def __init__(self, provider, next_at=None, available=False, raise_on_next=False):
        self.provider = provider
        self._next_at = next_at
        self._available = available
        self._raise = raise_on_next
        self.next_available_calls = 0

    def next_available_at(self, **_kwargs):
        self.next_available_calls += 1
        if self._raise:
            raise RuntimeError("boom")
        return self._next_at

    def has_credentials(self):
        return True

    def has_available(self, **_kwargs):
        return self._available

    def select(self, **_kwargs):
        return None


def _make_tool_defs(*names):
    return [
        {
            "type": "function",
            "function": {
                "name": n,
                "description": f"{n} tool",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        for n in names
    ]


def _make_agent(fallback_model=None):
    with (
        patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs("web_search")),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-12345678",
            base_url="https://my-llm.example.com/v1",
            provider="custom",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            fallback_model=fallback_model,
        )
        agent.client = MagicMock()
        return agent


def _activate_fallback(agent):
    mock_client = MagicMock()
    mock_client.api_key = "fallback-key-1234"
    mock_client.base_url = "https://openrouter.ai/api/v1"
    with patch(
        "agent.auxiliary_client.resolve_provider_client",
        return_value=(mock_client, None),
    ):
        assert agent._try_activate_fallback() is True
    assert agent._fallback_activated is True


# =============================================================================
# CredentialPool.next_available_at()
# =============================================================================

class TestNextAvailableAt:
    def test_all_exhausted_returns_earliest_reset(self):
        now = time.time()
        pool = CredentialPool(
            "openrouter",
            [
                _entry(id="a", status=STATUS_EXHAUSTED, reset_at=now + 7200, error_code=429),
                _entry(id="b", status=STATUS_EXHAUSTED, reset_at=now + 3600, error_code=429),
            ],
        )
        assert pool.next_available_at() == now + 3600
        pool.entries()[1].model_cooldowns = {"a": now + 5400, "b": now + 9000}
        pool.entries()[1].model_cooldown_provider_dated = {"a": True, "b": True}
        assert pool.next_available_at(model="a") == now + 5400
        assert pool.next_available_at(model="b") == now + 7200

    def test_an_entrys_later_hold_outweighs_another_entrys_earlier_one(self):
        """Every hold on one credential must elapse: +4800s account and +12600s model on one
        entry beat another entry's +18000s model hold, but not by the shorter +4800s."""
        now = time.time()
        pool = CredentialPool("anthropic", [
            replace(_entry("anthropic", "a", STATUS_EXHAUSTED, reset_at=now + 4800, error_code=429),
                    model_cooldowns={"claude": now + 12600},
                    model_cooldown_provider_dated={"claude": True}),
            replace(_entry("anthropic", "b", STATUS_EXHAUSTED, reset_at=now + 18000, error_code=429),
                    model_cooldowns={"claude": now + 18000},
                    model_cooldown_provider_dated={"claude": True}),
        ])
        assert pool.next_available_at(model="claude") == now + 12600

    def test_recorded_only_keeps_a_local_ttl_out_of_a_durable_receipt(self):
        """A recorded receipt may use a provider reset, never a local retry estimate."""
        now = time.time()
        pool = CredentialPool("openrouter", [
            _entry(id="a", status=STATUS_EXHAUSTED, status_at=now, error_code=429),
        ])
        assert pool.next_available_at() is not None
        assert pool.next_available_at(recorded_only=True) is None
        deadline, local = pool.next_available_deadline()
        assert deadline is not None and deadline > now and local
        pool.entries()[0].last_error_reset_at = now + 3600
        assert pool.next_available_at(recorded_only=True) == now + 3600
        assert pool.next_available_deadline() == (now + 3600, False)

    def test_earliest_deadline_reports_a_local_retry_estimate(self):
        """A 30s local throttle ahead of a 6h window is the same shape as a real route recovery;
        the deadline's source tells them apart."""
        now = time.time()
        pool = CredentialPool("anthropic", [
            _entry("anthropic", "local", STATUS_EXHAUSTED, status_at=now, error_code=429),
            _entry("anthropic", "window", STATUS_EXHAUSTED, reset_at=now + 21600, error_code=429),
        ])
        assert pool.next_available_deadline() == (now + 3600, True)
        assert pool.next_available_at(recorded_only=True) is None

    def test_model_less_deadline_reads_the_winning_models_source(self):
        """Only an explicit provider source makes a model cooldown a recorded reset; a model-less
        route must not read an untyped ``.get(None)`` as a window."""
        now = time.time()
        entry = _entry(id="a", status=STATUS_OK)
        entry.model_cooldowns = {"m": now + 30}
        pool = CredentialPool("anthropic", [entry])
        for dated, is_local in ((True, False), (False, True), (None, True)):
            entry.model_cooldown_provider_dated = None if dated is None else {"m": dated}
            assert pool.next_available_deadline() == (now + 30, is_local), dated
            assert pool.next_available_at(recorded_only=True) == (None if is_local else now + 30)

    def test_provider_dated_transient_window_survives_a_reload(self):
        """Anthropic's ``Retry-After: 5`` on an ``allowed`` response stays a 5s reset even though
        the verdict is transient: the deadline, not the kind, says it is provider-supplied."""
        now = time.time()
        entry = _entry(id="a", status=STATUS_OK)
        entry.model_cooldowns = {"m": now + 5}
        entry.model_cooldown_kinds = {"m": "transient"}
        entry.model_cooldown_provider_dated = {"m": True}
        reloaded = PooledCredential.from_dict("anthropic", entry.to_dict())
        pool = CredentialPool("anthropic", [reloaded])
        assert pool.next_available_deadline() == (now + 5, False)
        assert pool.next_available_at(recorded_only=True) == now + 5

    def test_unverified_legacy_model_timer_stays_local_after_reload(self):
        """An older writer's kindless 3000s timer has no source; it must not become a reset."""
        now = time.time()
        entry = _entry(id="a", status=STATUS_OK)
        entry.model_cooldowns = {"m": now + 3000}
        reloaded = PooledCredential.from_dict("anthropic", entry.to_dict())
        pool = CredentialPool("anthropic", [reloaded])
        assert pool.next_available_deadline() == (now + 3000, True)
        assert pool.next_available_at(recorded_only=True) is None

    def test_refresh_unavailable_estimate_is_local(self):
        """The short timer ``mark_refresh_failed`` records is this process's retry, not a
        provider-reported reset."""
        from agent.credential_pool_refresh_failure import REFRESH_UNAVAILABLE_REASON
        now = time.time()
        pool = CredentialPool("openrouter", [
            _entry(id="a", status=STATUS_EXHAUSTED, reset_at=now + 30, error_code=503),
        ])
        pool.entries()[0].last_error_reason = REFRESH_UNAVAILABLE_REASON
        assert pool.next_available_at(recorded_only=True) is None
        assert pool.next_available_deadline() == (now + 30, True)

    def test_a_losing_local_throttle_keeps_the_winning_providers_source(self, monkeypatch):
        """A later undated 30s throttle must not relabel a 2h provider window as local."""
        now = time.time()
        pool = CredentialPool("anthropic", [
            replace(_entry("anthropic", "a", STATUS_OK),
                    model_cooldowns={"m": now + 7200},
                    model_cooldown_provider_dated={"m": True}),
        ])
        monkeypatch.setattr(pool, "_persist", lambda *args, **kwargs: None)
        pool._cool_down_model(pool.entries()[0], "m", {}, failure_reason="rate_limit")
        entry = pool.entries()[0]
        assert entry.model_cooldowns["m"] == now + 7200
        assert entry.model_cooldown_provider_dated["m"] is True
        assert pool.next_available_deadline(model="m") == (now + 7200, False)

    def test_reset_cleared_after_returns_the_cleared_provenance(self, monkeypatch):
        """Cross-process ``hermes auth reset`` clears the cooldown's source with the cooldown."""
        from agent.credential_pool import pool as pool_module
        now = time.time()
        pool = CredentialPool("anthropic", [
            _entry("anthropic", "a", STATUS_EXHAUSTED, reset_at=now + 60, status_at=now, error_code=429),
        ])
        row = {"id": "a", "status_cleared_at": now + 10, "model_cooldowns": None,
               "model_cooldown_kinds": None, "model_cooldown_provider_dated": None}
        monkeypatch.setattr(pool_module, "read_credential_pool", lambda provider: [row])
        health = pool._reset_cleared_after(pool.entries()[0])
        assert health["model_cooldown_provider_dated"] is None

    def test_available_entry_returns_none(self):
        now = time.time()
        pool = CredentialPool(
            "openrouter",
            [
                _entry(id="a", status=STATUS_OK),
                _entry(id="b", status=STATUS_EXHAUSTED, reset_at=now + 3600, error_code=429),
            ],
        )
        assert pool.next_available_at() is None

    def test_elapsed_cooldown_counts_as_available(self):
        """An exhausted entry whose reset time has passed re-enters rotation,
        so the pool reports available (None) even without clear_expired."""
        now = time.time()
        pool = CredentialPool(
            "openrouter",
            [_entry(id="a", status=STATUS_EXHAUSTED, reset_at=now - 10, error_code=429)],
        )
        assert pool.next_available_at() is None

    def test_exhausted_without_timestamps_returns_none(self):
        """No reset info at all -> None (fail open), not a guess."""
        pool = CredentialPool(
            "openrouter",
            [_entry(id="a", status=STATUS_EXHAUSTED, reset_at=None, status_at=None)],
        )
        assert pool.next_available_at() is None

    def test_exhausted_with_status_at_uses_ttl(self):
        """Without an explicit reset_at, last_status_at + TTL is the estimate."""
        now = time.time()
        pool = CredentialPool(
            "openrouter",
            [_entry(id="a", status=STATUS_EXHAUSTED, status_at=now, error_code=429)],
        )
        result = pool.next_available_at()
        assert result is not None
        assert result > now

    def test_dead_only_returns_none(self):
        """DEAD entries never re-enter via TTL; report no wait info."""
        pool = CredentialPool(
            "openrouter",
            [_entry(id="a", status=STATUS_DEAD, status_at=time.time())],
        )
        assert pool.next_available_at() is None

    def test_empty_pool_returns_none(self):
        pool = CredentialPool("openrouter", [])
        assert pool.next_available_at() is None

    def test_endpoint_url_counts_only_the_entries_serving_it(self):
        """Another endpoint's entries neither make the pool available nor bring its reset forward."""
        now = time.time()
        here, there = "https://api.example.com/v1", "https://other.example.com/v1"
        pool = CredentialPool("deepseek", [
            replace(_entry("deepseek", "a", STATUS_EXHAUSTED, reset_at=now + 3600, error_code=429), base_url=here),
            replace(_entry("deepseek", "b", STATUS_OK), base_url=there),
            replace(_entry("deepseek", "c", STATUS_EXHAUSTED, reset_at=now + 60, error_code=429), base_url=there),
        ])
        assert pool.next_available_at() is None
        assert pool.next_available_at(endpoint_url=here) == now + 3600

    def test_lift_renews_the_endpoints_cooling_entry_beside_another_endpoints_available_one(self):
        """The probe needs the benched entry's expired token renewed first; an available entry for
        another endpoint neither stands in for it nor counts as the endpoint's availability, and
        another endpoint's cooling entry keeps its single-use grant."""
        now = time.time()
        here, there = "https://api.example.com/v1", "https://other.example.com/v1"
        pool = CredentialPool("deepseek", [
            replace(_entry("deepseek", "a", STATUS_EXHAUSTED, reset_at=now + 3600, error_code=429), base_url=here),
            replace(_entry("deepseek", "b", STATUS_OK), base_url=there),
            replace(_entry("deepseek", "c", STATUS_EXHAUSTED, reset_at=now + 3600, error_code=429), base_url=there),
        ])
        renewed = []
        with patch.object(pool, "_codex_probe_needs_grant", lambda entry: entry.id in ("a", "c")), \
                patch.object(pool, "_refresh_pending_entries", lambda pending: renewed.extend(e.id for e in pending)):
            assert pool.lift_reopened_cooldowns(endpoint_url=here) is False
        assert renewed == ["a"]

    def test_runs_under_the_pool_lock(self):
        """next_available_at must hold self._lock like every other
        _available_entries caller — a concurrent select()/rotation can
        otherwise tear self._entries mid-iteration (see has_available)."""
        pool = CredentialPool("openrouter", [])
        held = {}

        original = pool._available_entries

        def _probe(**kwargs):
            # self._lock is an RLock (deferred-refresh mutations self-lock),
            # so a same-thread non-blocking acquire always succeeds; probe
            # ownership from a helper thread instead.
            import threading as _t

            blocked = _t.Event()

            def _try():
                if not pool._lock.acquire(blocking=False):
                    blocked.set()
                else:
                    pool._lock.release()

            worker = _t.Thread(target=_try)
            worker.start()
            worker.join(timeout=5)
            held["locked"] = blocked.is_set()
            return original(**kwargs)

        pool._available_entries = _probe
        pool.next_available_at()
        assert held["locked"], "next_available_at called _available_entries without self._lock"


# =============================================================================
# restore_primary_runtime() gate
# =============================================================================

class TestResetAwareRestoreGate:
    FB = {"provider": "openrouter", "model": "anthropic/claude-sonnet-4"}

    def test_stays_on_fallback_until_reset(self):
        agent = _make_agent(fallback_model=self.FB)
        _activate_fallback(agent)
        agent._rate_limited_until = 0  # 60s transient cooldown already cleared

        # Attached pool matches the primary provider and says: nobody can
        # serve until an hour from now.
        agent._credential_pool = _FakePool("custom", next_at=time.time() + 3600)

        assert agent._restore_primary_runtime() is False
        assert agent._fallback_activated is True
        assert agent.provider == "openrouter"
        assert agent.model == "anthropic/claude-sonnet-4"

    def test_restores_once_reset_elapsed(self):
        agent = _make_agent(fallback_model=self.FB)
        original_model = agent.model
        _activate_fallback(agent)
        agent._rate_limited_until = 0

        agent._credential_pool = _FakePool("custom", next_at=None)

        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            assert agent._restore_primary_runtime() is True
        assert agent._fallback_activated is False
        assert agent.model == original_model
        assert agent.provider == "custom"

    def test_past_reset_time_does_not_block(self):
        agent = _make_agent(fallback_model=self.FB)
        _activate_fallback(agent)
        agent._rate_limited_until = 0

        agent._credential_pool = _FakePool("custom", next_at=time.time() - 5)

        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            assert agent._restore_primary_runtime() is True
        assert agent._fallback_activated is False

    def test_fails_open_on_pool_error(self):
        """Any exception inside the gate must not break restore."""
        agent = _make_agent(fallback_model=self.FB)
        _activate_fallback(agent)
        agent._rate_limited_until = 0

        agent._credential_pool = _FakePool("custom", raise_on_next=True)

        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            assert agent._restore_primary_runtime() is True
        assert agent._fallback_activated is False

    def test_cross_provider_fallback_loads_primary_pool(self):
        """After a cross-provider fallback the attached pool belongs to the
        fallback provider; the gate must consult the PRIMARY's pool."""
        agent = _make_agent(fallback_model=self.FB)
        _activate_fallback(agent)
        agent._rate_limited_until = 0

        # Attached pool is the fallback provider's (mismatch with "custom").
        agent._credential_pool = _FakePool("openrouter", next_at=None)
        primary_pool = _FakePool("custom", next_at=time.time() + 3600)

        with patch("agent.credential_pool.load_pool", return_value=primary_pool) as lp:
            assert agent._restore_primary_runtime() is False
        assert any(c.args == ("custom",) for c in lp.call_args_list)
        assert primary_pool.next_available_calls == 1
        assert agent._fallback_activated is True



    def test_transient_cooldown_still_respected(self):
        """The existing 60s monotonic gate fires before the reset-aware one."""
        agent = _make_agent(fallback_model=self.FB)
        _activate_fallback(agent)
        agent._rate_limited_until = deadline_clock() + 60
        pool = _FakePool("custom", next_at=None)
        agent._credential_pool = pool

        assert agent._restore_primary_runtime() is False
        # Reset-aware gate never consulted — short-circuited by the 60s gate.
        assert pool.next_available_calls == 0
