"""Tests for per-turn primary runtime restoration and transport recovery.

Verifies that:
1. Fallback is turn-scoped: a new turn restores the primary model/provider
2. The fallback chain index resets so all fallbacks are available again
3. Context compressor state is restored alongside the runtime
4. Transient transport errors get one recovery cycle before fallback
5. Recovery is skipped for aggregator providers (OpenRouter, Nous)
6. Non-transport errors don't trigger recovery
"""

import time
from types import SimpleNamespace
from hermes_time import deadline_clock
import pytest
from unittest.mock import MagicMock, patch


from run_agent import AIAgent


def test_fallback_round_trip_scopes_the_live_context_pin():
    from agent.agent_init import set_config_context_length
    from agent.agent_runtime_helpers import restore_primary_runtime
    from agent.compaction.context_accounting import agent_context_marker
    from agent.route_binding import bind_route_entry

    endpoint = "https://api.openai.com/v1"
    agent = AIAgent(model="gpt-4.1", provider="openai-api", api_key="fixture", base_url=endpoint,
                    quiet_mode=True, skip_memory=True, skip_context_files=True, enabled_toolsets=[])
    # A live edit after construction. Same numeric window as the fallback, but only the primary is pinned.
    cc = agent.context_compressor
    set_config_context_length(agent, 128_000)
    cc.context_length = 128_000
    entry = dict(model="gpt-4o", provider="openai-api", api_key="fixture", base_url=endpoint)
    assert bind_route_entry(agent, entry, entry["provider"], entry["model"])
    assert agent_context_marker(agent) != "pinned"
    assert agent._config_context_length is cc._config_context_length is None
    assert restore_primary_runtime(agent)
    assert agent._config_context_length == cc._config_context_length == cc.context_length == 128_000
    assert agent_context_marker(agent) == "pinned"

    # The TUI consumes a settings revision once, even when a fallback is serving it.
    from tui_gateway.session_compression import _apply_live_compression_config
    assert bind_route_entry(agent, entry, entry["provider"], entry["model"])
    _apply_live_compression_config(agent, {"model": {"default": "gpt-4.1", "context_length": 300_000}})
    assert cc._config_context_length is None
    assert restore_primary_runtime(agent)
    assert agent._config_context_length == cc._config_context_length == cc.context_length == 300_000


def _make_tool_defs(*names: str) -> list:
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


def _make_agent(
    fallback_model=None,
    provider="custom",
    base_url="https://my-llm.example.com/v1",
    request_overrides=None,
):
    """Create a minimal AIAgent with optional fallback config."""
    with (
        patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs("web_search")),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        # Unit tests must not probe live endpoints. The compressor resolves
        # context length lazily via a real network call against base_url; for
        # reachable hosts (the nous portal case) the endpoint's answer for the
        # empty test model (32K) trips agent_init's 64K floor and fails the
        # test on network behavior, not code under test.
        patch(
            "agent.compaction.context_compressor.get_model_context_length",
            return_value=200_000,
        ),
        patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()),
    ):
        agent = AIAgent(
            api_key="test-key-12345678",
            base_url=base_url,
            provider=provider,
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            fallback_model=fallback_model,
            request_overrides=dict(request_overrides or {}),
        )
        agent.client = MagicMock()
        return agent


def _mock_resolve(base_url="https://openrouter.ai/api/v1", api_key="fallback-key-1234"):
    """Helper to create a mock client for resolve_provider_client."""
    mock_client = MagicMock()
    mock_client.api_key = api_key
    mock_client.base_url = base_url
    return mock_client


# =============================================================================
# _primary_runtime snapshot
# =============================================================================


# =============================================================================
# _restore_primary_runtime()
# =============================================================================

class TestRestorePrimaryRuntime:
    def test_prefers_reopened_fallback_while_primary_is_still_limited(self, monkeypatch):
        now = 1000.0
        monkeypatch.setattr("hermes_time.deadline_clock", lambda: now)
        monkeypatch.setattr("agent.chat_completion_helpers.time.time", lambda: now)

        earlier = {"provider": "openrouter", "model": "earlier"}
        later = {"provider": "deepseek", "model": "later"}
        pools = {"openrouter": SimpleNamespace(
            provider="openrouter",
            has_credentials=lambda: True, has_available=lambda **_: now >= 1010,
            next_available_at=lambda **_: 1010,
        )}
        monkeypatch.setattr("agent.credential_pool.load_pool", lambda provider: pools.get(provider))
        agent = _make_agent(fallback_model=[earlier, later])
        agent._fallback_index = 1  # start on C after B was unavailable
        emitted = []
        agent._emit_status_kind = lambda kind, text, **kw: emitted.append(str(text))
        monkeypatch.setattr("agent.model_metadata.get_model_context_length", lambda *a, **kw: 200_000)
        with patch("agent.auxiliary_client.resolve_provider_client", side_effect=lambda provider, **_: (
            _mock_resolve(base_url=f"https://{provider}.example/v1"), None,
        )):
            assert agent._try_activate_fallback() is True
            assert agent.model == "later"
            emitted.clear()
            agent._rate_limited_until = 1050
            assert agent._restore_primary_runtime() is False
            assert agent.model == "later"
            assert emitted == []
            now = 1010
            assert agent._restore_primary_runtime() is False
            assert agent.model == "earlier"
            assert agent._fallback_index == 1  # a failed B may still fall forward to C
            assert agent._rate_limited_until == 1050
            assert len(emitted) == 1
            assert "earlier" in emitted[0] and "later" in emitted[0]

    def test_exhaustion_guard_blocks_turn_start_promotion_until_expired(self, monkeypatch):
        from agent.fallback_cooldown import _FALLBACK_EXHAUSTED_COOLDOWN_S

        now = 1000.0
        monkeypatch.setattr("hermes_time.deadline_clock", lambda: now)
        monkeypatch.setattr("agent.chat_completion_helpers.time.time", lambda: now)

        earlier = {"provider": "openrouter", "model": "earlier"}
        later = {"provider": "deepseek", "model": "later"}
        agent = _make_agent(fallback_model=[earlier, later])
        monkeypatch.setattr("agent.model_metadata.get_model_context_length", lambda *a, **kw: 200_000)
        with patch("agent.auxiliary_client.resolve_provider_client", side_effect=lambda provider, **_: (
            _mock_resolve(base_url=f"https://{provider}.example/v1"), None,
        )):
            assert agent._try_activate_fallback() is True  # -> earlier
            assert agent._try_activate_fallback() is True  # -> later
            # Non-rate-limit exhaustion arms the short 5s replay guard.
            assert agent._try_activate_fallback() is False
            assert agent._fallback_index == 2
            assert agent._fallback_exhausted_until == now + _FALLBACK_EXHAUSTED_COOLDOWN_S
            # Also keep a longer primary rate-limit cooldown active to prove promotion resumes
            # once the short guard expires even while the primary remains rate-limited.
            agent._rate_limited_until = now + 120.0

            # Inside the 5s exhaustion guard: do NOT replay earlier fallbacks or reset index.
            assert agent._restore_primary_runtime() is False
            assert agent.model == "later"
            assert agent._fallback_index == 2

            # Once the 5s guard expires, primary is still rate-limited, so earlier fallback promotes.
            now += _FALLBACK_EXHAUSTED_COOLDOWN_S
            assert agent._restore_primary_runtime() is False
            assert agent.model == "earlier"
            assert agent._fallback_index == 1

    def test_reasoning_replay_verdict_does_not_follow_the_session_to_another_route(self):
        """#61552: a replay kill switch tripped on one route must not disable replay on the next."""
        agent = _make_agent(fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"})
        tripped = (False, True)

        def verdict():
            return agent._codex_reasoning_replay_enabled, agent._codex_reasoning_replay_rejected

        agent._codex_reasoning_replay_enabled, agent._codex_reasoning_replay_rejected = tripped
        with patch("agent.auxiliary_client.resolve_provider_client", return_value=(_mock_resolve(), None)):
            assert agent._try_activate_fallback() is True
        assert verdict() == (True, False)

        # The fallback never tripped; restoring the primary brings back the verdict it earned.
        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            assert agent._restore_primary_runtime() is True
        assert verdict() == tripped

    def test_rejection_verdicts_stay_with_the_route_that_earned_them(self):
        """A rejection learned on one route must not shape the fallback
        route's requests, and the primary gets its own verdicts back (not the fallback's) on restore."""
        from agent.route_verdicts import ROUTE_REJECTION_FIELDS

        agent = _make_agent(fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"})
        primary = {name: i % 2 == 0 for i, name in enumerate(ROUTE_REJECTION_FIELDS)}
        for name, value in primary.items():
            setattr(agent, name, value)

        with patch("agent.auxiliary_client.resolve_provider_client", return_value=(_mock_resolve(), None)):
            assert agent._try_activate_fallback() is True
        assert {name: getattr(agent, name) for name in ROUTE_REJECTION_FIELDS} == dict.fromkeys(ROUTE_REJECTION_FIELDS, False)

        for name in ROUTE_REJECTION_FIELDS:
            setattr(agent, name, not primary[name])
        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            assert agent._restore_primary_runtime() is True
        assert {name: getattr(agent, name) for name in ROUTE_REJECTION_FIELDS} == primary


    def test_does_not_label_temporary_model_restore_as_fallback_recovery(self):
        """`/model --once` reuses restore with no provider fallback lifecycle."""
        agent = _make_agent()
        agent.model = "temporary-model"
        agent.provider = "openrouter"
        agent._fallback_activated = True
        emitted = []
        agent._emit_status = emitted.append

        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            assert agent._restore_primary_runtime() is True

        # The runtime change re-probes compression feasibility (a diagnostic, not a restore label).
        assert [m for m in emitted if "restored" in str(m).lower() or "fallback" in str(m).lower()] == []

    def test_restore_retry_preserves_fallback_identity_after_partial_failure(self):
        agent = _make_agent(
            fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"},
        )
        agent.model = "primary-model"
        agent._primary_runtime["model"] = "primary-model"
        mock_client = _mock_resolve()
        with patch(
            "agent.auxiliary_client.resolve_provider_client",
            return_value=(mock_client, None),
        ):
            assert agent._try_activate_fallback() is True

        emitted = []
        agent._emit_status = emitted.append
        with (
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
            patch.object(
                agent.context_compressor,
                "update_model",
                side_effect=[RuntimeError("transient restore failure"), None],
            ),
        ):
            assert agent._restore_primary_runtime() is False
            assert agent._restore_primary_runtime() is True

        # Binding alone cannot prove recovery. A successful response confirms it once.
        assert emitted == []
        from agent.fallback_cooldown import confirm_primary_recovery
        confirm_primary_recovery(agent)
        confirm_primary_recovery(agent)
        assert len(emitted) == 1
        assert "primary-model" in emitted[0]
        assert "anthropic/claude-sonnet-4" in emitted[0]


    def test_restores_compressor_state(self):
        agent = _make_agent(
            fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"},
        )
        original_ctx_len = agent.context_compressor.context_length
        original_threshold = agent.context_compressor.threshold_tokens

        # Simulate fallback modifying compressor
        mock_client = _mock_resolve()
        with patch("agent.auxiliary_client.resolve_provider_client", return_value=(mock_client, None)):
            agent._try_activate_fallback()

        # Manually simulate compressor being changed (as _try_activate_fallback does)
        agent.context_compressor.context_length = 32000
        agent.context_compressor.threshold_tokens = 25600

        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            agent._restore_primary_runtime()

        assert agent.context_compressor.context_length == original_ctx_len
        assert agent.context_compressor.threshold_tokens == original_threshold

    def test_restores_prompt_caching_flag(self):
        agent = _make_agent()
        original_caching = agent._use_prompt_caching

        # Simulate fallback changing the caching flag
        agent._fallback_activated = True
        agent._use_prompt_caching = not original_caching

        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            agent._restore_primary_runtime()

        assert agent._use_prompt_caching == original_caching

    def test_restores_request_overrides(self):
        original_overrides = {"extra_body": {"reasoning": {"effort": "medium"}}}
        agent = _make_agent(request_overrides=original_overrides)
        agent._fallback_activated = True
        agent.request_overrides = {"extra_body": {"fallback_only": True}}

        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            result = agent._restore_primary_runtime()

        assert result is True
        assert agent.request_overrides == original_overrides
        assert agent.request_overrides is not agent._primary_runtime["request_overrides"]

    def test_restore_skips_cross_provider_pool_entry(self):
        """Restore must not swap in a fallback provider credential for the primary runtime."""

        class _Entry:
            provider = "openrouter"
            id = "fallback-entry"
            label = "fallback"
            runtime_api_key = "fallback-key"
            runtime_base_url = "https://openrouter.ai/api/v1"
            access_token = "fallback-key"

        class _Pool:
            provider = "openrouter"

            def has_available(self, **_kwargs):
                return True

            def select(self, **_kwargs):
                return _Entry()

        agent = _make_agent(
            provider="custom",
            base_url="https://primary.example.com/v1",
            fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"},
        )
        original_base_url = agent.base_url
        mock_client = _mock_resolve()
        with patch("agent.auxiliary_client.resolve_provider_client", return_value=(mock_client, None)):
            agent._try_activate_fallback()
        agent._credential_pool = _Pool()
        agent._swap_credential = MagicMock()

        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            result = agent._restore_primary_runtime()

        assert result is True
        assert agent.provider == "custom"
        assert agent.base_url == original_base_url
        agent._swap_credential.assert_not_called()

    def test_restore_keeps_primary_base_url_when_fallback_pool_attached(self):
        """Issue #56885: plain-provider primary must not inherit a fallback
        provider's base_url via the restore-path pool reselect.

        Repro: primary is openai-api/gpt-5.5, a transient failure falls back to
        deepseek and attaches deepseek's credential pool. On the next turn the
        restore reselect must NOT swap in the deepseek entry — otherwise the
        request goes out as model=gpt-5.5 to base_url=api.deepseek.com → 404.
        """

        class _DeepseekEntry:
            provider = "deepseek"
            id = "dsk-1"
            label = "deepseek-key"
            runtime_api_key = "sk-deepseek-xxx"
            runtime_base_url = "https://api.deepseek.com/v1"
            base_url = "https://api.deepseek.com/v1"
            access_token = "sk-deepseek-xxx"

        class _DeepseekPool:
            provider = "deepseek"

            def has_available(self, **_kwargs):
                return True

            def select(self, **_kwargs):
                return _DeepseekEntry()

        agent = _make_agent(
            provider="openai-api",
            base_url="https://api.openai.com/v1",
            fallback_model={"provider": "deepseek", "model": "deepseek-v4-flash"},
        )
        primary_base_url = agent.base_url
        primary_provider = agent.provider
        mock_client = _mock_resolve(base_url="https://api.deepseek.com/v1")
        with patch(
            "agent.auxiliary_client.resolve_provider_client",
            return_value=(mock_client, None),
        ):
            agent._try_activate_fallback()
        # Fallback attached deepseek's pool; simulate it surviving into the next turn.
        agent._credential_pool = _DeepseekPool()
        agent._swap_credential = MagicMock()

        primary_pool = MagicMock()
        primary_pool.provider = primary_provider
        primary_pool.has_available.return_value = False
        with (
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
            patch("agent.credential_pool.load_pool", return_value=primary_pool) as load_pool,
        ):
            result = agent._restore_primary_runtime()

        assert result is True
        assert agent.provider == primary_provider
        assert agent.base_url == primary_base_url
        assert "deepseek" not in str(agent.base_url)
        assert agent._credential_pool is primary_pool
        load_pool.assert_called_once_with(primary_provider)
        agent._swap_credential.assert_not_called()

    def test_restore_clears_fallback_pool_when_primary_pool_reload_fails(self):
        """A fallback pool must never remain attached to the restored primary."""
        agent = _make_agent(
            provider="openai-api",
            base_url="https://api.openai.com/v1",
        )
        agent._fallback_activated = True
        fallback_pool = MagicMock()
        fallback_pool.provider = "deepseek"
        agent._credential_pool = fallback_pool

        with (
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
            patch(
                "agent.credential_pool.load_pool",
                side_effect=RuntimeError("auth store unavailable"),
            ),
        ):
            result = agent._restore_primary_runtime()

        assert result is True
        assert agent.provider == "openai-api"
        assert agent._credential_pool is None

    def test_restore_swaps_matching_custom_pool_entry(self):
        """Custom primary + custom:<name> entry whose base_url resolves to the
        SAME custom key must swap (legitimate same-endpoint rotation)."""

        class _Entry:
            provider = "custom:myllm"
            id = "custom-entry"
            label = "myllm"
            runtime_api_key = "custom-key"
            runtime_base_url = "https://my-llm.example.com/v1"
            access_token = "custom-key"

        class _Pool:
            provider = "custom:myllm"

            def has_available(self, **_kwargs):
                return True

            def select(self, **_kwargs):
                return _Entry()

        agent = _make_agent(provider="custom", base_url="https://my-llm.example.com/v1")
        agent._fallback_activated = True
        agent._credential_pool = _Pool()
        agent._swap_credential = MagicMock()

        with (
            patch(
                "agent.credential_pool.providers.get_custom_provider_pool_key",
                return_value="custom:myllm",
            ),
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
        ):
            result = agent._restore_primary_runtime()

        assert result is True
        agent._swap_credential.assert_called_once()

    def test_restore_reloads_named_custom_pool_by_scoped_key(self):
        class _Entry:
            provider = "custom:gemini-display"
            id = "gemini-key"
            label = "gemini"
            runtime_api_key = "gemini-key"
            access_token = "gemini-key"

        primary_pool = MagicMock()
        primary_pool.provider = "custom:gemini-display"
        primary_pool.has_available.return_value = True
        primary_pool.select.return_value = _Entry()

        fallback_pool = MagicMock()
        fallback_pool.provider = "openrouter"
        config = {
            "custom_providers": [
                {
                    "name": "Legacy Provider",
                    "base_url": "https://legacy.example/v1",
                }
            ],
            "providers": {
                "gemini-no-filter": {
                    "name": "Gemini Display",
                    "api": "https://generativelanguage.googleapis.com/v1beta",
                }
            },
        }
        # The session was built on this config: its snapshot records the entry as the owner.
        with patch("agent.credential_pool.providers._load_config_safe", return_value=config):
            agent = _make_agent(
                provider="custom:gemini-no-filter",
                base_url="https://generativelanguage.googleapis.com/v1beta",
            )
        agent._fallback_activated = True
        agent._credential_pool = fallback_pool
        agent._swap_credential = MagicMock()

        with (
            patch("agent.credential_pool.providers._load_config_safe", return_value=config),
            patch("agent.credential_pool.load_pool", return_value=primary_pool) as load_pool,
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
        ):
            result = agent._restore_primary_runtime()

        assert result is True
        assert agent._credential_pool is primary_pool
        load_pool.assert_called_once_with("gemini-no-filter")
        agent._swap_credential.assert_called_once_with(primary_pool.select.return_value)

    def test_restore_named_custom_pool_wrong_endpoint_fails_closed(self):
        pool = MagicMock()
        pool.provider = "custom:gemini-no-filter"
        agent = _make_agent(
            provider="gemini-no-filter",
            base_url="https://fallback.example/v1",
        )
        agent._fallback_activated = True
        agent._credential_pool = pool
        agent._swap_credential = MagicMock()
        configured = [(
            "gemini-no-filter",
            {
                "name": "Gemini No Filter",
                "provider_key": "gemini-no-filter",
                "base_url": "https://generativelanguage.googleapis.com/v1beta",
            },
        )]

        with (
            patch("agent.credential_pool.providers._iter_custom_providers", return_value=configured),
            patch("agent.credential_pool.load_pool", return_value=None) as load_pool,
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
        ):
            result = agent._restore_primary_runtime()

        assert result is True
        assert agent._credential_pool is None
        load_pool.assert_called_once_with("gemini-no-filter")
        agent._swap_credential.assert_not_called()


# =============================================================================
# _try_recover_primary_transport()
# =============================================================================

def _make_transport_error(error_type="ReadTimeout"):
    """Create an exception whose type().__name__ matches the given name."""
    cls = type(error_type, (Exception,), {})
    return cls("connection timed out")


def _make_wrapped_transport_error(inner_cls, *, timeout=False):
    """Real-SDK-shaped transport error: an OpenAI wrapper whose ``__cause__`` is a real
    httpx error — the chain a dead loopback port actually produces (measured: ECONNREFUSED
    -> ``APIConnectionError`` -> ``httpx.ConnectError`` [Errno 61]; read stall ->
    ``APITimeoutError`` -> ``httpx.ReadTimeout``; closed-no-response ->
    ``APIConnectionError`` -> ``httpx.ReadError``)."""
    import httpx
    from openai import APIConnectionError, APITimeoutError

    request = httpx.Request("POST", "http://127.0.0.1:9/v1/chat/completions")
    inner = inner_cls("transport failed", request=request)
    err = APITimeoutError(request=request) if timeout else APIConnectionError(
        message="Connection error.", request=request)
    err.__cause__ = inner
    return err


def _make_agent_with_pending_fallback():
    agent = _make_agent(
        provider="custom",
        fallback_model={
            "provider": "custom", "model": "fallback-ok",
            "base_url": "http://127.0.0.1:9/v1", "api_key": "fallback-key-1234",
        },
    )
    assert agent._has_pending_fallback(), "precondition: fallback chain must be pending"
    return agent


class TestTryRecoverPrimaryTransport:


    def test_recovery_restores_request_overrides(self):
        original_overrides = {"extra_body": {"reasoning": {"effort": "medium"}}}
        agent = _make_agent(provider="custom", request_overrides=original_overrides)
        error = _make_transport_error("ReadTimeout")
        agent.request_overrides = {"extra_body": {"fallback_only": True}}

        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()), \
             patch("time.sleep"):
            result = agent._try_recover_primary_transport(
                error, retry_count=3, max_retries=3,
            )

        assert result is True
        assert agent.request_overrides == original_overrides
        assert agent.request_overrides is not agent._primary_runtime["request_overrides"]


    def test_skipped_when_already_on_fallback(self):
        agent = _make_agent(provider="custom")
        agent._fallback_activated = True
        error = _make_transport_error("ReadTimeout")

        result = agent._try_recover_primary_transport(
            error, retry_count=3, max_retries=3,
        )
        assert result is False


    def test_allowed_for_nous_anthropic_messages(self):
        """Portal Claude holds a local Anthropic SDK client — rebuild it."""
        agent = _make_agent(
            provider="nous",
            base_url="https://inference-api.nousresearch.com/v1",
        )
        agent.api_mode = "anthropic_messages"
        agent.model = "anthropic/claude-opus-4.8"
        agent._primary_runtime.update({
            "api_mode": "anthropic_messages",
            "model": "anthropic/claude-opus-4.8",
            "provider": "nous",
            "anthropic_api_key": "portal-jwt",
            "anthropic_base_url": "https://inference-api.nousresearch.com/v1",
            "is_anthropic_oauth": False,
        })
        error = _make_transport_error("ReadTimeout")
        rebuilt = MagicMock(name="anthropic-client")

        with (
            patch(
                "agent.anthropic_adapter.build_anthropic_client",
                return_value=rebuilt,
            ),
            patch("time.sleep"),
        ):
            result = agent._try_recover_primary_transport(
                error, retry_count=3, max_retries=3,
            )

        assert result is True
        assert agent._anthropic_client is rebuilt


    def test_survives_rebuild_failure(self):
        """If client rebuild fails, returns False gracefully."""
        agent = _make_agent(provider="custom")
        error = _make_transport_error("ReadTimeout")

        with patch("agent.process_bootstrap.OpenAI", side_effect=Exception("socket error")), \
             patch("time.sleep"):
            result = agent._try_recover_primary_transport(
                error, retry_count=3, max_retries=3,
            )

        assert result is False

    def test_recovery_after_a_pool_rotation_keeps_the_live_key(self):
        """A rotation since the snapshot moved the primary to key B; the rebuild must not send key A."""
        from agent.credential_pool import AUTH_TYPE_API_KEY, CredentialPool, PooledCredential
        base_url = "https://api.deepseek.com/v1"
        rows = [{"id": n, "label": n, "auth_type": AUTH_TYPE_API_KEY, "source": "manual", "priority": i,
                 "access_token": f"sk-{n}-0123456789", "base_url": base_url} for i, n in enumerate(("a", "b"))]
        pool = CredentialPool("deepseek", [PooledCredential.from_dict("deepseek", r) for r in rows])
        agent = _make_agent(provider="deepseek", base_url=base_url)
        agent._primary_runtime["api_key"] = agent._client_kwargs["api_key"] = agent.api_key = "sk-a-0123456789"
        agent._primary_runtime["client_kwargs"]["api_key"] = "sk-a-0123456789"
        agent._credential_pool = pool
        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()) as built, patch("time.sleep"):
            assert agent._swap_credential(pool.entries()[1]) is True  # what recover_with_credential_pool does
            assert agent._try_recover_primary_transport(_make_transport_error(), retry_count=3, max_retries=3)
        assert built.call_args.kwargs["api_key"] == "sk-b-0123456789"
        assert (agent.api_key, agent._credential_pool_entry_id) == ("sk-b-0123456789", "b")

    def test_recovery_keeps_the_live_key_after_the_custom_entry_is_edited(self):
        """The pool is matched to the owner the snapshot saved, so moving the entry's URL in config
        after the rotation must not send the rotated-out key A again."""
        from agent.credential_pool import AUTH_TYPE_API_KEY, CredentialPool, PooledCredential
        base_url = "https://my-llm.example.com/v1"
        rows = [{"id": n, "label": n, "auth_type": AUTH_TYPE_API_KEY, "source": "manual", "priority": i,
                 "access_token": f"sk-{n}-0123456789", "base_url": base_url} for i, n in enumerate(("a", "b"))]
        pool = CredentialPool("myllm", [PooledCredential.from_dict("myllm", r) for r in rows])
        built_on = {"providers": {"myllm": {"name": "myllm", "base_url": base_url}}}
        edited = {"providers": {"myllm": {"name": "myllm", "base_url": "https://moved.example.com/v1"}}}
        with patch("agent.credential_pool.providers._load_config_safe", return_value=built_on):
            agent = _make_agent(provider="custom", base_url=base_url)
        assert agent._primary_runtime["custom_entry"]["name"] == "myllm"
        agent._primary_runtime["api_key"] = agent._client_kwargs["api_key"] = agent.api_key = "sk-a-0123456789"
        agent._primary_runtime["client_kwargs"]["api_key"] = "sk-a-0123456789"
        agent._credential_pool = pool
        with (patch("agent.credential_pool.providers._load_config_safe", return_value=edited),
              patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()) as built, patch("time.sleep")):
            assert agent._swap_credential(pool.entries()[1]) is True
            assert agent._try_recover_primary_transport(_make_transport_error(), retry_count=3, max_retries=3)
        assert built.call_args.kwargs["api_key"] == "sk-b-0123456789"
        assert (agent.api_key, agent._credential_pool_entry_id) == ("sk-b-0123456789", "b")


    @pytest.mark.parametrize("inner,pending,rebuild", [
        ("ConnectError", True, False), ("ConnectTimeout", True, False),  # socket never opened: chain first
        ("ReadError", True, True), ("ReadTimeout", True, True),  # same SDK wrapper, stale pool: rebuild
        ("ConnectError", False, True),  # nothing to fall back to: the rebuild is the only recovery
    ])
    def test_rebuild_before_fallback_only_when_the_socket_opened_or_no_chain(self, inner, pending, rebuild):
        """#165075: a connect failure with a fallback pending skips the rebuild + 3-8 s sleep."""
        import httpx
        from agent.turn_api_error import rebuild_primary_before_fallback

        agent = _make_agent_with_pending_fallback() if pending else _make_agent(provider="custom")
        error = _make_wrapped_transport_error(getattr(httpx, inner), timeout=inner.endswith("Timeout"))
        assert rebuild_primary_before_fallback(agent, error) is rebuild

    @pytest.mark.parametrize("fallback_activates,rebuilt,action", [(True, 0, "break"), (False, 1, "continue")])
    def test_deferred_rebuild_still_runs_when_no_fallback_activates(self, fallback_activates, rebuilt, action):
        """A connect failure defers the rebuild to the pending chain, but when every entry is skipped
        (credentials cooling down) the primary's one rebuild-and-retry is still owed."""
        import httpx
        from types import SimpleNamespace
        from agent.error_classifier import ClassifiedError, FailoverReason
        from agent.turn_api_error import settle_unrecovered_error

        calls = []
        agent = MagicMock(log_prefix="", _fallback_index=0, _fallback_activated=False)
        agent._has_pending_fallback.return_value = True
        agent._try_activate_fallback.return_value = fallback_activates
        agent._try_recover_primary_transport.side_effect = lambda *a, **k: calls.append(1) or True
        retry = SimpleNamespace(primary_recovery_attempted=False, has_retried_429=False,
                                restart_with_redirected_messages=False)
        classified = ClassifiedError(reason=FailoverReason.timeout, retryable=True)
        with patch("agent.conversation_loop._arm_fallback_restart", lambda agent, retry: None), \
                patch("agent.turn_recovery_autorecover.auto_recover_after_exhaustion", lambda *a, **k: None), \
                patch("agent.turn_api_error.settle_delivered_partial", lambda *a, **k: False), \
                patch("agent.turn_api_error.max_retries_exhausted_result", lambda *a, **k: {"terminal": True}):
            verdict = settle_unrecovered_error(
                agent, api_error=_make_wrapped_transport_error(httpx.ConnectError), classified=classified,
                _retry=retry, status_code=None, error_msg="Connection error.", is_context_length_error=False,
                is_rate_limited=False, _is_zai_coding_overload=False, _provider="custom", _base="http://127.0.0.1:9/v1",
                _model="m", messages=[], api_messages=[], api_kwargs={}, active_system_prompt="",
                conversation_history=None, approx_tokens=10, retry_count=3, max_retries=3, compression_attempts=0,
                api_call_count=1,
            )
        assert (len(calls), verdict.action) == (rebuilt, action)

    def test_failed_fallback_install_leaves_the_primary_rebuild_owed(self):
        """A fallback whose client install raises must not stay marked active: the turn is still on
        the primary route, and the deferred rebuild (which skips an active fallback) is still owed."""
        import httpx

        agent = _make_agent_with_pending_fallback()
        agent.api_key = agent._client_kwargs["api_key"] = "rotated-pool-key-9876"  # a pool rotation since startup
        primary = (agent.provider, agent.model, agent.base_url, agent.api_key)
        with patch("agent.auxiliary_client.resolve_provider_client",
                   return_value=(_mock_resolve(base_url="http://127.0.0.1:9/v1"), None)), \
                patch("agent.client_lifecycle._swap_fallback_clients", side_effect=RuntimeError("install failed")):
            assert agent._try_activate_fallback() is False
        assert agent._fallback_activated is False
        assert (agent.provider, agent.model, agent.base_url, agent.api_key) == primary
        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()), patch("time.sleep"):
            assert agent._try_recover_primary_transport(
                _make_wrapped_transport_error(httpx.ConnectError), retry_count=3, max_retries=3) is True


# =============================================================================
# Integration: restore_primary_runtime called from run_conversation
# =============================================================================

class TestRestoreInRunConversation:
    """Verify the hook in run_conversation() calls _restore_primary_runtime."""


    def test_full_cycle_fallback_then_restore(self):
        """Simulate: turn 1 activates fallback, turn 2 restores primary."""
        agent = _make_agent(
            fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"},
            provider="custom",
        )

        # Turn 1: activate fallback
        mock_client = _mock_resolve()
        with patch("agent.auxiliary_client.resolve_provider_client", return_value=(mock_client, None)):
            assert agent._try_activate_fallback() is True

        assert agent._fallback_activated is True
        assert agent.model == "anthropic/claude-sonnet-4"
        assert agent.provider == "openrouter"
        assert agent._fallback_index == 1

        # Turn 2: restore primary
        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            assert agent._restore_primary_runtime() is True

        assert agent._fallback_activated is False
        assert agent._fallback_index == 0
        assert agent.provider == "custom"
        assert agent.base_url == "https://my-llm.example.com/v1"


# =============================================================================
# Rate-limit cooldown gate
# =============================================================================

class TestRateLimitCooldown:
    """Verify _restore_primary_runtime() respects the 60s rate-limit cooldown."""

    def test_restore_blocked_during_cooldown(self):
        """While _rate_limited_until is in the future, restore returns False."""
        agent = _make_agent(
            fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"},
        )
        mock_client = _mock_resolve()
        with patch("agent.auxiliary_client.resolve_provider_client", return_value=(mock_client, None)):
            agent._try_activate_fallback()

        assert agent._fallback_activated is True

        # Manually set cooldown well into the future
        agent._rate_limited_until = deadline_clock() + 60

        result = agent._restore_primary_runtime()
        assert result is False
        assert agent._fallback_activated is True  # still on fallback


    def test_cooldown_set_on_rate_limit_reason(self):
        """_try_activate_fallback with rate_limit reason sets _rate_limited_until."""
        from agent.error_classifier import FailoverReason
        agent = _make_agent(
            fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"},
        )
        before = time.monotonic()
        mock_client = _mock_resolve()
        with patch("agent.auxiliary_client.resolve_provider_client", return_value=(mock_client, None)):
            agent._try_activate_fallback(reason=FailoverReason.rate_limit)

        assert hasattr(agent, "_rate_limited_until")
        assert agent._rate_limited_until > before + 50  # ~60s from now

    def test_cooldown_not_set_when_already_on_fallback(self):
        """Chain-switching while already on fallback must not reset cooldown."""
        from agent.error_classifier import FailoverReason
        agent = _make_agent(
            fallback_model=[
                {"provider": "openrouter", "model": "model-a"},
                {"provider": "anthropic", "model": "model-b"},
            ],
        )
        mock_client = _mock_resolve()
        with patch("agent.auxiliary_client.resolve_provider_client", return_value=(mock_client, None)):
            # First call: leaving primary → cooldown should be set
            agent._try_activate_fallback(reason=FailoverReason.rate_limit)
            first_cooldown = getattr(agent, "_rate_limited_until", 0)

            # Second call: already on fallback (provider != primary) → cooldown must not advance
            agent._try_activate_fallback(reason=FailoverReason.rate_limit)
            second_cooldown = getattr(agent, "_rate_limited_until", 0)

        # second call should not have extended the cooldown
        assert second_cooldown == first_cooldown


# =============================================================================
# request_overrides travels through the switch_model snapshot (#75091 seam)
# =============================================================================


class TestSwitchModelRequestOverridesSnapshot:
    """switch_model rebuilds _primary_runtime; it must carry request_overrides
    so a post-switch transport recovery or fallback restore reinstates the
    switched-to identity's overrides, not a stale or empty set."""

    def _switch(self, agent, **kwargs):
        from agent.agent_runtime_helpers import switch_model

        with (
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
            patch(
                "agent.model_metadata.get_model_context_length",
                return_value=128_000,
            ),
        ):
            switch_model(
                agent,
                new_model=kwargs.get("new_model", "gpt-4o"),
                new_provider=kwargs.get("new_provider", "openai"),
                base_url=kwargs.get("base_url", "https://api.openai.com/v1"),
                api_key=kwargs.get("api_key", "sk-test-1234567890"),
            )


    def test_switch_then_recover_restores_current_overrides(self):
        """After /model switch, a transport recovery must reinstate the
        overrides that were live at switch time — not drop them."""
        overrides = {"extra_body": {"reasoning": {"effort": "high"}}}
        agent = _make_agent(provider="custom", request_overrides=overrides)
        self._switch(
            agent,
            new_model="local-model",
            new_provider="custom",
            base_url="https://my-llm.example.com/v1",
        )
        # A fallback activation mid-turn clobbers the live overrides…
        agent.request_overrides = {"extra_body": {"fallback_only": True}}
        error = _make_transport_error("ReadTimeout")
        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()), \
             patch("time.sleep"):
            result = agent._try_recover_primary_transport(
                error, retry_count=3, max_retries=3,
            )
        assert result is True
        # …and recovery restores the switch-time snapshot.
        assert agent.request_overrides == overrides

    def test_switch_then_restore_restores_current_overrides(self):
        overrides = {"extra_body": {"reasoning": {"effort": "high"}}}
        agent = _make_agent(provider="custom", request_overrides=overrides)
        self._switch(
            agent,
            new_model="local-model",
            new_provider="custom",
            base_url="https://my-llm.example.com/v1",
        )
        agent._fallback_activated = True
        agent.request_overrides = {"extra_body": {"fallback_only": True}}
        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            result = agent._restore_primary_runtime()
        assert result is True
        assert agent.request_overrides == overrides
