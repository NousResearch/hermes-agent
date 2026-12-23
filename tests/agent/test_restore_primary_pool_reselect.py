# Copyright 2025 Nous Research (Licensed under the Apache License, Version 2.0)
"""Test that _restore_primary_runtime re-selects from the credential pool
instead of using a stale snapshot key.

Bug: when a credential pool entry is revoked/marked-exhausted during a turn,
_restore_primary_runtime restores the original (now-stale) api_key from the
construction-time snapshot. The next turn immediately hits the same error,
exhausting remaining entries and falling through to cross-provider fallback.
"""

import time
from unittest.mock import MagicMock


from agent.credential_pool import (
    AUTH_TYPE_OAUTH,
    PooledCredential,
)


def _make_entry(
    label: str,
    access_token: str,
    *,
    source: str = "device_code",
    priority: int = 0,
    last_status: str | None = None,
    last_status_at: float | None = None,
) -> dict:
    return {
        "id": label,
        "label": label,
        "provider": "openai-codex",
        "auth_type": AUTH_TYPE_OAUTH,
        "source": source,
        "priority": priority,
        "access_token": access_token,
        "refresh_token": f"rt-{label}",
        "base_url": "https://chatgpt.com/backend-api/codex",
        "last_status": last_status,
        "last_status_at": last_status_at,
    }


def _build_mock_pool(entries: list[dict], *, strategy: str = "round_robin"):
    """Build a mock CredentialPool with the given entries."""
    from agent.credential_pool import CredentialPool

    pool = CredentialPool(
        provider="openai-codex",
        entries=[PooledCredential.from_dict("openai-codex", e) for e in entries],
    )
    pool._strategy = strategy
    return pool


class TestRestorePrimaryPoolReselect:
    """_restore_primary_runtime should re-select from the credential pool."""

    def _make_agent(self, pool):
        """Create a minimal AIAgent with the given credential pool."""
        from run_agent import AIAgent

        agent = AIAgent.__new__(AIAgent)
        agent.model = "gpt-5.5"
        agent.provider = "openai-codex"
        agent.base_url = "https://chatgpt.com/backend-api/codex"
        agent.api_mode = "codex_responses"
        agent.api_key = "original-key-entry-1"
        agent._client_kwargs = {
            "api_key": "original-key-entry-1",
            "base_url": "https://chatgpt.com/backend-api/codex",
        }
        agent._credential_pool = pool
        agent._fallback_activated = True
        agent._fallback_index = 1
        agent._rate_limited_until = 0
        agent._use_prompt_caching = False
        agent._use_native_cache_layout = False
        agent.context_compressor = MagicMock()
        agent.context_compressor.update_model = MagicMock()

        # Snapshot the original state
        agent._primary_runtime = {
            "model": "gpt-5.5",
            "provider": "openai-codex",
            "base_url": "https://chatgpt.com/backend-api/codex",
            "api_mode": "codex_responses",
            "api_key": "original-key-entry-1",
            "credential_pool_entry_id": "entry-1",
            "client_kwargs": {
                "api_key": "original-key-entry-1",
                "base_url": "https://chatgpt.com/backend-api/codex",
            },
            "use_prompt_caching": False,
            "use_native_cache_layout": False,
            "compressor_model": "gpt-5.5",
            "compressor_base_url": "https://chatgpt.com/backend-api/codex",
            "compressor_api_key": "original-key-entry-1",
            "compressor_provider": "openai-codex",
            "compressor_context_length": 128000,
            "compressor_threshold_tokens": 0.8,
        }

        # Mock client creation methods
        agent._create_openai_client = MagicMock(return_value=MagicMock())
        agent._apply_client_headers_for_base_url = MagicMock()
        agent._replace_primary_openai_client = MagicMock(return_value=True)

        return agent


    def test_restore_uses_freshest_available_entry(self):
        """When multiple entries are available, restore should select the pool's best pick."""
        entries = [
            _make_entry("entry-1", "key-1", priority=0,
                         last_status="exhausted", last_status_at=time.time() + 3600),
            _make_entry("entry-2", "key-2", priority=1),
            _make_entry("entry-3", "key-3", priority=2),
        ]
        pool = _build_mock_pool(entries)

        agent = self._make_agent(pool)
        result = agent._restore_primary_runtime()

        assert result is True
        # entry-1 is exhausted, so pool should select entry-2
        assert agent.api_key == "key-2"
        assert agent._client_kwargs["api_key"] == "key-2"





    @staticmethod
    def _on_fallback(agent):
        """Put the agent on a fallback route, as a turn that fell back leaves it."""
        agent.model = "fallback-model"
        agent.provider = "openrouter"
        agent.base_url = "https://openrouter.ai/api/v1"
        agent.api_key = "fallback-key"
        agent._client_kwargs = {"api_key": "fallback-key", "base_url": "https://openrouter.ai/api/v1"}

    @staticmethod
    def _built_clients(agent) -> list[tuple[str, str]]:
        """(api_key, base_url) of every OpenAI client the agent built."""
        calls = agent._create_openai_client.call_args_list + agent._replace_primary_openai_client.call_args_list
        return [(c.args[0]["api_key"], c.args[0]["base_url"]) for c in calls if c.args and isinstance(c.args[0], dict)]

    def test_restore_skips_entries_for_another_endpoint(self):
        """The pool's preferred entry serves another host: restore picks the entry for the
        primary's endpoint, and the other entry's key is never sent anywhere."""
        other_url = "https://custom-endpoint.example.com/v1"
        entries = [
            {**_make_entry("entry-other", "key-other", priority=0), "base_url": other_url},
            _make_entry("entry-primary", "key-primary", priority=1),
        ]
        agent = self._make_agent(_build_mock_pool(entries, strategy="fill_first"))
        self._on_fallback(agent)

        assert agent._restore_primary_runtime() is True

        assert agent.base_url == "https://chatgpt.com/backend-api/codex"
        assert agent.api_key == "key-primary"
        assert agent._client_kwargs["base_url"] == "https://chatgpt.com/backend-api/codex"
        assert agent._credential_pool_entry_id == "entry-primary"
        assert all(key != "key-other" and "custom-endpoint" not in url for key, url in self._built_clients(agent))

    def test_restore_keeps_snapshot_key_when_no_entry_serves_the_endpoint(self):
        """Only an entry for another host is available: restore stays on the snapshot's
        endpoint and key instead of moving the session to that host."""
        entries = [
            {**_make_entry("entry-1", "key-1", priority=0), "base_url": "https://custom-endpoint.example.com/v1"},
        ]
        agent = self._make_agent(_build_mock_pool(entries))
        self._on_fallback(agent)

        assert agent._restore_primary_runtime() is True

        assert agent.base_url == "https://chatgpt.com/backend-api/codex"
        assert agent.api_key == "original-key-entry-1"
        assert agent._client_kwargs == {
            "api_key": "original-key-entry-1", "base_url": "https://chatgpt.com/backend-api/codex",
        }
        assert all(key != "key-1" and "custom-endpoint" not in url for key, url in self._built_clients(agent))

    def test_restore_waits_while_every_entry_for_the_endpoint_is_rate_limited(self):
        """The entry for the primary endpoint is benched until a known reset and the only available
        entry serves another host: restore stays on the fallback, as with a pool of the benched entry
        alone, instead of reinstalling the benched key."""
        benched = {
            **_make_entry("entry-1", "original-key-entry-1", priority=0),
            "last_status": "exhausted", "last_status_at": time.time(), "last_error_code": 429,
            "last_error_reset_at": time.time() + 3600,
        }
        other = {**_make_entry("entry-other", "key-other", priority=1), "base_url": "https://custom-endpoint.example.com/v1"}
        agent = self._make_agent(_build_mock_pool([benched, other], strategy="fill_first"))
        self._on_fallback(agent)

        assert agent._restore_primary_runtime() is False

        assert (agent.base_url, agent.api_key) == ("https://openrouter.ai/api/v1", "fallback-key")

    def test_restore_waits_while_the_entry_behind_a_configured_url_is_rate_limited(self):
        """The session ran at a configured URL over an entry that records the canonical one, so no entry serves
        the session's URL: the gate still counts that entry and waits for its reset."""
        benched = {
            **_make_entry("entry-1", "original-key-entry-1", priority=0),
            "last_status": "exhausted", "last_status_at": time.time(), "last_error_code": 429,
            "last_error_reset_at": time.time() + 3600,
        }
        agent = self._make_agent(_build_mock_pool([benched]))
        proxy = "https://codex-proxy.example.com/v1"
        agent._primary_runtime = {**agent._primary_runtime, "base_url": proxy,
                                  "client_kwargs": {"api_key": "original-key-entry-1", "base_url": proxy}}
        self._on_fallback(agent)
        agent._codex_reopen_checked_at = time.monotonic()  # the gate alone, not the Codex early-reopen probe

        assert agent._restore_primary_runtime() is False

    def test_restore_stays_on_fallback_when_primary_pool_is_policy_denied(
        self, monkeypatch
    ):
        from agent import account_usage, credential_pool
        from agent.usage_admission import policy

        pool = _build_mock_pool([_make_entry("entry-1", "key-1", priority=0)])
        agent = self._make_agent(pool)
        agent.provider = "openrouter"
        agent.model = "fallback-model"
        agent.base_url = "https://openrouter.ai/api/v1"
        agent.api_key = "fallback-key"
        agent._client_kwargs = {
            "api_key": "fallback-key",
            "base_url": "https://openrouter.ai/api/v1",
        }
        monkeypatch.setattr(
            policy,
            "get_pool_usage_limits",
            lambda provider: {"entry-1": 80.0},
        )
        monkeypatch.setattr(
            account_usage,
            "fetch_account_usage",
            lambda provider, **kwargs: account_usage.AccountUsageSnapshot(
                provider="openai-codex",
                source="test",
                fetched_at=account_usage._utc_now(),
                windows=(
                    account_usage.AccountUsageWindow(
                        label="Weekly",
                        used_percent=80,
                        limit_window_seconds=604_800,
                    ),
                ),
            ),
        )

        result = agent._restore_primary_runtime()

        assert result is False
        assert agent.provider == "openrouter"
        assert agent.api_key == "fallback-key"

    def test_restore_reloads_missing_primary_pool_before_policy_admission(
        self, monkeypatch
    ):
        from agent import account_usage, credential_pool
        from agent.usage_admission import policy

        primary_pool = _build_mock_pool(
            [_make_entry("entry-1", "original-key-entry-1", priority=0)]
        )
        agent = self._make_agent(primary_pool)
        agent.provider = "openrouter"
        agent.model = "fallback-model"
        agent.base_url = "https://openrouter.ai/api/v1"
        agent.api_key = "fallback-key"
        agent._client_kwargs = {
            "api_key": "fallback-key",
            "base_url": "https://openrouter.ai/api/v1",
        }
        # A fallback without its own pool clears the attached primary pool.
        agent._credential_pool = None
        agent._credential_pool_entry_id = None
        load_calls = []
        probe_calls = []
        monkeypatch.setattr(
            credential_pool,
            "load_pool",
            lambda provider: load_calls.append(provider) or primary_pool,
        )
        monkeypatch.setattr(
            policy,
            "get_pool_usage_limits",
            lambda provider: {"entry-1": 80.0},
        )
        monkeypatch.setattr(
            account_usage,
            "fetch_account_usage",
            lambda provider, **kwargs: (
                probe_calls.append((provider, kwargs))
                or account_usage.AccountUsageSnapshot(
                    provider="openai-codex",
                    source="test",
                    fetched_at=account_usage._utc_now(),
                    windows=(
                        account_usage.AccountUsageWindow(
                            label="Weekly",
                            used_percent=80,
                            limit_window_seconds=604_800,
                        ),
                    ),
                )
            ),
        )

        result = agent._restore_primary_runtime()

        assert result is False
        assert agent.provider == "openrouter"
        assert agent.api_key == "fallback-key"
        # main's Codex reopen-early check also loads the pool before the admission gate does
        assert load_calls and set(load_calls) == {"openai-codex"}
        assert len(probe_calls) == 1
