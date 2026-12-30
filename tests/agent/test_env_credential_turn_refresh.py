"""Per-turn adoption of ~/.hermes/.env credential edits (#67821).

A Settings save (desktop ``PUT /api/env``, ``hermes setup``) updates .env and
the saving process's os.environ, but a live session worker keeps the
base_url/api_key captured at agent init until restart — an open chat silently
kept calling the old endpoint (e.g. a local-server key sent to
api.openai.com → opaque 401).

``AIAgent._try_refresh_env_client_credentials`` re-resolves env-sourced
credentials at the start of each conversation turn and rebuilds the client
when the user edited them. It must react only to env *edits*, never to mere
divergence from the agent's current values: credential-pool rotation and
failover legitimately move the session off the env credential, and config
``model.base_url`` has higher precedence than the env override.
"""

import os
import sys
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from run_agent import AIAgent

DEFAULT_BASE = "https://api.openai.com/v1"
LOCAL_BASE = "http://127.0.0.1:39080"


def _make_agent(*, provider="openai-api", base_url=DEFAULT_BASE, api_key="sk-old"):
    agent = object.__new__(AIAgent)
    agent.provider = provider
    agent.requested_provider = provider
    agent.api_mode = "chat_completions"
    agent.base_url = base_url
    agent.api_key = api_key
    agent._client_kwargs = {"base_url": base_url, "api_key": api_key}
    agent._fallback_activated = False
    agent._replace_primary_openai_client = MagicMock(return_value=True)
    agent._reapply_route_client_config = MagicMock()
    return agent


@pytest.fixture
def env(monkeypatch):
    """Dict-driven stand-in for the .env/os.environ resolution chain."""
    values = {}
    import agent.credential_pool as cp

    monkeypatch.setattr(
        cp, "get_env_prefer_dotenv", lambda key: values.get(key, "")
    )
    return values


class TestAdoptsEnvEdits:
    def test_boot_default_adopts_override_on_first_look(self, env):
        """The reported scenario: worker spawned before the user saved the
        override — first turn after the save must switch to the local URL."""
        agent = _make_agent()
        env["OPENAI_API_KEY"] = "sk-old"
        env["OPENAI_BASE_URL"] = LOCAL_BASE

        assert agent._try_refresh_env_client_credentials() is True
        assert agent.base_url == LOCAL_BASE
        assert agent._client_kwargs["base_url"] == LOCAL_BASE
        agent._replace_primary_openai_client.assert_called_once_with(
            reason="env_credential_refresh"
        )

    def test_edit_between_turns_is_adopted(self, env):
        """No-op first turn, then the user saves an override → next turn
        rebuilds the client onto the new endpoint."""
        agent = _make_agent()
        env["OPENAI_API_KEY"] = "sk-old"

        assert agent._try_refresh_env_client_credentials() is False

        env["OPENAI_BASE_URL"] = LOCAL_BASE
        assert agent._try_refresh_env_client_credentials() is True
        assert agent.base_url == LOCAL_BASE

    def test_key_rotation_in_env_is_adopted(self, env):
        agent = _make_agent()
        env["OPENAI_API_KEY"] = "sk-old"

        assert agent._try_refresh_env_client_credentials() is False

        env["OPENAI_API_KEY"] = "sk-new"
        assert agent._try_refresh_env_client_credentials() is True
        assert agent.api_key == "sk-new"
        assert agent._client_kwargs["api_key"] == "sk-new"


class TestLeavesNonEnvStateAlone:
    def test_unchanged_env_is_a_noop(self, env):
        agent = _make_agent()
        env["OPENAI_API_KEY"] = "sk-old"

        assert agent._try_refresh_env_client_credentials() is False
        agent._replace_primary_openai_client.assert_not_called()

    def test_pool_rotation_is_not_stomped(self, env):
        """After the pool rotates the session onto a different key, an
        unchanged env must not flap the session back every turn."""
        agent = _make_agent()
        env["OPENAI_API_KEY"] = "sk-old"
        assert agent._try_refresh_env_client_credentials() is False

        agent.api_key = "sk-rotated-pool-entry"
        assert agent._try_refresh_env_client_credentials() is False
        assert agent.api_key == "sk-rotated-pool-entry"

    def test_first_look_does_not_stomp_rotated_pool_key(self, env):
        """#79156: first look with a pool-rotated key must seed the baseline,
        not rewrite api_key back to the env primary."""
        agent = _make_agent(api_key="sk-backup")
        agent._credential_pool = object()  # any non-None pool binding
        agent._credential_pool_entry_id = "entry-backup"
        env["OPENAI_API_KEY"] = "sk-primary"

        assert agent._try_refresh_env_client_credentials() is False
        assert agent.api_key == "sk-backup"
        assert agent._credential_pool_entry_id == "entry-backup"

    def test_adopted_key_rebinds_pool_entry_id(self, env, monkeypatch):
        """#79156: adopting a new env key must rebind _credential_pool_entry_id
        so the next 429 is attributed to the key that actually ran."""
        agent = _make_agent()
        env["OPENAI_API_KEY"] = "sk-old"
        assert agent._try_refresh_env_client_credentials() is False
        agent._credential_pool_entry_id = "stale-rotated-id"

        called = {}

        def fake_sync(a):
            called["agent"] = a
            a._credential_pool_entry_id = "entry-for-sk-new"

        monkeypatch.setattr(
            "agent.agent_runtime_helpers.sync_credential_pool_entry_id",
            fake_sync,
        )

        env["OPENAI_API_KEY"] = "sk-new"
        assert agent._try_refresh_env_client_credentials() is True
        assert agent.api_key == "sk-new"
        assert called.get("agent") is agent
        assert agent._credential_pool_entry_id == "entry-for-sk-new"

    def test_custom_endpoint_wins_over_env_edit(self, env):
        """A session running on a config/pool custom endpoint (not the
        registry default, not a previously-seen env value) keeps it."""
        agent = _make_agent(base_url="https://my-proxy.corp.example/v1")
        env["OPENAI_API_KEY"] = "sk-old"
        env["OPENAI_BASE_URL"] = LOCAL_BASE

        assert agent._try_refresh_env_client_credentials() is False
        assert agent.base_url == "https://my-proxy.corp.example/v1"

    def test_skipped_while_failed_over(self, env):
        agent = _make_agent()
        agent._fallback_activated = True
        env["OPENAI_API_KEY"] = "sk-old"
        env["OPENAI_BASE_URL"] = LOCAL_BASE

        assert agent._try_refresh_env_client_credentials() is False

    def test_skipped_for_non_api_key_provider(self, env):
        agent = _make_agent(provider="openai-codex")
        assert agent._try_refresh_env_client_credentials() is False

    def test_skipped_for_non_chat_completions_api_mode(self, env):
        agent = _make_agent()
        agent.api_mode = "anthropic_messages"
        assert agent._try_refresh_env_client_credentials() is False

    def test_skipped_when_no_key_resolves(self, env):
        agent = _make_agent()
        env["OPENAI_BASE_URL"] = LOCAL_BASE

        assert agent._try_refresh_env_client_credentials() is False


class TestFailedRebuildRetries:
    def test_failed_rebuild_rolls_back_and_retries_next_turn(self, env):
        """A failed client rebuild must not advance the edit baseline: the
        agent rolls back to the still-live old client's state and the same
        unchanged edit is retried on the next turn."""
        agent = _make_agent()
        env["OPENAI_API_KEY"] = "sk-old"
        assert agent._try_refresh_env_client_credentials() is False

        env["OPENAI_BASE_URL"] = LOCAL_BASE
        agent._replace_primary_openai_client.return_value = False
        assert agent._try_refresh_env_client_credentials() is False
        # Rolled back: agent state still matches the old client.
        assert agent.base_url == DEFAULT_BASE
        assert agent.api_key == "sk-old"
        assert agent._client_kwargs == {"base_url": DEFAULT_BASE, "api_key": "sk-old"}

        agent._replace_primary_openai_client.return_value = True
        assert agent._try_refresh_env_client_credentials() is True
        assert agent.base_url == LOCAL_BASE
        assert agent._client_kwargs["base_url"] == LOCAL_BASE




CUSTOM_BASE = "https://api.longcat.example/openai/v1"


@pytest.fixture
def named_custom_provider(monkeypatch):
    """Register a named custom provider (config `providers.longcat` block)."""
    block = {"name": "longcat", "base_url": CUSTOM_BASE, "key_env": "LONGCAT_API_KEY"}
    import hermes_cli.runtime_provider as rp

    monkeypatch.setattr(
        rp,
        "_get_named_custom_provider",
        lambda requested: block if requested == "longcat" else None,
    )
    return block


class TestNamedCustomProviders:
    """#67935: named custom providers resolve to provider="custom" with no
    PROVIDER_REGISTRY entry — their `key_env` credential must refresh too."""

    def _make_custom_agent(self, *, api_key="no-key-required"):
        agent = _make_agent(provider="custom", base_url=CUSTOM_BASE, api_key=api_key)
        agent.requested_provider = "longcat"
        return agent

    def test_key_added_mid_session_is_adopted(self, env, named_custom_provider):
        """The #67935 repro: long-lived worker spawned before the key_env var
        was written to .env — the first turn after the save must pick it up."""
        agent = self._make_custom_agent()
        env["LONGCAT_API_KEY"] = "lc-fresh"

        assert agent._try_refresh_env_client_credentials() is True
        assert agent.api_key == "lc-fresh"
        assert agent._client_kwargs["api_key"] == "lc-fresh"
        agent._replace_primary_openai_client.assert_called_once_with(
            reason="env_credential_refresh"
        )

    def test_key_rotation_between_turns_is_adopted(self, env, named_custom_provider):
        agent = self._make_custom_agent(api_key="lc-old")
        env["LONGCAT_API_KEY"] = "lc-old"
        assert agent._try_refresh_env_client_credentials() is False

        env["LONGCAT_API_KEY"] = "lc-new"
        assert agent._try_refresh_env_client_credentials() is True
        assert agent.api_key == "lc-new"

    def test_unchanged_env_is_a_noop(self, env, named_custom_provider):
        agent = self._make_custom_agent(api_key="lc-old")
        env["LONGCAT_API_KEY"] = "lc-old"

        assert agent._try_refresh_env_client_credentials() is False
        agent._replace_primary_openai_client.assert_not_called()

    def test_skipped_without_key_env(self, env, named_custom_provider):
        """Inline `api_key` / pool-backed entries have no env-sourced
        credential to watch."""
        named_custom_provider.pop("key_env")
        agent = self._make_custom_agent()
        env["LONGCAT_API_KEY"] = "lc-fresh"

        assert agent._try_refresh_env_client_credentials() is False

    def test_skipped_for_unknown_custom_provider(self, env, named_custom_provider):
        agent = self._make_custom_agent()
        agent.requested_provider = "someone-else"
        env["LONGCAT_API_KEY"] = "lc-fresh"

        assert agent._try_refresh_env_client_credentials() is False


class TestKeepAliveDuringAdoption:
    @pytest.mark.parametrize("resend", [False, True])
    def test_keep_alive_sends_one_consistent_client_and_key(self, env, resend):
        """The prompt-cache keep-alive runs on its own thread: one that starts, or resends after a 401,
        while a new ``.env`` key is being adopted must never pair that key with the client it replaces."""
        from agent.prompt_cache_lifecycle.warmer import PromptCacheWarmer
        agent = _make_agent()
        agent.model, agent.client = "m", "client of sk-old"
        env["OPENAI_API_KEY"] = "sk-old"
        assert agent._try_refresh_env_client_credentials() is False
        run = SimpleNamespace(client=agent.client, billing={
            "provider": agent.provider, "base_url": agent.base_url, "model": "m", "api_key": "sk-old"})
        warmer, sent, adopting, reading = PromptCacheWarmer(agent), [], threading.Event(), threading.Event()

        def send(run, client):
            sent.append((client, run.billing["api_key"]))
            if resend and len(sent) == 1:
                reading.set()
                assert adopting.wait(10)
                raise RuntimeError("401")

        warmer._send_with, warmer._still_admitted = send, lambda run: True
        warmer._renewed_after_401 = lambda exc, issued: True
        keep_alive = threading.Thread(target=warmer._send, args=(run,))

        def replace(**_):
            adopting.set()  # the new key is published, the client is not replaced yet
            if not resend:
                keep_alive.start()
            keep_alive.join(0.5)
            agent.client = "client of sk-new"
            return True

        agent._replace_primary_openai_client = replace
        if resend:
            keep_alive.start()
            assert reading.wait(10)
        env["OPENAI_API_KEY"] = "sk-new"
        assert agent._try_refresh_env_client_credentials() is True
        keep_alive.join(10)
        assert not keep_alive.is_alive()
        assert sent[-1] == ("client of sk-new", "sk-new")


class TestLaunchKeyIsNeverSwapped:
    """#142362: ``hermes chat --api-key`` binds a launch-only key that the
    route resolver prefers over .env every turn — .env is not this session's
    credential source, so neither the first look nor a later edit may swap it."""

    def test_named_custom_provider_keeps_launch_key(self, env, named_custom_provider):
        agent = _make_agent(provider="custom", base_url=CUSTOM_BASE, api_key="sk-explicit")
        agent.requested_provider = "longcat"
        agent._launch_api_key = "sk-explicit"
        env["LONGCAT_API_KEY"] = "lc-env"

        assert agent._try_refresh_env_client_credentials() is False
        env["LONGCAT_API_KEY"] = "lc-env-edited"
        assert agent._try_refresh_env_client_credentials() is False
        assert agent.api_key == "sk-explicit"
        agent._replace_primary_openai_client.assert_not_called()

    def test_registry_provider_at_default_base_keeps_launch_key(self, env):
        agent = _make_agent(api_key="sk-explicit")
        agent._launch_api_key = "sk-explicit"
        env["OPENAI_API_KEY"] = "sk-env"

        assert agent._try_refresh_env_client_credentials() is False
        assert agent.api_key == "sk-explicit"

    def test_pin_follows_the_key_not_the_session(self, env):
        """Once the session runs a different key (fallback, /model move), the
        launch key no longer matches and .env edits are adopted as before."""
        agent = _make_agent(api_key="sk-old")
        agent._launch_api_key = "sk-explicit"
        env["OPENAI_API_KEY"] = "sk-old"
        assert agent._try_refresh_env_client_credentials() is False

        env["OPENAI_API_KEY"] = "sk-new"
        assert agent._try_refresh_env_client_credentials() is True
        assert agent.api_key == "sk-new"


class TestOpenRouter:
    """OpenRouter is absent from PROVIDER_REGISTRY on purpose, so it needs its own
    rung here too: a key saved in Settings must reach the open session on its next
    turn instead of 401'ing until restart. Drives the real save path against the
    temp HERMES_HOME's .env (no env-lookup stub)."""

    OLD_KEY = "sk-or-v1-" + "a" * 40
    NEW_KEY = "sk-or-v1-" + "b" * 40

    def _save(self, value):
        from hermes_cli.credential_lifecycle import save_provider_env_credential

        save_provider_env_credential("OPENROUTER_API_KEY", value)

    def test_saved_key_is_adopted_on_next_turn(self):
        from hermes_constants import OPENROUTER_BASE_URL

        agent = _make_agent(provider="openrouter", base_url=OPENROUTER_BASE_URL, api_key=self.OLD_KEY)
        self._save(self.OLD_KEY)
        assert agent._try_refresh_env_client_credentials() is False

        self._save(self.NEW_KEY)
        assert agent._try_refresh_env_client_credentials() is True
        assert agent.api_key == self.NEW_KEY
        assert agent._client_kwargs["api_key"] == self.NEW_KEY
        assert agent.base_url == OPENROUTER_BASE_URL

    def test_mirror_session_keeps_its_credential(self):
        """A session on an OpenRouter mirror/proxy (#10622) may hold that
        endpoint's own credential: never move OPENROUTER_API_KEY onto it."""
        mirror = "https://or-proxy.corp.example/api/v1"
        agent = _make_agent(provider="openrouter", base_url=mirror, api_key="proxy-key")
        self._save(self.OLD_KEY)
        assert agent._try_refresh_env_client_credentials() is False

        self._save(self.NEW_KEY)
        assert agent._try_refresh_env_client_credentials() is False
        assert (agent.base_url, agent.api_key) == (mirror, "proxy-key")
        agent._replace_primary_openai_client.assert_not_called()
