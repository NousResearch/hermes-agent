"""An explicit launch credential (CLI ``--api-key``) must survive a fallback that runs its own pool.

#180741: such a key resolves with no credential pool behind it. A fallback that attaches a pool of
its own (another provider's or the same one's) then let the next turn's restore reselect a stored
account over that key, so the rest of the session ran on a credential nobody chose.
"""

import time
from unittest.mock import MagicMock, patch

import pytest

from run_agent import AIAgent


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


def _build_agent(**kwargs):
    """An AIAgent built under the unit-test patches (no live endpoint probes)."""
    with (
        patch("tools.schemas.get_tool_definitions", return_value=_make_tool_defs("web_search")),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        # The compressor resolves context length over the network; keep it off the wire.
        patch(
            "agent.compaction.context_compressor.get_model_context_length",
            return_value=200_000,
        ),
        patch("agent.anthropic_adapter.build_anthropic_client", return_value=MagicMock()),
    ):
        agent = AIAgent(quiet_mode=True, skip_context_files=True, skip_memory=True, **kwargs)
        agent.client = MagicMock()
        return agent


def _make_agent(fallback_model=None, provider="custom", base_url="https://my-llm.example.com/v1",
                credential_source=None):
    """A minimal AIAgent, optionally launched with an explicit credential."""
    return _build_agent(
        api_key="test-key-12345678",
        base_url=base_url,
        provider=provider,
        credential_source=credential_source,
        fallback_model=fallback_model,
        request_overrides={},
    )


def _pooled_entry(provider, entry_id, api_key, base_url):
    """A stored pool row shaped like the entries ``CredentialPool.select`` returns."""
    from agent.credential_pool import AUTH_TYPE_API_KEY, PooledCredential
    return PooledCredential.from_dict(provider, {
        "id": entry_id, "label": entry_id, "auth_type": AUTH_TYPE_API_KEY, "source": "manual",
        "priority": 0, "access_token": api_key, "base_url": base_url})


def _stored_primary_pool(agent, base_url=""):
    """The primary's own provider pool holding one stored account: what the restore used to re-select."""
    rt = agent._primary_runtime
    entry = MagicMock(provider=rt["provider"], id="stored-account", label="stored-account")
    entry.runtime_api_key = entry.access_token = "sk-stored-account-0123456789"
    entry.runtime_base_url = entry.base_url = base_url or rt["base_url"]
    pool = MagicMock(provider=rt["provider"])
    pool.has_available.return_value = True
    pool.next_available_at.return_value = None
    pool.select.return_value = entry
    return pool


def _mock_resolve(base_url="https://openrouter.ai/api/v1", api_key="fallback-key-1234"):
    """A mock client for ``resolve_provider_client``."""
    mock_client = MagicMock()
    mock_client.api_key = api_key
    mock_client.base_url = base_url
    return mock_client


class TestExplicitCredentialRestore:
    """A key typed on the launch (CLI ``--api-key``) has no pool behind it: resolution sends it and
    attaches none. A fallback with a pool of its own must not let the restore swap in a stored
    account, or the rest of the session silently runs on someone else's key."""

    def test_cross_provider_pooled_fallback_keeps_the_launch_key(self):
        from agent.credential_pool import CredentialPool

        agent = _make_agent(
            fallback_model={"provider": "openrouter", "model": "anthropic/claude-sonnet-4"},
            credential_source="explicit",
        )
        agent._fallback_activated = True
        agent._credential_pool = CredentialPool(
            "openrouter", [_pooled_entry("openrouter", "stored-T", "sk-stored-0123456789", "https://openrouter.ai/api/v1")])
        agent._credential_pool_entry_id = "stored-T"
        agent._swap_credential = MagicMock()
        primary_pool = _stored_primary_pool(agent)

        with (
            patch("agent.custom_entry_pool.load_runtime_pool", return_value=primary_pool) as load_runtime_pool,
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
        ):
            assert agent._restore_primary_runtime() is True

        assert agent.api_key == "test-key-12345678"
        assert agent._client_kwargs["api_key"] == "test-key-12345678"
        assert agent._credential_pool is None
        assert agent._credential_pool_entry_id is None
        agent._swap_credential.assert_not_called()
        load_runtime_pool.assert_not_called()
        assert agent._primary_runtime["explicit_credential"] is True

    def test_same_provider_fallback_pool_keeps_the_launch_key(self):
        """The fallback's pool matches the primary's provider, so nothing forces a reload: the restore
        must still drop it rather than re-select one of its accounts."""
        from agent.credential_pool import CredentialPool

        base_url = "https://api.z.ai/api/paas/v4"
        agent = _make_agent(provider="zai", base_url=base_url, credential_source="explicit")
        agent._fallback_activated = True
        agent._credential_pool = CredentialPool(
            "zai", [_pooled_entry("zai", "F", "sk-stored-zai-0123456789", base_url)])
        agent._credential_pool_entry_id = "F"
        agent._swap_credential = MagicMock()

        with (
            patch("agent.credential_pool.load_pool", side_effect=AssertionError("restore must not load a pool")),
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
        ):
            assert agent._restore_primary_runtime() is True

        assert agent.provider == "zai"
        assert agent.api_key == "test-key-12345678"
        assert agent._credential_pool is None
        assert agent._credential_pool_entry_id is None
        agent._swap_credential.assert_not_called()
        assert agent._primary_runtime["explicit_credential"] is True

    def test_benched_same_provider_pool_does_not_block_restore(self):
        """The restore gates read the bound pool. For an explicit launch key that pool is a fallback's,
        and its stored entries being exhausted for the primary endpoint must not defer the restore."""
        from agent.credential_pool import AUTH_TYPE_API_KEY, CredentialPool, PooledCredential

        base_url = "https://api.deepseek.com/v1"
        benched_until = time.time() + 6 * 3600
        pool = CredentialPool("deepseek", [PooledCredential.from_dict("deepseek", {
            "id": "F", "label": "F", "auth_type": AUTH_TYPE_API_KEY, "source": "manual", "priority": 0,
            "access_token": "sk-stored-deepseek-0123456789", "base_url": base_url,
            "last_status": "exhausted", "last_status_at": time.time(), "last_error_code": 429,
            "last_error_reset_at": benched_until})])
        agent = _make_agent(provider="deepseek", base_url=base_url, credential_source="explicit")
        agent._fallback_activated = True
        agent._credential_pool = pool
        assert pool.next_available_at(model=agent.model or None, endpoint_url=base_url) > time.time()

        with (
            patch("agent.credential_pool.load_pool", side_effect=AssertionError("restore must not load a pool")),
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
        ):
            assert agent._restore_primary_runtime() is True

        assert agent.api_key == "test-key-12345678"
        assert agent._credential_pool is None
        assert agent._credential_pool_entry_id is None

    def test_stored_primary_still_reloads_its_pool(self):
        """A pooled/stored primary (no explicit launch key) keeps the existing re-select behaviour."""
        agent = _make_agent(provider="openai-api", base_url="https://api.openai.com/v1")
        assert agent._primary_runtime["explicit_credential"] is False
        agent._fallback_activated = True
        agent._credential_pool = MagicMock(provider="deepseek")

        primary_pool = MagicMock()
        primary_pool.provider = "openai-api"
        primary_pool.has_available.return_value = False
        with (
            patch("agent.credential_pool.load_pool", return_value=primary_pool) as load_pool,
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
        ):
            assert agent._restore_primary_runtime() is True

        load_pool.assert_called_once_with("openai-api")
        assert agent._credential_pool is primary_pool

    def test_resolver_explicit_key_survives_a_pooled_fallback(self, monkeypatch):
        """probe_slot.py parity: the CLI resolves a key typed on the command line, builds the agent
        from that runtime, falls back to a provider with a pool, and comes back next turn."""
        from agent.credential_pool import CredentialPool
        from hermes_cli import runtime_provider as rp

        own = "own-key-0123456789abcdef"
        primary_base, fallback_base = "http://127.0.0.1:9/primary", "https://api.deepseek.com/v1"
        monkeypatch.setattr(rp, "_get_model_config",
                            lambda: {"provider": "zai", "default": "glm-5", "base_url": primary_base})
        runtime = rp.resolve_runtime_provider(
            requested="zai", explicit_api_key=own, explicit_base_url=primary_base, target_model="glm-5")
        assert (runtime["source"], runtime["api_key"], runtime.get("credential_pool")) == ("explicit", own, None)

        fallback = {"provider": "deepseek", "model": "deepseek-v4-flash",
                    "base_url": fallback_base, "api_key": "probe-key-fallback"}
        fallback_pool = CredentialPool(
            "deepseek", [_pooled_entry("deepseek", "F", "probe-key-fallback", fallback_base)])
        agent = _build_agent(
            model="glm-5", fallback_model=[fallback], credential_source=runtime.get("source"),
            **{k: runtime.get(k) for k in ("api_key", "base_url", "provider", "requested_provider",
                                           "api_mode", "credential_pool")})
        assert agent.credential_source == "explicit"
        assert agent.api_key == own

        stored_pool = _stored_primary_pool(agent, base_url=primary_base)
        with (
            patch("agent.auxiliary_client.resolve_provider_client",
                  return_value=(_mock_resolve(base_url=fallback_base, api_key="probe-key-fallback"), None)),
            patch("agent.custom_entry_pool.load_route_pool", return_value=fallback_pool),
        ):
            assert agent._try_activate_fallback() is True
            assert agent._credential_pool is fallback_pool  # the fallback attached its own pool
            assert agent.api_key != own
            with (
                patch("agent.custom_entry_pool.load_runtime_pool", return_value=stored_pool) as load_runtime_pool,
                patch("agent.credential_pool.load_pool", return_value=stored_pool) as load_pool,
                patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
            ):
                assert agent._restore_primary_runtime() is True

        assert agent._fallback_activated is False
        assert agent.provider == "zai"
        assert agent.base_url == primary_base
        assert agent.api_key == own
        assert agent._client_kwargs["api_key"] == own
        assert agent._credential_pool is None
        assert agent._credential_pool_entry_id is None
        load_runtime_pool.assert_not_called()
        load_pool.assert_not_called()


class TestGatewayRuntimeAssembly:
    """The gateway builds agents from resolver runtimes too, so it has to carry the provenance."""

    def test_runtime_agent_kwargs_forward_explicit_source(self):
        from gateway.run import _runtime_agent_kwargs

        kwargs = _runtime_agent_kwargs({
            "api_key": "launch-key", "provider": "zai", "base_url": "https://api.z.ai/api/paas/v4",
            "source": "explicit"})

        assert kwargs["credential_source"] == "explicit"

    def test_worker_route_forwards_explicit_source(self, monkeypatch):
        from gateway import session_worker_construct as worker_construct

        runtime = {"provider": "zai", "base_url": "https://api.z.ai/api/paas/v4", "api_key": "launch-key",
                   "source": "explicit", "api_mode": "chat_completions"}
        monkeypatch.setattr(worker_construct, "route_runtime", lambda *_a, **_k: (runtime, None))
        policy = MagicMock()
        policy.effective.return_value = ({"model": {}}, "glm-5")

        route = worker_construct.worker_route(policy, {"api_key": "launch-key"})

        assert route["credential_source"] == "explicit"


class TestExplicitCredentialSwitch:
    """A live model switch has to keep the launch key's route pool-free, and drop the provenance once
    the route stops being the one the key was typed for."""

    def test_same_provider_switch_keeps_the_launch_key_pool_free(self):
        from agent.agent_runtime_helpers import switch_model

        base_url = "https://api.z.ai/api/paas/v4"
        agent = _make_agent(provider="zai", base_url=base_url, credential_source="explicit")
        with (
            patch("agent.custom_entry_pool.load_route_pool", return_value=MagicMock()) as load_route_pool,
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
            patch("agent.model_metadata.get_model_context_length", return_value=128_000),
        ):
            switch_model(agent, new_model="glm-5-air", new_provider="zai", base_url=base_url)

        load_route_pool.assert_not_called()
        assert agent._credential_pool is None
        assert agent.credential_source == "explicit"
        assert agent._primary_runtime["explicit_credential"] is True

    def test_cross_provider_switch_drops_launch_provenance(self):
        from agent.agent_runtime_helpers import switch_model

        agent = _make_agent(provider="zai", base_url="https://api.z.ai/api/paas/v4", credential_source="explicit")
        with (
            patch("agent.custom_entry_pool.load_route_pool", return_value=None),
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
            patch("agent.model_metadata.get_model_context_length", return_value=128_000),
        ):
            switch_model(agent, new_model="deepseek-v4-flash", new_provider="deepseek",
                         base_url="https://api.deepseek.com/v1")

        assert agent.credential_source is None
        assert agent._primary_runtime["explicit_credential"] is False


class TestCustomProviderLaunchKey:
    """A named custom provider or a bare direct alias resolves with its own ``source``, not
    ``"explicit"``: the launch credential has to be recognized from the key the resolver adopted."""

    base_url = "https://myllm.example/v1"
    key = "typed-launch-key-0123456789"

    def _runtime(self, monkeypatch, requested):
        from hermes_cli import runtime_provider as rp

        monkeypatch.setattr(
            rp, "_get_named_custom_provider",
            lambda name, config=None: ({"name": "myllm", "base_url": self.base_url}
                                       if str(name).strip().lower() == "myllm" else None))
        return rp.resolve_runtime_provider(
            requested=requested, explicit_api_key=self.key, explicit_base_url=self.base_url, target_model="glm-5")

    @pytest.mark.parametrize("requested,source", [("myllm", "custom_provider:myllm"), ("custom", "direct-alias")])
    def test_custom_route_launch_key_is_explicit(self, monkeypatch, requested, source):
        runtime = self._runtime(monkeypatch, requested)

        assert runtime["source"] == source
        assert runtime["api_key"] == self.key
        assert runtime["explicit_credential"] is True

    @pytest.mark.parametrize("requested", ["myllm", "custom"])
    def test_custom_route_launch_key_survives_a_pooled_fallback(self, monkeypatch, requested):
        from agent.credential_pool import CredentialPool

        runtime = self._runtime(monkeypatch, requested)
        fallback_base = "https://api.deepseek.com/v1"
        agent = _build_agent(
            model="glm-5",
            fallback_model=[{"provider": "deepseek", "model": "deepseek-v4-flash",
                             "base_url": fallback_base, "api_key": "probe-key-fallback"}],
            credential_source="explicit" if runtime.get("explicit_credential") else runtime.get("source"),
            **{k: runtime.get(k) for k in ("api_key", "base_url", "provider", "requested_provider",
                                           "api_mode", "credential_pool")})
        assert agent.credential_source == "explicit"
        agent._fallback_activated = True
        agent._credential_pool = CredentialPool(
            "deepseek", [_pooled_entry("deepseek", "F", "sk-stored-deepseek-0123456789", fallback_base)])
        stored_pool = _stored_primary_pool(agent)

        with (
            patch("agent.custom_entry_pool.load_runtime_pool", return_value=stored_pool) as load_runtime_pool,
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
        ):
            assert agent._restore_primary_runtime() is True

        assert agent.api_key == self.key
        assert agent._client_kwargs["api_key"] == self.key
        assert agent._credential_pool is None
        assert agent._credential_pool_entry_id is None
        load_runtime_pool.assert_not_called()


class TestGatewayTurnRuntime:
    """The gateway's per-turn allowlists must carry the provenance through, or every in-process turn
    (and every ``/bg`` side agent) rebuilds the agent without it."""

    runtime_kwargs = {
        "api_key": "launch-key", "base_url": "https://myllm.example/v1", "provider": "custom",
        "requested_provider": "myllm", "api_mode": "chat_completions", "command": None, "args": [],
        "credential_pool": None, "credential_source": "explicit",
    }

    def test_turn_agent_config_keeps_credential_source(self):
        from types import SimpleNamespace

        from gateway.run import GatewayRunner

        route = GatewayRunner._resolve_turn_agent_config(
            SimpleNamespace(_service_tier=None), "hi", "glm-5", dict(self.runtime_kwargs))

        assert route["runtime"]["credential_source"] == "explicit"

    @pytest.mark.parametrize("target_provider,expected", [("custom", "explicit"), ("deepseek", None)])
    def test_one_turn_runtime_keeps_or_drops_credential_source(self, monkeypatch, target_provider, expected):
        from types import SimpleNamespace

        from gateway.session_cli_turn import one_turn_runtime

        result = SimpleNamespace(
            success=True, error_message=None, target_provider=target_provider, new_model="glm-5-air",
            alias_endpoint_applied=False, api_key="", base_url="https://api.deepseek.com/v1", api_mode=None,
            request_overrides={}, runtime_capabilities={})
        monkeypatch.setattr("hermes_cli.model_switch.switch_model", lambda **_k: result)

        _model, runtime = one_turn_runtime({"model": "glm-5-air"}, "glm-5", dict(self.runtime_kwargs), {})

        assert runtime["credential_source"] == expected

    def test_side_agent_forwards_credential_source(self, monkeypatch):
        from types import SimpleNamespace

        import run_agent
        from gateway import session_tui_side as side

        monkeypatch.setattr(side, "_resolve_runtime", lambda *_a: ("glm-5", dict(self.runtime_kwargs)))
        monkeypatch.setattr("gateway.session_worker_construct.session_routing", lambda *_a: {})
        monkeypatch.setattr("gateway.session_execution.coding_score_floor", lambda *_a: None)
        monkeypatch.setattr("gateway.run._checkpoint_agent_kwargs", lambda _cfg: {})
        captured = {}
        monkeypatch.setattr(run_agent, "AIAgent", lambda **kwargs: captured.update(kwargs) or MagicMock())
        policy = MagicMock()
        policy.config.return_value = {}
        policy.max_turns = 4
        policy.current_toolsets.return_value = []
        policy.current_reasoning_config.return_value = None
        policy.current_service_tier.return_value = None
        policy.platform = "cli"
        policy.ignore_rules = True
        authority = SimpleNamespace(runner=MagicMock(_refresh_fallback_model=None), persistence=None)

        side._side_agent(authority, policy, SimpleNamespace(route={}), "task-1")

        assert captured["credential_source"] == "explicit"


class TestSwitchWithLiveLaunchKey:
    """Real switch callers pass the live ``api_key`` (``nous_wire``, the CLI, gateway, TUI) rather than
    ``""``; that must still count as the unchanged launch key."""

    def test_switch_passing_the_live_key_keeps_the_route_pool_free(self):
        from agent.agent_runtime_helpers import switch_model

        base_url = "https://api.z.ai/api/paas/v4"
        agent = _make_agent(provider="zai", base_url=base_url, credential_source="explicit")
        with (
            patch("agent.custom_entry_pool.load_route_pool", return_value=MagicMock()) as load_route_pool,
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
            patch("agent.model_metadata.get_model_context_length", return_value=128_000),
        ):
            switch_model(agent, new_model="glm-5-air", new_provider="zai", base_url=base_url,
                         api_key=agent.api_key)

        load_route_pool.assert_not_called()
        assert agent._credential_pool is None
        assert agent.credential_source == "explicit"
        assert agent._primary_runtime["explicit_credential"] is True


class TestCredentialProvenanceIsBoolean:
    """A runtime the resolver marked non-explicit must name no credential source, even when the rung's
    ``source`` says ``explicit`` (a ``--base-url`` launch with no ``--api-key``)."""

    base_url = "https://api.z.ai/api/paas/v4"

    def test_named_at_url_without_api_key_is_not_explicit(self, monkeypatch):
        from hermes_cli import runtime_provider as rp

        stored = "stored-account-key-0123456789"
        monkeypatch.setattr(rp, "_key_stored_for", lambda provider, url, model: (stored, []))

        runtime = rp.resolve_named_at_url(requested="zai", explicit_base_url=self.base_url, target_model="glm-5")

        assert runtime["source"] == "explicit"  # the rung that served the stored key
        assert runtime["explicit_credential"] is False
        assert rp.runtime_credential_source(runtime) is None

    def test_resolver_with_base_url_only_is_not_explicit(self):
        from hermes_cli import runtime_provider as rp

        runtime = rp.resolve_runtime_provider(requested="custom", explicit_base_url="https://myllm.example/v1")

        assert runtime["explicit_credential"] is False
        assert rp.runtime_credential_source(runtime) is None

    def test_unmarked_runtime_still_names_its_rung_source(self):
        from hermes_cli import runtime_provider as rp

        assert rp.runtime_credential_source({"source": "config:providers"}) == "config:providers"
        assert rp.runtime_credential_source({"source": "explicit"}) == "explicit"


class TestRestoreRearmsLaunchProvenance:
    """A one-turn switch clears the provenance; restoring the primary snapshot has to put it back, or the
    next same-route switch would attach a stored pool to the launch key."""

    base_url = "https://api.z.ai/api/paas/v4"

    def test_restore_after_a_one_turn_switch_rearms_the_provenance(self):
        import copy

        from agent.agent_runtime_helpers import switch_model

        agent = _make_agent(provider="zai", base_url=self.base_url, credential_source="explicit")
        primary = copy.deepcopy(agent._primary_runtime)
        with (
            patch("agent.custom_entry_pool.load_route_pool", return_value=None),
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
            patch("agent.model_metadata.get_model_context_length", return_value=128_000),
        ):
            switch_model(agent, new_model="deepseek-v4-flash", new_provider="deepseek",
                         base_url="https://api.deepseek.com/v1")
        assert agent.credential_source is None

        agent._primary_runtime = primary
        agent._fallback_activated = True
        with patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()):
            assert agent._restore_primary_runtime() is True
        assert agent.credential_source == "explicit"

        with (
            patch("agent.custom_entry_pool.load_route_pool", return_value=MagicMock()) as load_route_pool,
            patch("agent.process_bootstrap.OpenAI", return_value=MagicMock()),
            patch("agent.model_metadata.get_model_context_length", return_value=128_000),
        ):
            switch_model(agent, new_model="glm-5-air", new_provider="zai", base_url=self.base_url,
                         api_key=agent.api_key)

        load_route_pool.assert_not_called()
        assert agent._credential_pool is None
        assert agent._primary_runtime["explicit_credential"] is True
