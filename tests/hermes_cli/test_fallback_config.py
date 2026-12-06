"""Tests for hermes_cli/fallback_config.py — fallback entry API-key resolution."""

from agent.secret_scope import reset_secret_scope, set_secret_scope
from hermes_cli.fallback_config import effective_runtime_provider, resolve_entry_api_key


class TestResolveEntryApiKey:
    def test_inline_api_key_wins(self, monkeypatch):
        monkeypatch.setenv("FB_KEY", "env-key")
        entry = {"provider": "custom", "api_key": "inline-key", "key_env": "FB_KEY"}
        assert resolve_entry_api_key(entry) == "inline-key"


    def test_no_key_fields_returns_none(self):
        assert resolve_entry_api_key({"provider": "openrouter", "model": "glm"}) is None


    def test_whitespace_inline_key_falls_through_to_env(self, monkeypatch):
        monkeypatch.setenv("FB_KEY", "env-key")
        entry = {"api_key": "   ", "key_env": "FB_KEY"}
        assert resolve_entry_api_key(entry) == "env-key"

    def test_key_env_resolves_from_active_secret_scope_not_raw_env(self, monkeypatch):
        # Multiplexed gateway: os.environ holds another profile's key, but the
        # active per-turn secret scope holds this profile's key. The scoped
        # value must win — a raw os.getenv() would leak the other profile's
        # credential (issue #74311).
        monkeypatch.setenv("FB_KEY", "fake-other-profile-key")
        token = set_secret_scope({"FB_KEY": "fake-active-profile-key"})
        try:
            assert resolve_entry_api_key({"key_env": "FB_KEY"}) == "fake-active-profile-key"
        finally:
            reset_secret_scope(token)

    def test_key_env_falls_back_to_env_when_no_active_scope(self, monkeypatch):
        # Non-multiplexed / single-profile behavior must be unchanged: with no
        # secret scope installed, resolution still reads os.environ.
        monkeypatch.setenv("FB_KEY", "env-key")
        assert resolve_entry_api_key({"key_env": "FB_KEY"}) == "env-key"


class TestEffectiveRuntimeProvider:
    """Named custom fallback entries must keep their configured identity (#98739)."""

    def test_named_custom_entry_keeps_configured_id(self):
        entry = {"provider": "my-custom-provider", "model": "some-model"}
        runtime = {"provider": "custom", "requested_provider": "my-custom-provider"}
        assert effective_runtime_provider(entry, runtime) == "my-custom-provider"

    def test_requested_provider_missing_falls_back_to_entry(self):
        entry = {"provider": "my-custom-provider", "model": "some-model"}
        runtime = {"provider": "custom"}
        assert effective_runtime_provider(entry, runtime) == "my-custom-provider"

    def test_builtin_provider_untouched(self):
        entry = {"provider": "openrouter", "model": "glm"}
        runtime = {"provider": "openrouter", "requested_provider": "openrouter"}
        assert effective_runtime_provider(entry, runtime) == "openrouter"

    def test_genuinely_bare_custom_stays_custom(self):
        # Ad-hoc endpoint: user literally configured provider: custom.
        entry = {"provider": "custom", "model": "some-model"}
        runtime = {"provider": "custom", "requested_provider": "custom"}
        assert effective_runtime_provider(entry, runtime) == "custom"

    def test_none_inputs_are_safe(self):
        assert effective_runtime_provider(None, None) == ""


class TestFallbackEntryRuntimeKwargs:
    """One kwargs shape for every resolution-time walker and ``hermes fallback check``."""

    def test_carries_provider_model_base_url_and_entry_key(self, monkeypatch):
        from hermes_cli.fallback_config import fallback_entry_runtime_kwargs
        monkeypatch.setenv("FB_KEY", "entry-key")
        assert fallback_entry_runtime_kwargs(
            {"provider": " custom ", "model": " m ", "base_url": "http://h/v1", "key_env": "FB_KEY"}) == {
            "requested": "custom", "target_model": "m", "explicit_base_url": "http://h/v1",
            "explicit_api_key": "entry-key"}

    def test_omits_absent_endpoint_and_key(self):
        from hermes_cli.fallback_config import fallback_entry_runtime_kwargs
        assert fallback_entry_runtime_kwargs({"provider": "nous", "model": "m"}) == {
            "requested": "nous", "target_model": "m"}


class TestGetFallbackChainWithHeuristics:
    """Heuristic fallback entries dynamically resolve to candidate models when enabled."""

    @staticmethod
    def _mock_candidates(provider: str = "nous"):
        from hermes_cli.fallback_heuristics import ModelCandidateMetadata
        return [
            ModelCandidateMetadata(
                id="lab/model-120b:free", provider=provider, is_free=True,
                param_size_b=120.0, context_window=131072, supports_tools=True, is_flash=True,
            ),
            ModelCandidateMetadata(
                id="lab/model-70b:free", provider=provider, is_free=True,
                param_size_b=70.0, context_window=65536, supports_tools=True, is_flash=True,
            ),
        ]

    def test_heuristics_off_by_default(self):
        from hermes_cli.fallback_config import get_fallback_chain
        config = {
            "fallback_providers": [
                {"provider": "openrouter", "heuristic": "largest_parameter_count_free", "max_candidates": 2},
                {"provider": "anthropic", "model": "claude-sonnet-5"},
            ]
        }
        chain = get_fallback_chain(config)
        assert len(chain) == 1
        assert chain[0]["provider"] == "anthropic"
        assert chain[0]["model"] == "claude-sonnet-5"

    def test_heuristic_entry_expands_to_candidates(self):
        from unittest.mock import patch
        from hermes_cli.fallback_config import get_fallback_chain
        config = {
            "fallback_heuristics": True,
            "fallback_providers": [
                {"provider": "openrouter", "heuristic": "largest_parameter_count_free", "max_candidates": 2},
            ],
        }
        with patch("hermes_cli.fallback_heuristics.get_candidate_models", return_value=self._mock_candidates("openrouter")):
            chain = get_fallback_chain(config)
        assert len(chain) == 2
        assert chain[0]["provider"] == "openrouter"
        assert chain[0]["model"] == "lab/model-120b:free"
        assert chain[0]["criteria_rank"] == 1
        assert chain[1]["criteria_rank"] == 2

    def test_static_and_heuristic_merged(self):
        from unittest.mock import patch
        from hermes_cli.fallback_config import get_fallback_chain
        config = {
            "fallback_heuristics": True,
            "fallback_providers": [
                {"provider": "anthropic", "model": "claude-sonnet-5"},
                {"provider": "openrouter", "heuristic": "greatest_context_free"},
            ],
        }
        with patch("hermes_cli.fallback_heuristics.get_candidate_models", return_value=self._mock_candidates("openrouter")):
            chain = get_fallback_chain(config)
        assert chain[0]["provider"] == "anthropic"
        assert chain[0]["model"] == "claude-sonnet-5"
        assert len(chain) == 3
        assert chain[1]["provider"] == "openrouter"

    def test_default_provider_is_nous(self):
        from unittest.mock import patch
        from hermes_cli.fallback_config import get_fallback_chain
        config = {
            "fallback_heuristics": True,
            "fallback_providers": [
                {"heuristic": "largest_parameter_count_free", "max_candidates": 2},
            ],
        }
        with patch("hermes_cli.fallback_heuristics.get_candidate_models", return_value=self._mock_candidates("nous")):
            chain = get_fallback_chain(config)
        assert len(chain) == 2
        assert chain[0]["provider"] == "nous"
        assert chain[0]["criteria_rank"] == 1

    def test_model_provider_alias_supported(self):
        from unittest.mock import patch
        from hermes_cli.fallback_config import get_fallback_chain
        config = {
            "fallback_heuristics": True,
            "fallback_providers": [
                {"model_provider": "openrouter", "heuristic": "latest_flash_free", "max_candidates": 2},
            ],
        }
        with patch("hermes_cli.fallback_heuristics.get_candidate_models", return_value=self._mock_candidates("openrouter")):
            chain = get_fallback_chain(config)
        assert len(chain) == 2
        assert chain[0]["provider"] == "openrouter"

    def test_primary_route_excluded_without_blocking_same_slug_on_other_provider(self):
        from unittest.mock import patch
        from hermes_cli.fallback_config import get_fallback_chain
        from hermes_cli.fallback_heuristics import ModelCandidateMetadata

        by_provider = {
            "anthropic": [
                ModelCandidateMetadata(
                    id="claude-sonnet-4.6", provider="anthropic", is_free=False,
                    param_size_b=100.0, supports_tools=True,
                ),
            ],
            "openrouter": [
                ModelCandidateMetadata(
                    id="claude-sonnet-4.6", provider="openrouter", is_free=False,
                    param_size_b=100.0, supports_tools=True,
                ),
            ],
        }
        config = {
            "model": {"provider": "anthropic", "default": "claude-sonnet-4.6"},
            "fallback_heuristics": True,
            "fallback_providers": [
                {"providers": ["anthropic", "openrouter"], "criteria": {"paid_only": True, "max_candidates": 2}},
            ],
        }
        with patch("hermes_cli.fallback_heuristics.get_candidate_models", side_effect=lambda provider="nous", **kw: list(by_provider.get(provider, []))):
            chain = get_fallback_chain(config)
        assert [(e["provider"], e["model"]) for e in chain] == [("openrouter", "claude-sonnet-4.6")]

    def test_multiple_declarative_heuristic_rules_preserved_in_stored_rules(self):
        from hermes_cli.fallback_config import get_stored_fallback_rules
        config = {
            "fallback_providers": [
                {"provider": "openrouter", "criteria": {"free_only": True, "sort_by": "largest_parameter_count"}},
                {"provider": "openrouter", "criteria": {"paid_only": True, "sort_by": "cheapest", "max_cost": 5}},
            ],
        }
        rules = get_stored_fallback_rules(config)
        assert len(rules) == 2
