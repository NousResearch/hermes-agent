"""Regression tests for custom_providers per-model context_length resolution.

Covers the fix for #15779 — mid-session /model switch to a named custom
provider must honor ``custom_providers[].models.<id>.context_length`` the
same way startup already does.
"""
from __future__ import annotations

from unittest.mock import patch

from hermes_cli.config import (
    get_custom_provider_context_length,
    get_custom_provider_model_capability,
)


class TestGetCustomProviderContextLength:

    def test_trailing_slash_insensitive(self):
        custom = [
            {
                "base_url": "https://example.invalid/v1/",
                "models": {"m": {"context_length": 500_000}},
            }
        ]
        # config has trailing slash, runtime doesn't — must match
        assert (
            get_custom_provider_context_length(
                "m", "https://example.invalid/v1", custom
            )
            == 500_000
        )
        # and the reverse
        custom2 = [
            {
                "base_url": "https://example.invalid/v1",
                "models": {"m": {"context_length": 500_000}},
            }
        ]
        assert (
            get_custom_provider_context_length(
                "m", "https://example.invalid/v1/", custom2
            )
            == 500_000
        )


    def test_empty_inputs_return_none(self):
        assert get_custom_provider_context_length("", "http://x", [{"base_url": "http://x", "models": {"": {"context_length": 1}}}]) is None
        assert get_custom_provider_context_length("m", "", [{"base_url": "", "models": {"m": {"context_length": 1}}}]) is None
        assert get_custom_provider_context_length("m", "http://x", None) is None
        assert get_custom_provider_context_length("m", "http://x", []) is None


class TestGetCustomProviderModelCapability:
    def test_matches_exact_model_on_normalized_route(self):
        custom = [
            {
                "base_url": "https://example.invalid/anthropic/",
                "models": {"fable": {"prompt_caching": True}},
            }
        ]

        assert get_custom_provider_model_capability(
            "fable",
            "https://example.invalid/anthropic",
            "prompt_caching",
            custom,
        ) is True
        assert get_custom_provider_model_capability(
            "opus",
            "https://example.invalid/anthropic",
            "prompt_caching",
            custom,
        ) is None

    def test_false_is_preserved_and_non_boolean_is_ignored(self):
        custom = [
            {
                "base_url": "https://example.invalid/anthropic",
                "models": {
                    "disabled": {"prompt_caching": False},
                    "invalid": {"prompt_caching": "true"},
                },
            }
        ]

        assert get_custom_provider_model_capability(
            "disabled",
            "https://example.invalid/anthropic",
            "prompt_caching",
            custom,
        ) is False
        assert get_custom_provider_model_capability(
            "invalid",
            "https://example.invalid/anthropic",
            "prompt_caching",
            custom,
        ) is None

    def test_capability_is_route_isolated(self):
        """A declaration for one route must not apply to another route.

        Guards normalize_route_base_url matching: if the URL comparison ever
        regresses to a model-only (or hostname-only) shortcut, this pins the
        failure.
        """
        custom = [
            {
                "base_url": "https://other.example.invalid/anthropic",
                "models": {"fable": {"prompt_caching": True}},
            }
        ]

        assert get_custom_provider_model_capability(
            "fable",
            "https://example.invalid/anthropic",
            "prompt_caching",
            custom,
        ) is None



class TestGetModelContextLengthHonorsOverride:
    """agent.model_metadata.get_model_context_length must honor the
    custom_providers override at step 0b — before any probe, cache hit,
    or models.dev lookup can override it.
    """

    def _mock_all_probes(self):
        """Context manager that disables every downstream resolution step."""
        from agent import model_metadata as _mm
        return [
            patch.object(_mm, "get_cached_context_length", return_value=None),
            patch.object(_mm, "fetch_endpoint_model_metadata", return_value={}),
            patch.object(_mm, "fetch_model_metadata", return_value={}),
            patch.object(_mm, "is_local_endpoint", return_value=False),
            patch.object(_mm, "_is_known_provider_base_url", return_value=False),
        ]

    def test_custom_providers_override_wins_over_default_fallback(self):
        from agent.model_metadata import get_model_context_length
        custom = [
            {
                "base_url": "https://example.invalid/v1",
                "models": {"gpt-5.5": {"context_length": 1_050_000}},
            }
        ]
        patches = self._mock_all_probes()
        for p in patches:
            p.start()
        try:
            ctx = get_model_context_length(
                "gpt-5.5",
                base_url="https://example.invalid/v1",
                provider="custom",
                custom_providers=custom,
            )
        finally:
            for p in patches:
                p.stop()
        assert ctx == 1_050_000

    def test_explicit_config_context_length_still_wins(self):
        """Top-level model.context_length (step 0) outranks custom_providers (step 0b).

        Users who set both should see the top-level value — that's the
        documented precedence and matches the long-standing step-0 behavior.
        """
        from agent.model_metadata import get_model_context_length
        custom = [
            {
                "base_url": "https://example.invalid/v1",
                "models": {"m": {"context_length": 1_050_000}},
            }
        ]
        ctx = get_model_context_length(
            "m",
            base_url="https://example.invalid/v1",
            provider="custom",
            config_context_length=500_000,  # explicit top-level wins
            custom_providers=custom,
        )
        assert ctx == 500_000

    def test_no_override_falls_through_to_default(self):
        """With custom_providers=None and all probes disabled, resolver
        returns DEFAULT_FALLBACK_CONTEXT (256K after the stepdown bump).
        """
        from agent.model_metadata import get_model_context_length, DEFAULT_FALLBACK_CONTEXT
        patches = self._mock_all_probes()
        for p in patches:
            p.start()
        try:
            ctx = get_model_context_length(
                "unknown-model",
                base_url="https://example.invalid/v1",
                provider="custom",
                custom_providers=None,
            )
        finally:
            for p in patches:
                p.stop()
        assert ctx == DEFAULT_FALLBACK_CONTEXT




def test_override_honored_when_caller_passes_no_custom_providers(tmp_path, monkeypatch):
    """Step 0c must not be gated on the caller having loaded the route list: aux fallback screening,
    CLI/TUI context estimators and gateway /status pass ``custom_providers=None`` (#69807)."""
    from pathlib import Path

    base_url, model, override = "https://cp-ctx-selfresolve.invalid/v1", "router/auto", 999_999
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / "config.yaml").write_text(
        "custom_providers:\n"
        "  - name: test-route\n"
        f"    base_url: {base_url}\n"
        "    key_env: TEST_FAKE_CONTEXT_ENV\n"
        f"    model: {model}\n"
        "    api_mode: chat_completions\n"
        "    models:\n"
        f"      {model}:\n"
        f"        context_length: {override}\n",
        encoding="utf-8",
    )
    from agent.model_metadata import get_model_context_length

    assert get_model_context_length(model, base_url=base_url, api_key="", provider="custom") == override


class TestAdvertisedContextWindowFallback:
    """With no config pin configured, the window the endpoint itself advertises on
    ``/v1/models`` must answer the custom-provider resolver (#135603): the startup pin
    and the gateway re-derivation fell through it to hardcoded catalog defaults (a
    ``qwen``-named model on a 262K endpoint was pinned at 64K) even though the
    endpoint published the real window. Config ``context_length`` keys stay
    authoritative; only the no-pin gap is filled, reusing the cached endpoint probe.
    """

    BASE = "https://halogen.example/v1"
    MODEL = "halogen-qwen3.8-flash-next"

    def _entries(self, **extra):
        return [{"base_url": self.BASE, **extra}]

    def test_advertised_window_used_when_no_config_override(self, monkeypatch):
        seen = {}

        def fake_fetch(base_url, api_key="", force_refresh=False):
            seen["base_url"], seen["api_key"] = base_url, api_key
            return {self.MODEL: {"context_length": 262_144}}

        monkeypatch.setattr("agent.model_metadata.fetch_endpoint_model_metadata", fake_fetch)
        assert get_custom_provider_context_length(self.MODEL, self.BASE, self._entries(api_key="sk-test")) == 262_144
        assert seen == {"base_url": self.BASE, "api_key": "sk-test"}

    def test_key_env_resolved_for_the_probe(self, monkeypatch):
        monkeypatch.setenv("TEST_HALOGEN_KEY", "sk-env")
        monkeypatch.setattr(
            "agent.model_metadata.fetch_endpoint_model_metadata",
            lambda base_url, api_key="", force_refresh=False: {self.MODEL: {"context_length": 262_144}},
        )
        assert get_custom_provider_context_length(self.MODEL, self.BASE, self._entries(key_env="TEST_HALOGEN_KEY")) == 262_144

    def test_config_override_beats_advertised_and_skips_probe(self, monkeypatch):
        calls: list = []

        def fake_fetch(*args, **kwargs):
            calls.append(args)
            return {self.MODEL: {"context_length": 262_144}}

        monkeypatch.setattr("agent.model_metadata.fetch_endpoint_model_metadata", fake_fetch)
        entries = self._entries(models={self.MODEL: {"context_length": 4096}})
        assert get_custom_provider_context_length(self.MODEL, self.BASE, entries) == 4096
        assert not calls

    def test_entry_level_override_beats_advertised_and_skips_probe(self, monkeypatch):
        calls: list = []

        def fake_fetch(*args, **kwargs):
            calls.append(args)
            return {self.MODEL: {"context_length": 262_144}}

        monkeypatch.setattr("agent.model_metadata.fetch_endpoint_model_metadata", fake_fetch)
        assert get_custom_provider_context_length(self.MODEL, self.BASE, self._entries(context_length=4096)) == 4096
        assert not calls

    def test_probe_failure_returns_none(self, monkeypatch):
        def boom(*args, **kwargs):
            raise OSError("endpoint down")

        monkeypatch.setattr("agent.model_metadata.fetch_endpoint_model_metadata", boom)
        assert get_custom_provider_context_length(self.MODEL, self.BASE, self._entries()) is None

    def test_route_without_matching_entry_never_probes(self, monkeypatch):
        def fake_fetch(*args, **kwargs):
            raise AssertionError("unknown routes must not be probed")

        monkeypatch.setattr("agent.model_metadata.fetch_endpoint_model_metadata", fake_fetch)
        assert get_custom_provider_context_length(self.MODEL, self.BASE, [{"base_url": "https://other.example/v1"}]) is None

    def test_model_not_in_advertised_catalog_returns_none(self, monkeypatch):
        monkeypatch.setattr(
            "agent.model_metadata.fetch_endpoint_model_metadata",
            lambda *args, **kwargs: {"unrelated": {"context_length": 4096}, "also-unrelated": {"context_length": 8192}},
        )
        assert get_custom_provider_context_length(self.MODEL, self.BASE, self._entries()) is None

    def test_single_model_catalog_serves_the_requested_model(self, monkeypatch):
        monkeypatch.setattr(
            "agent.model_metadata.fetch_endpoint_model_metadata",
            lambda *args, **kwargs: {self.MODEL: {"context_length": 262_144}},
        )
        assert get_custom_provider_context_length("halogen-qwen3.8", self.BASE, self._entries()) == 262_144

    def test_key_cmd_is_never_executed_for_the_probe(self, monkeypatch):
        """A context-length probe must never run a user's ``key_cmd`` as a side effect:
        an entry carrying only ``key_cmd`` probes with an empty credential and spawns
        nothing (``_probe_api_key_for_route`` reads literal ``api_key``/``key_env`` only)."""
        import subprocess

        spawns = []

        def no_spawn(*args, **kwargs):
            spawns.append(args)
            raise AssertionError("probe must not spawn a process for key_cmd")

        monkeypatch.setattr(subprocess, "run", no_spawn)
        monkeypatch.setattr(subprocess, "Popen", no_spawn)
        seen = {}

        def fake_fetch(base_url, api_key="", force_refresh=False):
            seen["api_key"] = api_key
            return {self.MODEL: {"context_length": 262_144}}

        monkeypatch.setattr("agent.model_metadata.fetch_endpoint_model_metadata", fake_fetch)
        entries = [{"base_url": self.BASE, "key_cmd": "echo should-not-run"}]
        assert get_custom_provider_context_length(self.MODEL, self.BASE, entries) == 262_144
        assert seen == {"api_key": ""}
        assert spawns == []
