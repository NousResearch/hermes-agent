"""Unit tests for the LiteLLM proxy profile: /usage spend wiring + reasoning clamp."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest


class _Response:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


@pytest.fixture
def litellm_profile():
    """Resolve the registered LiteLLM provider profile through real discovery."""
    import model_tools
    import providers

    profile = providers.get_provider_profile("litellm")
    assert profile is not None, "litellm provider profile must be registered"
    return profile


@pytest.fixture
def runtime(monkeypatch):
    """Pin the runtime the profile resolves against (base_url + key)."""

    def install(base_url="http://llm.internal:4000/v1", api_key="sk-test"):
        monkeypatch.setattr(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            lambda requested, explicit_base_url=None, explicit_api_key=None: {
                "provider": "litellm",
                "base_url": base_url,
                "api_key": api_key,
            },
        )

    return install


@pytest.fixture
def key_info_server(monkeypatch):
    """Swap httpx.Client for a canned /key/info response that records the request."""

    def install(payload, status_code=200):
        captured = {}

        class _Client:
            def __init__(self, timeout=10.0):
                self.timeout = timeout

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def get(self, url, headers=None):
                captured["url"] = url
                captured["auth"] = (headers or {}).get("Authorization")
                return _Response(payload, status_code)

        monkeypatch.setattr("httpx.Client", _Client)
        return captured

    return install


KEY_INFO_BUDGETED = {
    "info": {
        "key_alias": "jimmy",
        "spend": 19.22,
        "total_spend": 30.24,
        "max_budget": 500.0,
        "budget_duration": "1mo",
        "budget_reset_at": "2026-12-01T00:00:00+00:00",
        "status": "active",
    }
}


class TestKeyInfoUsage:
    def test_spend_against_budget_becomes_window(self, litellm_profile, runtime, key_info_server):
        runtime()
        captured = key_info_server(KEY_INFO_BUDGETED)

        snapshot = litellm_profile.fetch_account_usage()

        # Spend routes live at the proxy root: the configured /v1 suffix is stripped.
        assert captured["url"] == "http://llm.internal:4000/key/info"
        assert captured["auth"] == "Bearer sk-test"
        (window,) = snapshot.windows
        assert window.label == "Key budget"
        assert window.used_percent == pytest.approx(19.22 / 500.0 * 100.0)
        assert window.reset_at == datetime(2026, 12, 1, tzinfo=UTC)
        assert window.detail == "$19.22 of $500.00 spent • $480.78 remaining • 1mo budget"
        assert "Total spend: $30.24" in snapshot.details
        assert snapshot.available

    def test_key_without_budget_reports_spend_only(self, litellm_profile, runtime, key_info_server):
        runtime()
        key_info_server({"info": {"spend": 4.5, "total_spend": 4.5, "max_budget": None, "status": "active"}})

        snapshot = litellm_profile.fetch_account_usage()

        assert snapshot.windows == ()  # no percent gauge without a budget
        assert "Total spend: $4.50" in snapshot.details

    def test_nonactive_status_is_surfaced(self, litellm_profile, runtime, key_info_server):
        runtime()
        key_info_server({"info": {"spend": 0.0, "total_spend": 0.0, "max_budget": None, "status": "blocked"}})

        snapshot = litellm_profile.fetch_account_usage()

        assert "Key status: blocked" in snapshot.details

    def test_base_url_without_v1_suffix_is_kept(self, litellm_profile, runtime, key_info_server):
        runtime(base_url="http://llm.internal:4000")
        captured = key_info_server({"info": {}})

        litellm_profile.fetch_account_usage()

        assert captured["url"] == "http://llm.internal:4000/key/info"

    def test_missing_key_returns_none_without_http_call(self, litellm_profile, runtime, key_info_server):
        runtime(api_key="")
        captured = key_info_server({"info": {}})

        assert litellm_profile.fetch_account_usage() is None
        assert captured == {}

    def test_missing_base_url_returns_none(self, litellm_profile, runtime, key_info_server):
        runtime(base_url="")
        captured = key_info_server({"info": {}})

        assert litellm_profile.fetch_account_usage() is None
        assert captured == {}

    def test_http_error_propagates_and_core_fails_open(self, litellm_profile, runtime, key_info_server):
        """Core catches fetch failures and keeps /usage empty — mirror of
        test_fetch_account_usage_reaches_registered_plugin_profile_and_fails_open."""
        runtime()
        key_info_server({"detail": "Not Found"}, status_code=404)

        with pytest.raises(RuntimeError, match="HTTP 404"):
            litellm_profile.fetch_account_usage()


class TestReasoningWiring:
    def test_ultra_clamps_to_openai_compat_ceiling(self, litellm_profile):
        _, top_level = litellm_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": True, "effort": "ultra"}, model="any-upstream-model"
        )
        assert top_level == {"reasoning_effort": "max"}

    def test_wire_vocabulary_efforts_pass_through(self, litellm_profile):
        for effort in ("minimal", "low", "medium", "high", "xhigh", "max"):
            _, top_level = litellm_profile.build_api_kwargs_extras(
                reasoning_config={"enabled": True, "effort": effort}, model="any-upstream-model"
            )
            assert top_level == {"reasoning_effort": effort}, effort

    def test_disabled_emits_top_level_none(self, litellm_profile):
        _, top_level = litellm_profile.build_api_kwargs_extras(
            reasoning_config={"enabled": False}, model="any-upstream-model"
        )
        assert top_level == {"reasoning_effort": "none"}

    def test_no_config_preserves_server_default(self, litellm_profile):
        extra_body, top_level = litellm_profile.build_api_kwargs_extras(
            reasoning_config=None, model="any-upstream-model"
        )
        assert extra_body == {}
        assert top_level == {}

    def test_unset_reasoning_defaults_to_medium(self, litellm_profile):
        assert litellm_profile.default_reasoning_config() == {"enabled": True, "effort": "medium"}


class TestModelFetchGuards:
    def test_fetch_models_skipped_without_base_url(self, litellm_profile, monkeypatch):
        """Self-hosted endpoint: no base_url configured -> no network probe."""
        calls = []
        monkeypatch.setattr(
            "providers.base.ProviderProfile.fetch_models",
            lambda self, *, api_key=None, base_url=None, timeout=8.0: calls.append(base_url),
        )

        assert litellm_profile.fetch_models() is None
        assert calls == []

    def test_alias_resolves_to_same_profile(self, litellm_profile):
        import providers

        assert providers.get_provider_profile("litellm-proxy") is litellm_profile
