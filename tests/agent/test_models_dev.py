"""Tests for agent.models_dev — models.dev registry integration."""
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch, MagicMock

import pytest

from agent.models_dev import (
    PROVIDER_TO_MODELS_DEV,
    _extract_context,
    _default_model_override,
    _explicit_model_override,
    _override_context_window,
    _override_for,
    _validate_registry,
    fetch_models_dev,
    get_model_capabilities,
    get_model_info,
    lookup_models_dev_context,
)


SAMPLE_REGISTRY = {
    "anthropic": {
        "id": "anthropic",
        "name": "Anthropic",
        "models": {
            "claude-opus-4-6": {
                "id": "claude-opus-4-6",
                "limit": {"context": 1000000, "output": 128000},
            },
            "claude-sonnet-4-6": {
                "id": "claude-sonnet-4-6",
                "limit": {"context": 1000000, "output": 64000},
            },
            "claude-sonnet-4-0": {
                "id": "claude-sonnet-4-0",
                "limit": {"context": 200000, "output": 64000},
            },
        },
    },
    "github-copilot": {
        "id": "github-copilot",
        "name": "GitHub Copilot",
        "models": {
            "claude-opus-4.6": {
                "id": "claude-opus-4.6",
                "limit": {"context": 128000, "output": 32000},
            },
        },
    },
    "xai": {
        "id": "xai",
        "name": "xAI",
        "models": {
            "grok-build-0.1": {
                "id": "grok-build-0.1",
                "limit": {"context": 256000, "output": 64000},
            },
        },
    },
    "kilo": {
        "id": "kilo",
        "name": "Kilo Gateway",
        "models": {
            "anthropic/claude-sonnet-4.6": {
                "id": "anthropic/claude-sonnet-4.6",
                "limit": {"context": 1000000, "output": 128000},
            },
        },
    },
    "deepseek": {
        "id": "deepseek",
        "name": "DeepSeek",
        "models": {
            "deepseek-chat": {
                "id": "deepseek-chat",
                "limit": {"context": 128000, "output": 8192},
            },
        },
    },
    "audio-only": {
        "id": "audio-only",
        "models": {
            "tts-model": {
                "id": "tts-model",
                "limit": {"context": 0, "output": 0},
            },
        },
    },
}


class TestProviderMapping:


    def test_xai_oauth_uses_xai_catalog(self):
        assert PROVIDER_TO_MODELS_DEV["xai"] == "xai"
        assert PROVIDER_TO_MODELS_DEV["xai-oauth"] == "xai"




class TestExtractContext:
    def test_valid_entry(self):
        assert _extract_context({"limit": {"context": 128000}}) == 128000




    def test_non_dict_returns_none(self):
        assert _extract_context("not a dict") is None



class TestLookupModelsDevContext:
    @patch("agent.models_dev.fetch_models_dev")
    def test_exact_match(self, mock_fetch):
        mock_fetch.return_value = SAMPLE_REGISTRY
        assert lookup_models_dev_context("anthropic", "claude-opus-4-6") == 1000000






    @patch("agent.models_dev.fetch_models_dev")
    def test_zero_context_filtered(self, mock_fetch):
        mock_fetch.return_value = SAMPLE_REGISTRY
        # audio-only is not a mapped provider, but test the filtering directly
        data = SAMPLE_REGISTRY["audio-only"]["models"]["tts-model"]
        assert _extract_context(data) is None



class TestFetchModelsDev:
    @pytest.fixture(autouse=True)
    def _reset_fetch_state(self):
        import agent.models_dev as md

        md._models_dev_cache = {}
        md._models_dev_cache_time = 0
        md._models_dev_retry_after = 0
        md._models_dev_refresh_in_flight = False
        yield
        md._models_dev_cache = {}
        md._models_dev_cache_time = 0
        md._models_dev_retry_after = 0
        md._models_dev_refresh_in_flight = False

    def _mock_response(self, data, etag="", status_code=200):
        """Build a MagicMock response with optional ETag header."""
        resp = MagicMock()
        resp.status_code = status_code
        resp.json.return_value = data
        resp.headers = {"ETag": etag} if etag else {}
        resp.raise_for_status = MagicMock()
        return resp






    @patch("agent.models_dev.requests.get")
    def test_stale_disk_cache_returns_without_foreground_network(self, mock_get):
        """#35838: stale disk cache should not wait on models.dev timeout."""
        import agent.models_dev as md
        md._models_dev_cache = {}
        md._models_dev_cache_time = 0

        with patch.object(md, "_disk_cache_age_seconds",
                          return_value=md._MODELS_DEV_CACHE_TTL + 60), \
             patch.object(md, "_load_disk_cache", return_value=SAMPLE_REGISTRY), \
             patch.object(md, "_load_etag", return_value=""), \
             patch.object(md, "_start_background_refresh_models_dev") as mock_refresh:
            result = fetch_models_dev()

        mock_get.assert_not_called()
        mock_refresh.assert_called_once()
        assert "anthropic" in result



    @patch("agent.models_dev.requests.get")
    def test_stale_cache_failure_enters_backoff_and_suppresses_retry(self, mock_get):
        import agent.models_dev as md

        mock_get.side_effect = OSError("models.dev unreachable")
        md._models_dev_cache = SAMPLE_REGISTRY
        md._models_dev_cache_time = time.time() - md._MODELS_DEV_CACHE_TTL - 1

        with patch.object(
            md,
            "_disk_cache_age_seconds",
            return_value=md._MODELS_DEV_CACHE_TTL + 60,
        ), patch.object(md, "_load_disk_cache", return_value=SAMPLE_REGISTRY), \
           patch.object(md, "_load_etag", return_value=""):
            first = fetch_models_dev()
            # Join the background refresh worker so its failure backoff is
            # observable and requests.get stays patched for its lifetime.
            for worker in threading.enumerate():
                if worker.name == "models-dev-refresh":
                    worker.join(timeout=5)
                    assert not worker.is_alive()

        assert first == SAMPLE_REGISTRY
        assert not md._models_dev_refresh_in_flight
        assert md._models_dev_retry_after > time.time()
        mock_get.assert_called_once()

        # A subsequent stale-cache hit inside the backoff window must not
        # spawn another refresh worker (in_flight is set synchronously
        # before the worker thread starts, so False proves no spawn).
        md._models_dev_cache_time = time.time() - md._MODELS_DEV_CACHE_TTL - 1
        second = fetch_models_dev()
        assert second == SAMPLE_REGISTRY
        assert not md._models_dev_refresh_in_flight
        mock_get.assert_called_once()

    @patch("agent.models_dev.requests.get")
    def test_background_refresh_success_commits_registry(self, mock_get):
        """The bg worker must save disk + swap mem cache + clear backoff."""
        import agent.models_dev as md

        response = self._mock_response(SAMPLE_REGISTRY, etag='"abc123"')
        mock_get.return_value = response

        md._models_dev_cache = {"stale": {}}
        md._models_dev_cache_time = 0
        md._models_dev_retry_after = time.time() - 1

        with patch.object(md, "_save_disk_cache") as mock_save, \
             patch.object(md, "_load_etag", return_value=""), \
             patch.object(md, "_save_etag") as mock_save_etag:
            # Run the worker synchronously — deterministic, no thread.
            md._models_dev_refresh_in_flight = True
            md._background_refresh_models_dev()

        # ETag is committed together with the cache body so the sidecar
        # can never get ahead of the data it vouches for.
        mock_save.assert_called_once_with(SAMPLE_REGISTRY, '"abc123"')
        mock_save_etag.assert_not_called()
        assert md._models_dev_cache == SAMPLE_REGISTRY
        assert md._models_dev_cache_time > 0
        assert md._models_dev_retry_after == 0
        assert not md._models_dev_refresh_in_flight


    @patch("agent.models_dev.requests.get")
    def test_background_refresh_keeps_the_originating_profile(self, mock_get, tmp_path, monkeypatch):
        """A stale profile cache keeps its own conditional GET, registry and ETag."""
        import agent.models_dev as md
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        root = tmp_path / "home"
        profile = root / "profiles" / "scoped"
        profile.mkdir(parents=True)
        monkeypatch.setenv("HERMES_HOME", str(root))
        stale_registry = {"stale": {"models": {"old": {"id": "old"}}}}
        profile_cache = profile / "models_dev_cache.json"
        profile_cache.write_text(json.dumps(stale_registry), encoding="utf-8")
        expired = time.time() - md._MODELS_DEV_CACHE_TTL - 60
        os.utime(profile_cache, (expired, expired))
        profile_etag = profile / "models_dev_cache.etag"
        profile_etag.write_text('"profile-old"', encoding="utf-8")
        (root / profile_etag.name).write_text('"launch-old"', encoding="utf-8")
        mock_get.return_value = self._mock_response(SAMPLE_REGISTRY, etag='"profile-new"')

        token = set_hermes_home_override(profile)
        try:
            fetch_models_dev()
        finally:
            reset_hermes_home_override(token)
        for worker in threading.enumerate():
            if worker.name == "models-dev-refresh":
                worker.join(timeout=5)
                assert not worker.is_alive()

        mock_get.assert_called_once()
        assert mock_get.call_args.kwargs["headers"]["If-None-Match"] == '"profile-old"'
        assert json.loads(profile_cache.read_text(encoding="utf-8")) == SAMPLE_REGISTRY
        assert profile_etag.read_text(encoding="utf-8") == '"profile-new"'
        assert (root / profile_etag.name).read_text(encoding="utf-8") == '"launch-old"'
        assert not (root / profile_cache.name).exists()

    @patch("agent.models_dev.requests.get")
    def test_concurrent_refreshes_share_one_network_request(self, mock_get):
        import agent.models_dev as md

        request_started = threading.Event()
        release_request = threading.Event()
        response = self._mock_response(SAMPLE_REGISTRY)

        def blocking_get(*_args, **_kwargs):
            request_started.set()
            assert release_request.wait(timeout=5)
            return response

        mock_get.side_effect = blocking_get
        with patch.object(md, "_disk_cache_age_seconds", return_value=None), patch.object(
            md, "_save_disk_cache"
        ), patch.object(md, "_load_etag", return_value=""), \
             patch.object(md, "_save_etag"), \
             ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(fetch_models_dev) for _ in range(6)]
            assert request_started.wait(timeout=2)
            release_request.set()
            results = [future.result(timeout=5) for future in futures]

        assert results == [SAMPLE_REGISTRY] * 6
        mock_get.assert_called_once()

    @patch("agent.models_dev.requests.get")
    def test_force_refresh_bypasses_failure_backoff(self, mock_get):
        import agent.models_dev as md

        response = self._mock_response(SAMPLE_REGISTRY)
        mock_get.side_effect = [OSError("models.dev unreachable"), response]

        with patch.object(md, "_disk_cache_age_seconds", return_value=None), patch.object(
            md, "_load_disk_cache", return_value={}
        ), patch.object(md, "_save_disk_cache"), \
             patch.object(md, "_load_etag", return_value=""), \
             patch.object(md, "_save_etag"):
            assert fetch_models_dev() == {}
            assert fetch_models_dev(force_refresh=True) == SAMPLE_REGISTRY

        assert mock_get.call_count == 2
        assert md._models_dev_retry_after == 0

    @pytest.mark.parametrize(
        ("cache", "cache_time", "disk_data", "expected"),
        [
            (SAMPLE_REGISTRY, lambda md: time.time(), {}, SAMPLE_REGISTRY),
            (
                SAMPLE_REGISTRY,
                lambda md: time.time() - md._MODELS_DEV_CACHE_TTL - 1,
                {},
                SAMPLE_REGISTRY,
            ),
            ({}, lambda _md: 0, {}, {}),
        ],
        ids=["fresh-memory", "stale-memory", "missing"],
    )
    @patch("agent.models_dev.requests.get")
    def test_network_disabled_never_fetches(
        self, mock_get, cache, cache_time, disk_data, expected
    ):
        import agent.models_dev as md

        md._models_dev_cache = cache
        md._models_dev_cache_time = cache_time(md)
        with patch.object(md, "_load_disk_cache", return_value=disk_data):
            result = fetch_models_dev(allow_network=False)

        assert result == expected
        mock_get.assert_not_called()







# ---------------------------------------------------------------------------
# ETag conditional GET
# ---------------------------------------------------------------------------


class TestETagConditionalGet:
    """Tests for ETag-based conditional GET (If-None-Match / 304 handling)."""

    @pytest.fixture(autouse=True)
    def _reset_fetch_state(self):
        import agent.models_dev as md
        md._models_dev_cache = {}
        md._models_dev_cache_time = 0
        md._models_dev_retry_after = 0
        md._models_dev_refresh_in_flight = False
        yield
        md._models_dev_cache = {}
        md._models_dev_cache_time = 0
        md._models_dev_retry_after = 0
        md._models_dev_refresh_in_flight = False

    @patch("agent.models_dev.requests.get")
    def test_etag_sent_when_cached(self, mock_get):
        """If-None-Match header is sent when a cached ETag exists."""
        import agent.models_dev as md

        response = MagicMock()
        response.status_code = 200
        response.json.return_value = SAMPLE_REGISTRY
        response.headers = {"ETag": '"v2"'}
        response.raise_for_status = MagicMock()
        mock_get.return_value = response

        # Conditional GET requires a servable in-memory registry — an
        # If-None-Match without one invites a 304 against nothing.
        md._models_dev_cache = SAMPLE_REGISTRY
        md._models_dev_cache_time = 0

        with patch.object(md, "_disk_cache_age_seconds", return_value=None), \
             patch.object(md, "_load_disk_cache", return_value={}), \
             patch.object(md, "_save_disk_cache"), \
             patch.object(md, "_load_etag", return_value='"v1"'), \
             patch.object(md, "_save_etag"):
            fetch_models_dev(force_refresh=True)

        call_kwargs = mock_get.call_args
        headers = call_kwargs.kwargs.get("headers", {})
        assert headers.get("If-None-Match") == '"v1"'

    @patch("agent.models_dev.requests.get")
    def test_304_reconfirms_cache_freshness(self, mock_get):
        """A 304 Not Modified re-confirms the existing cache without download."""
        import agent.models_dev as md

        response = MagicMock()
        response.status_code = 304
        mock_get.return_value = response

        md._models_dev_cache = SAMPLE_REGISTRY
        md._models_dev_cache_time = 0
        md._models_dev_retry_after = time.time() + 100  # backoff was armed

        with patch.object(md, "_load_etag", return_value='"v1"'), \
             patch.object(md, "_save_etag"):
            # Run the background worker synchronously
            md._models_dev_refresh_in_flight = True
            md._background_refresh_models_dev()

        # Cache content unchanged
        assert md._models_dev_cache == SAMPLE_REGISTRY
        # Freshness timestamp advanced
        assert md._models_dev_cache_time > 0
        # Backoff cleared
        assert md._models_dev_retry_after == 0
        assert not md._models_dev_refresh_in_flight
        # response.json() was never called — no body to parse
        response.json.assert_not_called()

    @patch("agent.models_dev.requests.get")
    def test_foreground_304_returns_existing_cache(self, mock_get):
        """Foreground fetch with 304 returns the existing cache."""
        import agent.models_dev as md

        response = MagicMock()
        response.status_code = 304
        mock_get.return_value = response

        md._models_dev_cache = SAMPLE_REGISTRY
        md._models_dev_cache_time = 0
        md._models_dev_retry_after = 0

        with patch.object(md, "_disk_cache_age_seconds", return_value=None), \
             patch.object(md, "_load_disk_cache", return_value={}), \
             patch.object(md, "_load_etag", return_value='"v1"'), \
             patch.object(md, "_save_etag"):
            result = fetch_models_dev(force_refresh=True)

        assert result == SAMPLE_REGISTRY
        assert md._models_dev_cache_time > 0


    @patch("agent.models_dev.requests.get")
    def test_no_etag_header_sent_without_cached_etag(self, mock_get):
        """No If-None-Match header when no cached ETag exists."""
        import agent.models_dev as md

        response = MagicMock()
        response.status_code = 200
        response.json.return_value = SAMPLE_REGISTRY
        response.headers = {}
        response.raise_for_status = MagicMock()
        mock_get.return_value = response

        with patch.object(md, "_disk_cache_age_seconds", return_value=None), \
             patch.object(md, "_load_disk_cache", return_value={}), \
             patch.object(md, "_save_disk_cache"), \
             patch.object(md, "_load_etag", return_value=""), \
             patch.object(md, "_save_etag"):
            fetch_models_dev()

        call_kwargs = mock_get.call_args
        headers = call_kwargs.kwargs.get("headers", {})
        assert "If-None-Match" not in headers


# ---------------------------------------------------------------------------
# Corrupt / invalid cache rejection
# ---------------------------------------------------------------------------


class TestCorruptCacheRejection:
    """A corrupt or empty disk cache must be rejected, not served as {}."""

    def test_validate_registry_rejects_empty_dict(self):
        assert not _validate_registry({})

    def test_validate_registry_rejects_non_dict(self):
        assert not _validate_registry("not a dict")
        assert not _validate_registry(None)
        assert not _validate_registry([])

    def test_validate_registry_accepts_populated_dict(self):
        assert _validate_registry({"anthropic": {}})

    def test_corrupt_json_on_disk_rejected_with_warning(self, tmp_path, caplog):
        """Invalid JSON in a REAL cache file is rejected with a warning."""
        import logging

        import agent.models_dev as md

        cache = tmp_path / "models_dev_cache.json"
        cache.write_text("not json{{{", encoding="utf-8")
        with patch.object(md, "_get_cache_path", return_value=cache), \
             patch.object(md, "_get_etag_path", return_value=tmp_path / "models_dev_cache.etag"):
            with caplog.at_level(logging.WARNING):
                result = md._load_disk_cache()

        assert result == {}
        assert any("disk cache" in r.message for r in caplog.records)

    def test_empty_dict_on_disk_rejected_with_warning(self, tmp_path, caplog):
        """A REAL cache file containing {} is rejected with a warning."""
        import logging

        import agent.models_dev as md

        cache = tmp_path / "models_dev_cache.json"
        cache.write_text("{}", encoding="utf-8")
        with patch.object(md, "_get_cache_path", return_value=cache), \
             patch.object(md, "_get_etag_path", return_value=tmp_path / "models_dev_cache.etag"):
            with caplog.at_level(logging.WARNING):
                result = md._load_disk_cache()

        assert result == {}
        assert any("corrupt or empty" in r.message for r in caplog.records)

    def test_corrupt_cache_clears_etag_sidecar(self, tmp_path):
        """Rejecting a corrupt cache must drop the ETag sidecar (#35838 loop).

        If the sidecar outlives the registry it vouches for, the next
        conditional GET draws a 304 against nothing and the process serves
        {} forever. Clearing the sidecar forces an unconditional refetch.
        """
        import agent.models_dev as md

        cache = tmp_path / "models_dev_cache.json"
        etag = tmp_path / "models_dev_cache.etag"
        cache.write_text("corrupt!!", encoding="utf-8")
        etag.write_text("stale-etag", encoding="utf-8")

        with patch.object(md, "_get_cache_path", return_value=cache), \
             patch.object(md, "_get_etag_path", return_value=etag):
            result = md._load_disk_cache()

        assert result == {}
        assert not etag.exists()
        # The corrupt file is quarantined (renamed), so the rejection is
        # a one-time event instead of a re-parse + warning per call.
        assert not cache.exists()
        assert cache.with_suffix(".json.corrupt").exists()

    def test_conditional_get_skipped_without_servable_cache(self):
        """No If-None-Match header when the process holds no registry.

        A conditional GET without a servable cache invites a 304 that
        leaves the process with no data at all — the permanent
        empty-registry loop. The header is only sent when _models_dev_cache
        is populated.
        """
        import agent.models_dev as md

        captured: dict = {}

        def fake_get(url, headers=None, timeout=None):
            captured["headers"] = dict(headers or {})
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"anthropic": {"models": {}}}
            resp.headers = {"ETag": "fresh"}
            return resp

        with patch.object(md.requests, "get", side_effect=fake_get), \
             patch.object(md, "_load_etag", return_value="stale-etag"), \
             patch.object(md, "_models_dev_cache", {}):
            data, etag = md._fetch_models_dev_from_network()

        assert "If-None-Match" not in captured["headers"]
        assert data == {"anthropic": {"models": {}}}
        assert etag == "fresh"

    def test_304_with_empty_cache_arms_backoff_and_clears_etag(self, tmp_path):
        """Defense in depth: a 304 landing on an empty registry must not
        mark {} as fresh — it clears the sidecar and arms the backoff."""
        import agent.models_dev as md

        etag = tmp_path / "models_dev_cache.etag"
        etag.write_text("stale", encoding="utf-8")

        with patch.object(md, "_get_etag_path", return_value=etag), \
             patch.object(md, "_models_dev_cache", {}):
            before = md._models_dev_retry_after
            try:
                md._confirm_cache_not_modified(where="test")
                assert not etag.exists()
                assert md._models_dev_retry_after > time.time() - 1
            finally:
                md._models_dev_retry_after = before


# ---------------------------------------------------------------------------
# Mirror URL override via config
# ---------------------------------------------------------------------------


class TestMirrorUrlOverride:
    """models_dev.url config key overrides the API endpoint."""

    @pytest.fixture(autouse=True)
    def _reset_fetch_state(self):
        import agent.models_dev as md
        md._models_dev_cache = {}
        md._models_dev_cache_time = 0
        md._models_dev_retry_after = 0
        md._models_dev_refresh_in_flight = False
        yield
        md._models_dev_cache = {}
        md._models_dev_cache_time = 0
        md._models_dev_retry_after = 0
        md._models_dev_refresh_in_flight = False

    @patch("agent.models_dev.requests.get")
    def test_mirror_url_used_when_configured(self, mock_get):
        """When config has models_dev.url, requests.get hits that URL."""
        import agent.models_dev as md

        response = MagicMock()
        response.status_code = 200
        response.json.return_value = SAMPLE_REGISTRY
        response.headers = {}
        response.raise_for_status = MagicMock()
        mock_get.return_value = response

        fake_config = {"models_dev": {"url": "https://mirror.example.com/api.json"}}

        with patch.object(md, "_disk_cache_age_seconds", return_value=None), \
             patch.object(md, "_load_disk_cache", return_value={}), \
             patch.object(md, "_save_disk_cache"), \
             patch.object(md, "_load_etag", return_value=""), \
             patch.object(md, "_save_etag"), \
             patch("hermes_cli.config.load_config_readonly", return_value=fake_config):
            fetch_models_dev()

        call_args = mock_get.call_args
        assert "mirror.example.com" in call_args.args[0]


    @patch("agent.models_dev.requests.get")
    def test_empty_url_falls_back_to_default(self, mock_get):
        """An empty string URL in config falls back to the default."""
        import agent.models_dev as md

        response = MagicMock()
        response.status_code = 200
        response.json.return_value = SAMPLE_REGISTRY
        response.headers = {}
        response.raise_for_status = MagicMock()
        mock_get.return_value = response

        fake_config = {"models_dev": {"url": ""}}

        with patch.object(md, "_disk_cache_age_seconds", return_value=None), \
             patch.object(md, "_load_disk_cache", return_value={}), \
             patch.object(md, "_save_disk_cache"), \
             patch.object(md, "_load_etag", return_value=""), \
             patch.object(md, "_save_etag"), \
             patch("hermes_cli.config.load_config_readonly", return_value=fake_config):
            fetch_models_dev()

        call_args = mock_get.call_args
        assert "models.dev" in call_args.args[0]


# ---------------------------------------------------------------------------
# No-network-on-hot-paths invariant
# ---------------------------------------------------------------------------


class TestNoNetworkOnHotPaths:
    """Query functions must default to allow_network=False on hot paths."""

    @patch("agent.models_dev.requests.get")
    def test_get_model_capabilities_default_no_network(self, mock_get):
        """get_model_capabilities defaults to allow_network=False."""
        with patch("agent.models_dev.fetch_models_dev") as mock_fetch:
            mock_fetch.return_value = CAPS_REGISTRY
            get_model_capabilities("anthropic", "claude-sonnet-4")
        # fetch_models_dev was called with allow_network=False
        mock_fetch.assert_called_once_with(allow_network=False)

    @patch("agent.models_dev.requests.get")
    def test_get_model_info_default_no_network(self, mock_get):
        """get_model_info defaults to allow_network=False."""
        with patch("agent.models_dev.fetch_models_dev") as mock_fetch:
            mock_fetch.return_value = SAMPLE_REGISTRY
            get_model_info("anthropic", "claude-opus-4-6")
        mock_fetch.assert_called_once_with(allow_network=False)

    @patch("agent.models_dev.requests.get")
    def test_lookup_models_dev_context_default_no_network(self, mock_get):
        """lookup_models_dev_context defaults to allow_network=False."""
        with patch("agent.models_dev.fetch_models_dev") as mock_fetch:
            mock_fetch.return_value = SAMPLE_REGISTRY
            lookup_models_dev_context("anthropic", "claude-opus-4-6")
        mock_fetch.assert_called_once_with(allow_network=False)



# ---------------------------------------------------------------------------
# get_model_capabilities — vision via modalities.input
# ---------------------------------------------------------------------------


CAPS_REGISTRY = {
    "google": {
        "id": "google",
        "models": {
            "gemma-4-31b-it": {
                "id": "gemma-4-31b-it",
                "attachment": False,
                "tool_call": True,
                "modalities": {"input": ["text", "image"]},
                "limit": {"context": 128000, "output": 8192},
            },
            "gemma-3-1b": {
                "id": "gemma-3-1b",
                "tool_call": True,
                "limit": {"context": 32000, "output": 8192},
            },
            "text-only-with-stale-attachment": {
                "id": "text-only-with-stale-attachment",
                "attachment": True,
                "tool_call": True,
                "modalities": {"input": ["text"]},
                "limit": {"context": 128000, "output": 8192},
            },
        },
    },
    "anthropic": {
        "id": "anthropic",
        "models": {
            "claude-sonnet-4": {
                "id": "claude-sonnet-4",
                "attachment": True,
                "tool_call": True,
                "limit": {"context": 200000, "output": 64000},
            },
        },
    },
}


class TestGetModelCapabilities:
    """Tests for get_model_capabilities vision detection."""

    def test_vision_from_attachment_flag(self):
        """Models with attachment=True and no modalities should report supports_vision=True."""
        with patch("agent.models_dev.fetch_models_dev", return_value=CAPS_REGISTRY):
            caps = get_model_capabilities("anthropic", "claude-sonnet-4")
        assert caps is not None
        assert caps.supports_vision is True




    def test_modalities_non_dict_handled(self):
        """Non-dict modalities field should not crash."""
        registry = {
            "google": {"id": "google", "models": {
                "weird-model": {
                    "id": "weird-model",
                    "modalities": "text",  # not a dict
                    "limit": {"context": 200000, "output": 8192},
                },
            }},
        }
        with patch("agent.models_dev.fetch_models_dev", return_value=registry):
            caps = get_model_capabilities("gemini", "weird-model")
        assert caps is not None
        assert caps.supports_vision is False



    def test_metadata_only_override_on_custom_provider_leaves_capabilities_unknown(self):
        """A custom provider's ``model_overrides`` entry that only corrects ``context_window`` must not
        synthesize an output cap or capability flags from the unknown-model template (#112649)."""
        overrides = {"925llm": {"deepseek-v4.1-flash": {"context_window": 1_000_000}}}
        with patch("agent.models_dev._load_model_overrides", return_value=overrides), \
             patch("agent.models_dev.fetch_models_dev", return_value={}):
            caps = get_model_capabilities("925llm", "deepseek-v4.1-flash")
            info = get_model_info("925llm", "deepseek-v4.1-flash")

        assert caps is not None
        assert caps.context_window == 1_000_000
        assert caps.max_output_tokens is None
        assert caps.supports_vision is None
        assert caps.supports_reasoning is None
        assert info is not None and info.max_output == 0


class TestCatalogProviderAlias:
    """``providers.<name>.catalog_provider`` lets a custom provider inherit a catalogued vendor's
    model metadata (#112649)."""

    @staticmethod
    def _cfg(config):
        def _cfg_get(*keys, default=None):
            node = config
            for key in keys:
                if not isinstance(node, dict) or key not in node:
                    return default
                node = node[key]
            return node
        return patch("agent.models_dev._cfg_get", side_effect=_cfg_get)

    def test_alias_reaches_builtin_and_catalog_metadata(self):
        config = {"providers": {"925llm": {"api": "http://gw.internal/v1", "catalog_provider": "deepseek"}}}
        registry = {"deepseek": {"id": "deepseek", "models": {
            "deepseek-chat": {"id": "deepseek-chat", "limit": {"context": 128000, "output": 8000},
                              "tool_call": True, "reasoning": False,
                              "modalities": {"input": ["text"], "output": ["text"]}}}}}
        with self._cfg(config), patch("agent.models_dev.fetch_models_dev", return_value=registry):
            builtin = get_model_capabilities("925llm", "deepseek-v4.1-flash")
            prefixed = get_model_capabilities("custom:925llm", "deepseek-v4.1-flash")
            catalog = get_model_capabilities("925llm", "deepseek-chat")
            ctx = lookup_models_dev_context("925llm", "deepseek-chat")
            info = get_model_info("925llm", "deepseek-chat")

        assert builtin is not None and builtin.supports_vision is True
        assert prefixed == builtin
        assert catalog is not None and catalog.supports_vision is False and catalog.max_output_tokens == 8000
        assert ctx == 128000
        assert info is not None and info.provider_id == "deepseek" and info.context_window == 128000

    def test_mistyped_alias_warns_once_and_keeps_the_configured_slug(self, caplog):
        """``catalog_provider: deepsek`` is neither a Hermes provider id nor a models.dev id: warn
        once (per process, like the unknown-key warning) and keep ``ModelInfo.provider_id`` on the
        configured slug instead of leaking the typo as a vendor id."""
        import logging

        import agent.models_dev as md

        config = {"providers": {"925llm": {"api": "http://gw.internal/v1", "catalog_provider": "deepsek"}},
                  "model_overrides": {"925llm": {"deepseek-v4.1-flash": {"context_window": 1000000}}}}
        md._UNKNOWN_CATALOG_PROVIDER_WARNED.clear()
        with self._cfg(config), patch("agent.models_dev.fetch_models_dev", return_value={"deepseek": {"models": {}}}), \
                caplog.at_level(logging.WARNING, logger="agent.models_dev"):
            info = get_model_info("925llm", "deepseek-v4.1-flash")
            assert get_model_capabilities("925llm", "deepseek-v4.1-flash").supports_vision is None
            get_model_info("925llm", "deepseek-v4.1-flash")

        assert info is not None and info.provider_id == "925llm"
        warned = [r for r in caplog.records if "catalog_provider" in r.getMessage()]
        assert len(warned) == 1 and "deepsek" in warned[0].getMessage() and "925llm" in warned[0].getMessage()

    def test_without_alias_custom_provider_stays_unknown(self):
        """Control: no alias → no vendor inheritance, and a legacy ``custom_providers`` row can alias too."""
        config = {"providers": {"925llm": {"api": "http://gw.internal/v1"}},
                  "custom_providers": [{"name": "legacy-gw", "base_url": "http://x/v1", "catalog_provider": "deepseek"}]}
        with self._cfg(config), patch("agent.models_dev.fetch_models_dev", return_value={}):
            assert get_model_capabilities("925llm", "deepseek-v4.1-flash") is None
            legacy = get_model_capabilities("legacy-gw", "deepseek-v4.1-flash")
        assert legacy is not None and legacy.supports_vision is True


# ---------------------------------------------------------------------------
# Per-model metadata overrides (model_overrides config)
# ---------------------------------------------------------------------------


class TestModelOverrides:
    """Tests for the model_overrides config system."""

    def _setup_overrides(self, overrides_dict):
        """Patch _load_model_overrides to return the given dict."""
        import agent.models_dev as md
        return patch.object(md, "_load_model_overrides", return_value=overrides_dict)

    # --- override resolution ---

    def test_per_provider_model_override(self):
        """Per-provider+model override is found first."""
        overrides = {
            "upstage": {
                "solar-pro4": {"context_window": 524288},
            },
        }
        with self._setup_overrides(overrides):
            result = _explicit_model_override("upstage", "solar-pro4")
        assert result is not None
        assert result["context_window"] == 524288

    def test_explicit_override_case_insensitive_model(self):
        """Model ids match case-insensitively, mirroring catalog lookup."""
        overrides = {
            "upstage": {
                "Solar-Pro4": {"context_window": 524288},
            },
        }
        with self._setup_overrides(overrides):
            result = _explicit_model_override("upstage", "solar-pro4")
        assert result is not None
        assert result["context_window"] == 524288

    def test_provider_key_accepts_either_id_space(self):
        """Override keyed by Hermes id resolves for models.dev id and back."""
        overrides = {
            "fireworks": {
                "my-model": {"context_window": 111111},
            },
        }
        with self._setup_overrides(overrides):
            # Caller passes the models.dev id; config keyed by Hermes id.
            result = _explicit_model_override("fireworks-ai", "my-model")
        assert result is not None
        assert result["context_window"] == 111111

        overrides = {
            "fireworks-ai": {
                "my-model": {"context_window": 222222},
            },
        }
        with self._setup_overrides(overrides):
            # Caller passes the Hermes id; config keyed by models.dev id.
            result = _explicit_model_override("fireworks", "my-model")
        assert result is not None
        assert result["context_window"] == 222222

    def test_default_fills_gap_for_unknown_model(self):
        """_default applies to models the catalog does not know."""
        overrides = {
            "upstage": {
                "_default": {"context_window": 128000},
            },
        }
        with self._setup_overrides(overrides):
            result = _override_for("upstage", "unknown-model", catalog_hit=False)
        assert result is not None
        assert result["context_window"] == 128000

    def test_default_does_not_clamp_catalog_known_model(self):
        """FILL-GAP semantics: _default never displaces catalog data.

        A `_default: {context_window: 128000}` must not clamp every
        catalog-known model of the provider — it only fills catalog misses.
        """
        overrides = {
            "upstage": {
                "_default": {"context_window": 128000},
            },
            "_default": {"context_window": 65536},
        }
        with self._setup_overrides(overrides):
            result = _override_for("upstage", "known-model", catalog_hit=True)
        assert result is None

    def test_global_default_fallback(self):
        """Global _default is used when provider has no section."""
        overrides = {
            "_default": {"context_window": 65536},
        }
        with self._setup_overrides(overrides):
            result = _default_model_override("unknown-provider")
        assert result is not None
        assert result["context_window"] == 65536

    def test_no_override_returns_none(self):
        with self._setup_overrides({}):
            assert _explicit_model_override("anthropic", "claude-sonnet-4") is None
            assert _default_model_override("anthropic") is None

    def test_explicit_beats_default(self):
        """Per-provider+model wins over per-provider _default."""
        overrides = {
            "upstage": {
                "solar-pro4": {"context_window": 524288},
                "_default": {"context_window": 128000},
            },
        }
        with self._setup_overrides(overrides):
            result = _override_for("upstage", "solar-pro4", catalog_hit=False)
        assert result is not None
        assert result["context_window"] == 524288

    def test_per_provider_default_beats_global(self):
        overrides = {
            "upstage": {
                "_default": {"context_window": 128000},
            },
            "_default": {"context_window": 65536},
        }
        with self._setup_overrides(overrides):
            result = _default_model_override("upstage")
        assert result is not None
        assert result["context_window"] == 128000

    # --- _override_context_window (explicit-only, early-chain) ---

    def test_override_context_window_returns_value(self):
        overrides = {
            "upstage": {
                "syn-pro": {"context_window": 65536},
            },
        }
        with self._setup_overrides(overrides):
            ctx = _override_context_window("upstage", "syn-pro")
        assert ctx == 65536

    def test_override_context_window_returns_none_when_missing(self):
        with self._setup_overrides({}):
            ctx = _override_context_window("upstage", "syn-pro")
        assert ctx is None

    def test_override_context_window_rejects_zero(self):
        overrides = {
            "upstage": {
                "bad-model": {"context_window": 0},
            },
        }
        with self._setup_overrides(overrides):
            ctx = _override_context_window("upstage", "bad-model")
        assert ctx is None

    def test_override_context_window_ignores_default(self):
        """Early-chain lookup is explicit-only: a _default must not preempt
        more specific sources (custom_providers, live probes)."""
        overrides = {
            "upstage": {
                "_default": {"context_window": 128000},
            },
        }
        with self._setup_overrides(overrides):
            ctx = _override_context_window("upstage", "syn-pro")
        assert ctx is None

    def test_malformed_context_window_warns_once(self, caplog):
        """Garbage values are rejected with a one-shot warning, not silence."""
        import logging

        import agent.models_dev as md
        md._OVERRIDE_WARNED_KEYS.clear()
        overrides = {
            "upstage": {
                "bad-model": {"context_window": "512k"},
            },
        }
        with self._setup_overrides(overrides), caplog.at_level(logging.WARNING):
            assert _override_context_window("upstage", "bad-model") is None
            assert _override_context_window("upstage", "bad-model") is None
        warnings = [r for r in caplog.records if "model_overrides" in r.message]
        assert len(warnings) == 1

    # --- get_model_capabilities with overrides ---

    def test_caps_override_unknown_model(self):
        """Override provides capabilities for a model NOT in the catalog (#8731)."""
        overrides = {
            "custom:my-vllm": {
                "my-llava-model": {
                    "context_window": 8192,
                    "supports_vision": True,
                    "supports_reasoning": False,
                    "supports_tools": True,
                },
            },
        }
        with self._setup_overrides(overrides), \
             patch("agent.models_dev.fetch_models_dev", return_value={}):
            caps = get_model_capabilities("custom:my-vllm", "my-llava-model")
        assert caps is not None
        assert caps.context_window == 8192
        assert caps.supports_vision is True
        assert caps.supports_reasoning is False
        assert caps.supports_tools is True

    def test_context_only_override_keeps_unknown_capabilities_unknown(self):
        """A metadata-only custom-provider override must not claim text-only.

        Unknown is fail-open for the vision and reasoning callers; only an
        explicit capability override may turn either verdict into ``False``.
        """
        overrides = {
            "custom-gateway": {
                "upstream-model": {"context_window": 1_000_000},
                "text-model": {
                    "context_window": 1_000_000,
                    "supports_vision": False,
                    "supports_reasoning": False,
                },
            },
        }
        with self._setup_overrides(overrides), \
             patch("agent.models_dev.fetch_models_dev", return_value={}):
            unknown = get_model_capabilities("custom-gateway", "upstream-model")
            explicit_false = get_model_capabilities("custom-gateway", "text-model")

        assert unknown is not None
        assert unknown.context_window == 1_000_000
        assert unknown.supports_vision is None
        assert unknown.supports_reasoning is None
        assert explicit_false is not None
        assert explicit_false.supports_vision is False
        assert explicit_false.supports_reasoning is False

    def test_caps_override_patches_existing_catalog_entry(self):
        """Explicit override patches specific fields on a known entry (#84482)."""
        overrides = {
            "anthropic": {
                "claude-sonnet-4": {
                    "context_window": 500000,
                },
            },
        }
        with self._setup_overrides(overrides), \
             patch("agent.models_dev.fetch_models_dev", return_value=CAPS_REGISTRY):
            caps = get_model_capabilities("anthropic", "claude-sonnet-4")
        assert caps is not None
        # Override wins
        assert caps.context_window == 500000
        # Non-overridden fields preserved from catalog
        assert caps.supports_vision is True
        assert caps.supports_tools is True

    def test_caps_default_does_not_clamp_catalog_model(self):
        """A _default must not displace catalog data for known models."""
        overrides = {
            "anthropic": {
                "_default": {"context_window": 1000},
            },
        }
        with self._setup_overrides(overrides), \
             patch("agent.models_dev.fetch_models_dev", return_value=CAPS_REGISTRY):
            caps = get_model_capabilities("anthropic", "claude-sonnet-4")
        assert caps is not None
        assert caps.context_window != 1000

    def test_caps_no_override_no_catalog_returns_none(self):
        with self._setup_overrides({}), \
             patch("agent.models_dev.fetch_models_dev", return_value={}):
            caps = get_model_capabilities("anthropic", "unknown-model")
        assert caps is None

    def test_caps_override_default_for_unknown_model(self):
        """Per-provider _default provides capabilities for unknown models."""
        overrides = {
            "custom:my-vllm": {
                "_default": {
                    "context_window": 32768,
                    "supports_tools": True,
                },
            },
        }
        with self._setup_overrides(overrides), \
             patch("agent.models_dev.fetch_models_dev", return_value={}):
            caps = get_model_capabilities("custom:my-vllm", "some-new-model")
        assert caps is not None
        assert caps.context_window == 32768
        assert caps.supports_tools is True

    # --- lookup_models_dev_context with overrides ---

    def test_context_lookup_override_wins_over_catalog(self):
        overrides = {
            "anthropic": {
                "claude-opus-4-6": {"context_window": 500000},
            },
        }
        with self._setup_overrides(overrides), \
             patch("agent.models_dev.fetch_models_dev", return_value=SAMPLE_REGISTRY):
            ctx = lookup_models_dev_context("anthropic", "claude-opus-4-6")
        assert ctx == 500000

    def test_context_lookup_override_for_unknown_provider(self):
        overrides = {
            "upstage": {
                "solar-pro4": {"context_window": 524288},
            },
        }
        with self._setup_overrides(overrides), \
             patch("agent.models_dev.fetch_models_dev", return_value={}):
            ctx = lookup_models_dev_context("upstage", "solar-pro4")
        assert ctx == 524288

    def test_context_lookup_default_fills_catalog_miss(self):
        """_default supplies context for a model the catalog lacks."""
        overrides = {
            "anthropic": {
                "_default": {"context_window": 77777},
            },
        }
        with self._setup_overrides(overrides), \
             patch("agent.models_dev.fetch_models_dev", return_value=SAMPLE_REGISTRY):
            ctx = lookup_models_dev_context("anthropic", "model-not-in-catalog")
        assert ctx == 77777

    def test_context_lookup_default_does_not_clamp_catalog(self):
        """_default must not beat a catalog-known model's real context."""
        overrides = {
            "anthropic": {
                "_default": {"context_window": 1000},
            },
        }
        with self._setup_overrides(overrides), \
             patch("agent.models_dev.fetch_models_dev", return_value=SAMPLE_REGISTRY):
            ctx = lookup_models_dev_context("anthropic", "claude-opus-4-6")
        assert ctx == 1000000  # catalog value, not the _default

    # --- get_model_info with overrides (canonical schema) ---

    def test_model_info_override_for_unknown_model(self):
        """Canonical-schema override provides metadata for an unknown model.

        Context and capabilities remain configurable; a legacy output override
        cannot displace the unknown-model metadata fallback.
        """
        overrides = {
            "custom:my-vllm": {
                "my-llava-model": {
                    "model_family": "llava",
                    "supports_reasoning": False,
                    "supports_tools": True,
                    "context_window": 8192,
                    "max_output_tokens": 4096,
                },
            },
        }
        with self._setup_overrides(overrides), \
             patch("agent.models_dev.fetch_models_dev", return_value={}):
            info = get_model_info("custom:my-vllm", "my-llava-model")
            del overrides["custom:my-vllm"]["my-llava-model"]["max_output_tokens"]
            uncapped_info = get_model_info("custom:my-vllm", "my-llava-model")
        assert info is not None
        assert info.family == "llava"
        assert info.context_window == 8192
        assert uncapped_info is not None
        assert info.max_output == uncapped_info.max_output == 0  # unknown model: no synthesized output cap
        assert info.tool_call is True
        assert info.reasoning is False

    def test_model_info_override_merges_with_catalog(self):
        """Override patches context without clobbering the catalog's output.

        The limit sub-dict is MERGED: an override setting only
        context_window preserves the catalog's limit.output.
        """
        overrides = {
            "anthropic": {
                "claude-sonnet-4-6": {
                    "context_window": 500000,
                },
            },
        }
        with self._setup_overrides(overrides), \
             patch("agent.models_dev.fetch_models_dev", return_value=SAMPLE_REGISTRY):
            info = get_model_info("anthropic", "claude-sonnet-4-6")
        assert info is not None
        # Override wins for the field it sets
        assert info.context_window == 500000
        # Sub-dict merge: catalog's limit.output survives
        assert info.max_output == 64000
        # Non-overridden fields preserved from catalog
        assert info.name == "claude-sonnet-4-6"

    def test_model_info_default_does_not_clamp_catalog(self):
        """_default fills gaps only — known models keep catalog metadata."""
        overrides = {
            "anthropic": {
                "_default": {"context_window": 1000},
            },
        }
        with self._setup_overrides(overrides), \
             patch("agent.models_dev.fetch_models_dev", return_value=SAMPLE_REGISTRY):
            info = get_model_info("anthropic", "claude-sonnet-4-6")
        assert info is not None
        assert info.context_window == 1000000

    # --- e2e config plumbing (real config.yaml, no _load_model_overrides mock) ---

    def test_e2e_overrides_load_from_real_config_yaml(self, tmp_path, monkeypatch):
        """The real config path works end-to-end: config.yaml on disk ->
        load_config_readonly -> cfg_get -> override applied.

        Every other test mocks _load_model_overrides; this one exercises
        the actual wiring (key name, cfg accessor, cache invalidation).
        """
        import hermes_cli.config as hc

        home = tmp_path / "hermes"
        home.mkdir()
        (home / "config.yaml").write_text(
            "model_overrides:\n"
            "  upstage:\n"
            "    solar-pro4:\n"
            "      context_window: 524288\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("HERMES_HOME", str(home))

        # Reset caches that memoize config paths (the override layer has
        # no local cache — it rides load_config_readonly's mtime cache).
        hc_cache = getattr(hc, "_LOAD_CONFIG_CACHE", None)
        if isinstance(hc_cache, dict):
            hc_cache.clear()
        raw_cache = getattr(hc, "_RAW_CONFIG_CACHE", None)
        if isinstance(raw_cache, dict):
            raw_cache.clear()

        with patch("agent.models_dev.fetch_models_dev", return_value={}):
            ctx = lookup_models_dev_context("upstage", "solar-pro4")
        assert ctx == 524288

    def test_suffix_keyed_model_counts_as_catalog_hit(self):
        """A suffix-keyed catalog model (kimi-k2.6:cloud) is KNOWN: a
        _default must not displace its capabilities."""
        registry = {
            "ollama-cloud": {
                "id": "ollama-cloud",
                "models": {
                    "kimi-k2.6:cloud": {
                        "id": "kimi-k2.6:cloud",
                        "tool_call": True,
                        "limit": {"context": 262144, "output": 8192},
                    },
                },
            },
        }
        overrides = {
            "ollama-cloud": {
                "_default": {"context_window": 1000, "supports_tools": False},
            },
        }
        with self._setup_overrides(overrides), \
             patch("agent.models_dev.fetch_models_dev", return_value=registry):
            caps = get_model_capabilities("ollama-cloud", "kimi-k2.6")
        assert caps is not None
        assert caps.context_window == 262144  # catalog, not the _default
        assert caps.supports_tools is True

    def test_model_info_unknown_model_gets_safe_defaults(self):
        """get_model_info's unknown-model path seeds the same safe
        defaults as get_model_capabilities (200K/tools-on), so a partial
        override doesn't yield ctx=0/tools-off."""
        overrides = {
            "custom:my-vllm": {
                "my-model": {"supports_reasoning": True},
            },
        }
        with self._setup_overrides(overrides), \
             patch("agent.models_dev.fetch_models_dev", return_value={}):
            info = get_model_info("custom:my-vllm", "my-model")
        assert info is not None
        assert info.context_window == 200000
        assert info.max_output == 0  # unknown model: output limit is not synthesized
        assert info.tool_call is True
        assert info.reasoning is True

    def test_model_info_vision_override_sets_input_modality(self):
        """supports_vision: true surfaces as an image input modality."""
        overrides = {
            "custom:my-vllm": {
                "my-model": {
                    "supports_vision": True,
                    "context_window": 8192,
                },
            },
        }
        with self._setup_overrides(overrides), \
             patch("agent.models_dev.fetch_models_dev", return_value={}):
            info = get_model_info("custom:my-vllm", "my-model")
        assert info is not None
        assert "image" in info.input_modalities
        assert info.attachment is True


# =========================================================================
# OpenRouter routing-variant suffixes — catalog lookup across consumers
# =========================================================================

class TestOpenRouterRoutingVariantCatalogLookup:
    """models.dev, like OpenRouter's /models, lists only the base id of a routed
    `:nitro`/`:floor`/`:exacto`/`:online` model, so every catalog consumer resolves the base's
    metadata for it (#97820). `:free` is a real SKU whose window may differ from its base
    (z-ai/glm-5.2 1.05M vs :free 256K) — stripping it would over-report the window and fail
    at the API, so it keeps exact-match semantics and an absent SKU still misses."""

    REGISTRY = {
        "openrouter": {
            "id": "openrouter",
            "models": {
                "z-ai/glm-5.3-flash": {
                    "id": "z-ai/glm-5.3-flash",
                    "limit": {"context": 1310720, "output": 131072},
                    "tool_call": True,
                    "reasoning": True,
                },
                "z-ai/glm-5.2": {"id": "z-ai/glm-5.2", "limit": {"context": 1048576, "output": 131072}},
                "z-ai/glm-5.2:free": {"id": "z-ai/glm-5.2:free", "limit": {"context": 256000, "output": 131072}},
            },
        },
    }

    @pytest.mark.parametrize("suffix", ["nitro", "floor", "exacto", "online"])
    def test_routed_id_matches_base_across_consumers(self, suffix):
        with patch("agent.models_dev.fetch_models_dev", return_value=self.REGISTRY):
            routed = f"z-ai/glm-5.3-flash:{suffix}"
            assert lookup_models_dev_context("openrouter", routed) == 1310720
            base_caps = get_model_capabilities("openrouter", "z-ai/glm-5.3-flash")
            routed_caps = get_model_capabilities("openrouter", routed)
            assert routed_caps.context_window == base_caps.context_window == 1310720
            assert routed_caps.supports_tools == base_caps.supports_tools
            assert get_model_info("openrouter", routed).context_window == 1310720
            # Other providers' colon tags keep exact-match semantics.
            assert lookup_models_dev_context("anthropic", f"claude-x:{suffix}") is None

    def test_real_sku_suffix_is_not_stripped(self):
        with patch("agent.models_dev.fetch_models_dev", return_value=self.REGISTRY):
            assert lookup_models_dev_context("openrouter", "z-ai/glm-5.2:free") == 256000
            assert lookup_models_dev_context("openrouter", "z-ai/glm-5.3-flash:free") is None


class TestOpencodeRelayVisionMarker:
    """#96066: an OpenCode Zen/Go ``*-vision*`` model id the catalog does not know is still vision-capable,
    so ``image_input_mode: auto`` attaches native pixels; everything else about it stays unknown."""

    @pytest.mark.parametrize("provider", ["opencode-go", "opencode-zen", "opencode-go-bridge"])
    def test_vision_marker_fills_the_catalog_gap_for_opencode_family(self, provider):
        with patch("agent.models_dev.fetch_models_dev", return_value={}):
            caps = get_model_capabilities(provider, "deepseek-v4-flash-vision-exp")
        assert caps is not None and caps.supports_vision is True
        assert caps.supports_reasoning is None  # only vision is claimed

    def test_marker_needs_the_family_and_catalog_data_stays_authoritative(self):
        registry = {"opencode-go": {"id": "opencode-go", "models": {
            "deepseek-v4-flash-vision-exp": {"id": "deepseek-v4-flash-vision-exp", "modalities": {"input": ["text"]},
                                             "limit": {"context": 500000}}}}}
        with patch("agent.models_dev.fetch_models_dev", return_value={}):
            assert get_model_capabilities("opencode-go", "deepseek-v4-flash") is None
            assert get_model_capabilities("deepseek", "some-vision-model") is None
        with patch("agent.models_dev.fetch_models_dev", return_value=registry):
            caps = get_model_capabilities("opencode-go", "deepseek-v4-flash-vision-exp")
        assert caps.supports_vision is False and caps.context_window == 500000


class TestBedrockAndVertexModelsDevMapping:
    """Bedrock and Vertex profiles map to their models.dev provider catalogs and normalize
    Hermes's provider-specific ID shapes (e.g. ``google/`` prefix on Vertex, dotted/prefixed
    Anthropic Claude IDs)."""

    REGISTRY = {
        "amazon-bedrock": {
            "id": "amazon-bedrock",
            "models": {
                "us.anthropic.claude-opus-4-8": {
                    "id": "us.anthropic.claude-opus-4-8",
                    "attachment": True,
                    "modalities": {"input": ["text", "image", "pdf"], "output": ["text"]},
                    "limit": {"context": 200000, "output": 32000},
                },
                "us.amazon.nova-micro-v1:0": {
                    "id": "us.amazon.nova-micro-v1:0",
                    "attachment": False,
                    "modalities": {"input": ["text"], "output": ["text"]},
                    "limit": {"context": 128000, "output": 5000},
                },
            },
        },
        "google-vertex": {
            "id": "google-vertex",
            "models": {
                "claude-opus-4-8@default": {
                    "id": "claude-opus-4-8@default",
                    "attachment": True,
                    "modalities": {"input": ["text", "image", "pdf"], "output": ["text"]},
                    "limit": {"context": 200000, "output": 32000},
                },
                "gemini-3.8-flash": {
                    "id": "gemini-3.8-flash",
                    "attachment": True,
                    "modalities": {"input": ["text", "image", "video", "audio", "pdf"], "output": ["text"]},
                    "limit": {"context": 1048576, "output": 65536},
                },
            },
        },
        "anthropic": {
            "id": "anthropic",
            "models": {
                "claude-opus-4-8": {
                    "id": "claude-opus-4-8",
                    "attachment": True,
                    "modalities": {"input": ["text", "image", "pdf"], "output": ["text"]},
                    "limit": {"context": 1000000, "output": 128000},
                },
            },
        },
    }

    def test_bedrock_and_vertex_profiles_resolve_models_dev_ids(self):
        from agent.models_dev import models_dev_id_for
        assert models_dev_id_for("bedrock") == "amazon-bedrock"
        assert models_dev_id_for("vertex") == "google-vertex"

    def test_bedrock_distinguishes_vision_and_text_only_models_from_catalog(self):
        with patch("agent.models_dev.fetch_models_dev", return_value=self.REGISTRY):
            opus = get_model_capabilities("bedrock", "us.anthropic.claude-opus-4-8")
            micro = get_model_capabilities("bedrock", "us.amazon.nova-micro-v1:0")
        assert opus is not None and opus.supports_vision is True
        assert micro is not None and micro.supports_vision is False

    def test_vertex_resolves_bare_claude_and_google_prefixed_gemini_ids(self):
        with patch("agent.models_dev.fetch_models_dev", return_value=self.REGISTRY):
            opus = get_model_capabilities("vertex", "claude-opus-4-8@default")
            gemini = get_model_capabilities("vertex", "google/gemini-3.8-flash")
        assert opus is not None and opus.supports_vision is True
        assert gemini is not None and gemini.supports_vision is True
        assert gemini.context_window == 1048576

    def test_anthropic_normalizes_dotted_and_vendor_prefixed_claude_ids(self):
        with patch("agent.models_dev.fetch_models_dev", return_value=self.REGISTRY):
            dotted = get_model_capabilities("anthropic", "claude-opus-4.8")
            prefixed = get_model_capabilities("anthropic", "anthropic/claude-opus-4.8")
        assert dotted is not None and dotted.supports_vision is True and dotted.context_window == 1000000
        assert prefixed is not None and prefixed.supports_vision is True and prefixed.context_window == 1000000


class TestClaudeVisionFillGap:
    """Modern Claude 3+ models are natively multimodal even when models.dev is cold/offline
    or lags a dated, fast-mode, or newly released slug (HADESK-6 / #128928). Fill-gap claims
    only vision, yields to catalog entries and explicit model_overrides, and never matches
    retired text-only Claude 1/2/instant or non-Claude models."""

    @pytest.mark.parametrize(
        "provider,model",
        [
            ("anthropic", "claude-opus-4-8"),
            ("anthropic", "claude-opus-4-8-fast"),
            ("anthropic", "claude-opus-4-20250514"),
            ("anthropic", "claude-sonnet-5"),
            ("anthropic", "claude-fable-5-2"),
            ("bedrock", "us.anthropic.claude-opus-4-8"),
            ("bedrock", "global.anthropic.claude-opus-4-7"),
            ("bedrock", "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-sonnet-4-6"),
            ("bedrock", "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-opus-4-6-v1"),
            ("vertex", "claude-opus-4-8@default"),
            ("commandcode-anthropic", "claude-opus-4-7"),
            ("openrouter", "anthropic/claude-opus-4.8-fast"),
            ("openrouter", "anthropic/claude-opus-4.8:thinking"),
            ("opencode-zen", "claude-opus-4-8"),
            ("ai-gateway", "anthropic/claude-opus-4.8"),
            ("kilocode", "anthropic/claude-opus-4.8"),
            ("azure-foundry", "claude-opus-4-8"),
        ],
    )
    def test_claude_3_plus_fills_vision_gap_on_catalog_miss(self, provider, model):
        with patch("agent.models_dev.fetch_models_dev", return_value={}):
            caps = get_model_capabilities(provider, model)
        assert caps is not None and caps.supports_vision is True
        assert caps.supports_reasoning is None  # fill-gap claims only vision

    @pytest.mark.parametrize(
        "provider,model",
        [
            ("anthropic", "claude-2.1"),
            ("anthropic", "claude-instant-1.2"),
            ("anthropic", "unknown-text-model"),
            ("openrouter", "claude-opus-4-8"),  # OpenRouter requires vendor prefix
            ("openrouter", "meta-llama/llama-3-70b"),
            ("bedrock", "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/opaque123"),
            ("deepseek", "claude-opus-4-8"),  # non-Claude provider
        ],
    )
    def test_non_multimodal_or_wrong_provider_stays_unknown(self, provider, model):
        with patch("agent.models_dev.fetch_models_dev", return_value={}):
            assert get_model_capabilities(provider, model) is None

    def test_fill_gap_does_not_fabricate_get_model_info_record(self):
        """A4: fill-gap belongs in get_model_capabilities only; get_model_info must still return
        None on a catalog miss so callers like inventory.py fall back to OpenRouter for real metadata."""
        with patch("agent.models_dev.fetch_models_dev", return_value={}):
            assert get_model_info("kilocode", "anthropic/claude-opus-4.8-fast") is None
            assert get_model_info("anthropic", "claude-opus-4-8-fast") is None
            caps = get_model_capabilities(
                "anthropic", "claude-opus-4-8-fast",
                config={"model_overrides": {"anthropic": {"claude-opus-4-8-fast": {"context_window": 500000}}}},
            )
        assert caps is not None and caps.context_window == 500000 and caps.supports_vision is True

    def test_catalog_and_explicit_override_stay_authoritative(self):
        registry = {
            "anthropic": {
                "id": "anthropic",
                "models": {
                    "claude-opus-4-8": {
                        "id": "claude-opus-4-8",
                        "modalities": {"input": ["text"]},
                        "limit": {"context": 500000},
                    },
                },
            },
        }
        with patch("agent.models_dev.fetch_models_dev", return_value=registry):
            caps = get_model_capabilities("anthropic", "claude-opus-4-8")
        assert caps is not None and caps.supports_vision is False and caps.context_window == 500000

        cfg = {"model_overrides": {"anthropic": {"claude-opus-4-8": {"supports_vision": False}}}}
        with patch("agent.models_dev.fetch_models_dev", return_value={}):
            overridden = get_model_capabilities("anthropic", "claude-opus-4-8", config=cfg)
        assert overridden is not None and overridden.supports_vision is False

    def test_canonical_provider_section_does_not_leak_sibling_provider_overrides(self):
        """A7: when a provider already has its own model_overrides section, it must not inherit
        another Hermes provider's override just because they share a models.dev catalog."""
        cfg = {
            "model_overrides": {
                "openai": {"other-model": {"context_window": 128000}},
                "openai-codex": {"gpt-4o": {"context_window": 999999, "supports_vision": False}},
            },
        }
        registry = {
            "openai": {
                "id": "openai",
                "models": {
                    "gpt-4o": {
                        "id": "gpt-4o",
                        "modalities": {"input": ["text", "image"]},
                        "limit": {"context": 128000},
                    },
                },
            },
        }
        with patch("agent.models_dev.fetch_models_dev", return_value=registry):
            caps = get_model_capabilities("openai", "gpt-4o", config=cfg)
        assert caps is not None and caps.context_window == 128000 and caps.supports_vision is True
